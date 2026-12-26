import asyncio
import json
import logging
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from slime.utils.http_utils import get, post

logger = logging.getLogger(__name__)

ABORT_RETRY_INTERVAL_SECONDS = 3
ADAPTIVE_IDLE_TIMEOUT_SECONDS = 180
ADAPTIVE_INITIAL_POLL_SECONDS = 0.05
ADAPTIVE_MAX_POLL_SECONDS = 0.5

# Separate bindings let CPU tests advance a clock without changing asyncio's clock.
_monotonic = time.monotonic
_sleep = asyncio.sleep


def _request_count(value: Any, key: str) -> int:
    # bool is an int subclass, but is not a valid scheduler counter.
    if type(value) is not int or value < 0:
        raise ValueError(f"SGLang load counter {key!r} must be a non-negative integer; got {value!r}")
    return value


def num_requests_from_load(load: Any) -> int:
    """Read known load schemas, rejecting missing data rather than assuming idle.

    The local /v1/loads endpoint returns a nonempty ``loads`` list with both
    num_running_reqs and num_waiting_reqs for every DP rank. Older total-count
    schemas remain supported, with the same strict counter validation.
    """
    if isinstance(load, list):
        if not load:
            raise ValueError("SGLang load list is empty; scheduler state is unknown")
        return sum(num_requests_from_load(item) for item in load)

    if not isinstance(load, dict):
        raise ValueError(f"Unrecognized SGLang load schema: {type(load).__name__}")

    if "loads" in load:
        if not isinstance(load["loads"], list):
            raise ValueError("SGLang 'loads' must be a nonempty list")
        return num_requests_from_load(load["loads"])

    counter_keys = (
        "num_reqs", "num_total_reqs", "total_reqs", "num_running_reqs", "total_running_reqs",
        "num_waiting_reqs", "total_waiting_reqs",
    )
    for key in counter_keys:
        if key in load:
            _request_count(load[key], key)

    for key in ("num_reqs", "num_total_reqs", "total_reqs"):
        if key in load:
            return load[key]

    running = load.get("num_running_reqs", load.get("total_running_reqs"))
    waiting = load.get("num_waiting_reqs", load.get("total_waiting_reqs"))
    return _request_count(running, "num_running_reqs") + _request_count(waiting, "num_waiting_reqs")


def _configured_dp_size() -> int | None:
    value = os.environ.get("SLIME_ABORT_EXPECTED_DP_SIZE")
    if value is None:
        return None
    try:
        size = int(value)
    except ValueError as error:
        raise ValueError("SLIME_ABORT_EXPECTED_DP_SIZE must be a positive integer") from error
    if size <= 0 or str(size) != value:
        raise ValueError("SLIME_ABORT_EXPECTED_DP_SIZE must be a positive integer")
    return size


def _validate_dp_coverage(load: Any, expected_dp_size: int) -> list[dict[str, Any]]:
    snapshots = load.get("loads") if isinstance(load, dict) else load
    if not isinstance(snapshots, list) or not snapshots:
        raise ValueError("SGLang load snapshots must be a nonempty list")
    ranks = []
    for snapshot in snapshots:
        if not isinstance(snapshot, dict):
            raise ValueError("SGLang DP load snapshot must be a dictionary")
        ranks.append(_request_count(snapshot.get("dp_rank"), "dp_rank"))
    if len(ranks) != expected_dp_size or set(ranks) != set(range(expected_dp_size)):
        raise ValueError(f"SGLang load DP coverage {ranks!r} does not match dp_size={expected_dp_size}")
    return snapshots


def _server_timestamp(load: Any) -> float:
    value = load.get("timestamp") if isinstance(load, dict) else None
    if not isinstance(value, str):
        raise ValueError("SGLang load response must include the server's ISO timestamp")
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"Invalid SGLang server timestamp: {value!r}") from error
    if timestamp.tzinfo is None:
        raise ValueError("SGLang server timestamp must include a timezone")
    return timestamp.timestamp()


def _snapshot_timestamps(snapshots: list[dict[str, Any]]) -> list[float]:
    timestamps = []
    for snapshot in snapshots:
        value = snapshot.get("timestamp")
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid SGLang DP snapshot timestamp: {value!r}")
        timestamps.append(float(value))
    return timestamps


async def _abort_server_once(url: str) -> None:
    # The policy owns retries and deadlines. Hidden HTTP retries would otherwise
    # send up to 60 aborts independently of its cadence.
    await post(f"{url}/abort_request", {"abort_all": True}, max_retries=1)


async def _get_server_num_requests(url: str) -> int:
    return num_requests_from_load(await get(f"{url}/v1/loads?include=core"))


def _write_idle_poll_metrics(record: dict[str, Any], last_load: Any) -> None:
    run_dir = os.environ.get("SLIME_INFRA_RUN_DIR")
    if not run_dir:
        return
    if not record["succeeded"] and last_load is not None:
        # Preserve the last response on failure, bounded even for unexpected data.
        record["last_load_json"] = json.dumps(last_load, default=repr)[:8192]
    try:
        metrics_dir = Path(run_dir) / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(record, sort_keys=True) + "\n").encode()
        fd = os.open(metrics_dir / "idle-poll.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
    except OSError:
        logger.exception("Could not write SGLang idle polling metrics")


async def _before_deadline(operation, deadline: float | None):
    if deadline is None:
        return await operation
    remaining = deadline - _monotonic()
    if remaining <= 0:
        operation.close()
        raise TimeoutError("SGLang server did not become idle before the polling deadline")
    return await asyncio.wait_for(operation, timeout=remaining)


async def abort_server_until_idle(
    url: str,
    retry_interval: float = ABORT_RETRY_INTERVAL_SECONDS,
    *,
    rollout_id: int | None = None,
    timeout: float = ADAPTIVE_IDLE_TIMEOUT_SECONDS,
) -> None:
    """Abort generation and confirm scheduler idle before returning.

    ``reference`` (the default) preserves the original three-second abort/poll
    cadence. ``adaptive`` polls sooner, requires two consecutive idle responses,
    and has a 180-second deadline including HTTP calls. Its idle snapshots must
    cover every DP rank and be newer than a pre-abort server-clock observation.
    A stable idle snapshot may be reused because idle schedulers can sleep after
    publishing. In both policies, abort and load errors fail closed.
    Explicit retry_interval controls abort cadence;
    in reference mode it also controls load polling. Caller pending-task draining
    remains necessary after this function completes.
    """
    policy = os.environ.get("SLIME_ABORT_IDLE_POLICY", "reference")
    if policy not in ("reference", "adaptive"):
        raise ValueError(f"Unknown SLIME_ABORT_IDLE_POLICY: {policy!r}")
    if type(retry_interval) not in (int, float) or not math.isfinite(retry_interval) or retry_interval <= 0:
        raise ValueError("retry_interval must be a finite positive number")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    expected_dp_size = _configured_dp_size()

    start = _monotonic()
    deadline = start + timeout if policy == "adaptive" else None
    next_abort = start
    poll_interval = ADAPTIVE_INITIAL_POLL_SECONDS
    idle_observations = 0
    last_load = None
    record = {
        "rollout_id": rollout_id,
        "idle_policy": policy,
        "server_url": url,
        "start_monotonic_s": start,
        "sleep_s": 0.0,
        "poll_count": 0,
        "abort_count": 0,
        "final_num_requests": None,
        "observation_counts": [],
        "pre_abort_query_count": 0,
        "succeeded": False,
    }
    try:
        freshness_baseline = None
        if policy == "adaptive":
            if expected_dp_size is None:
                info = await _before_deadline(get(f"{url}/server_info"), deadline)
                if not isinstance(info, dict):
                    raise ValueError("SGLang /server_info must return a dictionary with dp_size")
                expected_dp_size = _request_count(info.get("dp_size"), "dp_size")
                if expected_dp_size == 0:
                    raise ValueError("SGLang server dp_size must be positive")
            record["pre_abort_query_count"] += 1
            last_load = await _before_deadline(get(f"{url}/v1/loads?include=core"), deadline)
            _validate_dp_coverage(last_load, expected_dp_size)
            record["pre_abort_num_requests"] = num_requests_from_load(last_load)
            freshness_baseline = _server_timestamp(last_load)
            record["freshness_baseline_epoch_s"] = freshness_baseline
        record["expected_dp_size"] = expected_dp_size

        while True:
            if deadline is not None and _monotonic() >= deadline:
                raise TimeoutError(f"SGLang server at {url} did not become idle within {timeout}s")

            if policy == "reference" or _monotonic() >= next_abort:
                record["abort_count"] += 1
                await _before_deadline(_abort_server_once(url), deadline)
                next_abort = _monotonic() + retry_interval

            record["poll_count"] += 1
            last_load = await _before_deadline(get(f"{url}/v1/loads?include=core"), deadline)
            num_requests = num_requests_from_load(last_load)
            fresh = True
            if expected_dp_size is not None:
                snapshots = _validate_dp_coverage(last_load, expected_dp_size)
                if freshness_baseline is not None:
                    timestamps = _snapshot_timestamps(snapshots)
                    record["last_snapshot_epoch_s"] = timestamps
                    fresh = all(timestamp >= freshness_baseline for timestamp in timestamps)
            record["final_num_requests"] = num_requests
            record["observation_counts"].append(num_requests)
            record["observation_counts"] = record["observation_counts"][-64:]
            idle_observations = idle_observations + 1 if num_requests == 0 and fresh else 0
            if idle_observations >= (2 if policy == "adaptive" else 1):
                record["succeeded"] = True
                return

            if policy == "reference":
                logger.info(
                    f"SGLang server {url} still has {num_requests} requests after abort attempt "
                    f"{record['abort_count']}; retrying in {retry_interval} seconds."
                )
                await _sleep(retry_interval)
                record["sleep_s"] += retry_interval
            else:
                delay = min(poll_interval, next_abort - _monotonic(), deadline - _monotonic())
                if delay > 0:
                    await _sleep(delay)
                    record["sleep_s"] += delay
                poll_interval = min(poll_interval * 2, ADAPTIVE_MAX_POLL_SECONDS)
    except BaseException as error:
        record["error"] = f"{type(error).__name__}: {error}"[:1024]
        raise
    finally:
        record["wall_s"] = _monotonic() - start
        # This CPU-only write is inside the existing caller's rollout interval.
        _write_idle_poll_metrics(record, last_load)


async def abort_servers_until_idle(urls: list[str], *, rollout_id: int | None = None) -> None:
    await asyncio.gather(*(abort_server_until_idle(url, rollout_id=rollout_id) for url in urls))
