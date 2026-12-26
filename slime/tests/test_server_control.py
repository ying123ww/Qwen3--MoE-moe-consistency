import asyncio
import json

import pytest

from slime.backends.sglang_utils import server_control as control

NUM_GPUS = 0
pytestmark = pytest.mark.unit


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    async def sleep(self, delay):
        assert delay > 0
        self.sleeps.append(delay)
        self.now += delay
        await asyncio.sleep(0)


def load(count, *, waiting=0, timestamp=1000.0):
    return {
        "timestamp": "1970-01-01T00:16:40+00:00",
        "loads": [{
            "dp_rank": 0, "num_running_reqs": count, "num_waiting_reqs": waiting, "timestamp": timestamp,
        }],
    }


@pytest.fixture
def clock(monkeypatch, tmp_path):
    clock = FakeClock()
    monkeypatch.setattr(control, "_monotonic", clock.monotonic)
    monkeypatch.setattr(control, "_sleep", clock.sleep)
    monkeypatch.setenv("SLIME_INFRA_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("SLIME_ABORT_IDLE_POLICY", "adaptive")
    monkeypatch.setenv("SLIME_ABORT_EXPECTED_DP_SIZE", "1")
    return clock


def mock_server(monkeypatch, responses):
    preflight = [load(0)] if control.os.environ.get("SLIME_ABORT_IDLE_POLICY", "reference") == "adaptive" else []
    responses = iter([*preflight, *responses])
    posts = []

    async def post(url, payload, *, max_retries):
        assert payload == {"abort_all": True}
        assert max_retries == 1
        posts.append((url, control._monotonic()))

    async def get(url):
        assert url.endswith("/v1/loads?include=core")
        response = next(responses)
        if isinstance(response, BaseException):
            raise response
        return response

    monkeypatch.setattr(control, "post", post)
    monkeypatch.setattr(control, "get", get)
    return posts


def metric_rows(tmp_path):
    return [json.loads(line) for line in (tmp_path / "metrics" / "idle-poll.jsonl").read_text().splitlines()]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (load(2, waiting=3), 5),
        ({"loads": [load(0)["loads"][0], load(1)["loads"][0]]}, 1),
        ([{"num_reqs": 3}, {"num_total_reqs": 2}], 5),
        ({"total_reqs": 4}, 4),
        ({"total_running_reqs": 1, "total_waiting_reqs": 2}, 3),
    ],
)
def test_known_load_schemas(value, expected):
    assert control.num_requests_from_load(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        None, "unknown", 0, True, [], {}, {"loads": []}, {"loads": {}},
        {"num_running_reqs": 0}, {"num_waiting_reqs": 0},
        {"num_running_reqs": False, "num_waiting_reqs": 0},
        {"num_running_reqs": 0, "num_waiting_reqs": -1},
        {"num_reqs": True}, {"num_reqs": -1}, {"num_reqs": 0.0},
        {"num_reqs": 0, "num_waiting_reqs": False},
    ],
)
def test_unknown_or_invalid_load_cannot_be_idle(value):
    with pytest.raises(ValueError):
        control.num_requests_from_load(value)


def test_adaptive_returns_soon_after_two_idle_observations(monkeypatch, clock, tmp_path):
    posts = mock_server(monkeypatch, [load(1), load(0), load(0)])
    asyncio.run(control.abort_server_until_idle("http://server", rollout_id=7))
    row = metric_rows(tmp_path)[0]
    assert clock.now == pytest.approx(0.15)
    assert posts == [("http://server/abort_request", 0.0)]
    assert row["succeeded"] and row["final_num_requests"] == 0
    assert row["rollout_id"] == 7 and row["idle_policy"] == "adaptive"
    assert row["abort_count"] == 1 and row["poll_count"] == 3
    assert row["wall_s"] == pytest.approx(0.15)
    assert row["sleep_s"] == pytest.approx(0.15)


def test_adaptive_requires_consecutive_idle_observations(monkeypatch, clock, tmp_path):
    mock_server(monkeypatch, [load(0), load(1), load(0), load(0)])
    asyncio.run(control.abort_server_until_idle("http://server"))
    assert metric_rows(tmp_path)[0]["observation_counts"] == [0, 1, 0, 0]
    assert clock.now == pytest.approx(0.35)


def test_adaptive_reissues_abort_only_at_retry_cadence(monkeypatch, clock, tmp_path):
    posts = mock_server(monkeypatch, [load(1)] * 100)
    with pytest.raises(TimeoutError):
        asyncio.run(control.abort_server_until_idle("http://server", timeout=7))
    assert [at for _, at in posts] == pytest.approx([0, 3, 6])
    assert clock.now == pytest.approx(7)
    assert max(clock.sleeps) <= 0.5
    row = metric_rows(tmp_path)[0]
    assert not row["succeeded"] and row["final_num_requests"] == 1
    assert row["abort_count"] == 3 and row["sleep_s"] == pytest.approx(7)


def test_explicit_retry_interval_controls_abort_cadence(monkeypatch, clock):
    posts = mock_server(monkeypatch, [load(1)] * 100)
    with pytest.raises(TimeoutError):
        asyncio.run(control.abort_server_until_idle("http://server", retry_interval=1, timeout=2.1))
    assert [at for _, at in posts] == pytest.approx([0, 1, 2])


@pytest.mark.parametrize("policy", ["reference", "adaptive"])
@pytest.mark.parametrize("response", [ConnectionError("offline"), {"loads": [{"changed_schema": 0}]}])
def test_load_failure_propagates_and_records_failure(monkeypatch, clock, tmp_path, policy, response):
    monkeypatch.setenv("SLIME_ABORT_IDLE_POLICY", policy)
    mock_server(monkeypatch, [response])
    with pytest.raises((ConnectionError, ValueError)):
        asyncio.run(control.abort_server_until_idle("http://server"))
    row = metric_rows(tmp_path)[0]
    assert not row["succeeded"]
    assert row["final_num_requests"] is None
    if isinstance(response, dict):
        assert "changed_schema" in row["last_load_json"]


def test_abort_failure_does_not_confirm_idle(monkeypatch, clock, tmp_path):
    gets = []

    async def post(*args, **kwargs):
        raise ConnectionError("abort endpoint offline")

    async def get(*args):
        gets.append(args)
        assert len(gets) == 1, "load must not be accepted after a failed abort"
        return load(0)

    monkeypatch.setattr(control, "post", post)
    monkeypatch.setattr(control, "get", get)
    with pytest.raises(ConnectionError):
        asyncio.run(control.abort_server_until_idle("http://server"))
    assert metric_rows(tmp_path)[0]["poll_count"] == 0


def test_cancellation_propagates(monkeypatch, clock, tmp_path):
    mock_server(monkeypatch, [asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(control.abort_server_until_idle("http://server"))
    assert metric_rows(tmp_path)[0]["error"].startswith("CancelledError:")
    assert not metric_rows(tmp_path)[0]["succeeded"]


def test_http_calls_are_bounded_by_remaining_deadline(monkeypatch, clock):
    mock_server(monkeypatch, [load(1), load(0), load(0)])
    actual_wait_for = asyncio.wait_for
    remaining = []

    async def wait_for(operation, *, timeout):
        remaining.append(timeout)
        return await actual_wait_for(operation, timeout=timeout)

    monkeypatch.setattr(control.asyncio, "wait_for", wait_for)
    asyncio.run(control.abort_server_until_idle("http://server", timeout=5))
    assert remaining == pytest.approx([5, 5, 5, 4.95, 4.85])


def test_reference_default_preserves_three_second_cadence(monkeypatch, clock, tmp_path):
    monkeypatch.delenv("SLIME_ABORT_IDLE_POLICY")
    posts = mock_server(monkeypatch, [load(1), load(0)])
    asyncio.run(control.abort_server_until_idle("http://server"))
    assert clock.sleeps == [3]
    assert [at for _, at in posts] == [0, 3]
    row = metric_rows(tmp_path)[0]
    assert row["idle_policy"] == "reference" and row["poll_count"] == 2


def test_multiple_servers_wait_for_the_slower_server(monkeypatch, clock, tmp_path):
    counts = {"fast": iter([0, 0]), "slow": iter([2, 1, 0, 0])}
    preflight = set()

    async def post(url, payload, *, max_retries):
        return None

    async def get(url):
        server = url.split("/")[2]
        if server not in preflight:
            preflight.add(server)
            return load(0)
        return load(next(counts[server]))

    monkeypatch.setattr(control, "post", post)
    monkeypatch.setattr(control, "get", get)
    asyncio.run(control.abort_servers_until_idle(["http://fast", "http://slow"], rollout_id=4))
    rows = {row["server_url"]: row for row in metric_rows(tmp_path)}
    assert rows["http://fast"]["poll_count"] == 2
    assert rows["http://slow"]["poll_count"] == 4
    assert all(row["succeeded"] and row["rollout_id"] == 4 for row in rows.values())


@pytest.mark.parametrize("value", [0, -1, True, "3", float("nan"), float("inf")])
def test_invalid_retry_interval_is_rejected(monkeypatch, clock, value):
    with pytest.raises(ValueError):
        asyncio.run(control.abort_server_until_idle("http://server", retry_interval=value))


def test_unknown_policy_is_rejected(monkeypatch, clock):
    monkeypatch.setenv("SLIME_ABORT_IDLE_POLICY", "typo")
    with pytest.raises(ValueError, match="Unknown SLIME_ABORT_IDLE_POLICY"):
        asyncio.run(control.abort_server_until_idle("http://server"))


def test_stale_idle_snapshot_is_not_accepted(monkeypatch, clock, tmp_path):
    mock_server(monkeypatch, [load(0, timestamp=999), load(0, timestamp=999), load(0), load(0)])
    asyncio.run(control.abort_server_until_idle("http://server"))
    row = metric_rows(tmp_path)[0]
    assert row["poll_count"] == 4
    assert row["last_snapshot_epoch_s"] == [1000]
    assert row["succeeded"]


def test_snapshot_can_stay_unchanged_after_fresh_idle_publish(monkeypatch, clock, tmp_path):
    mock_server(monkeypatch, [load(0), load(0)])
    asyncio.run(control.abort_server_until_idle("http://server"))
    assert metric_rows(tmp_path)[0]["poll_count"] == 2


def test_permanently_stale_idle_snapshot_times_out(monkeypatch, clock, tmp_path):
    mock_server(monkeypatch, [load(0, timestamp=999)] * 20)
    with pytest.raises(TimeoutError):
        asyncio.run(control.abort_server_until_idle("http://server", timeout=1))
    assert not metric_rows(tmp_path)[0]["succeeded"]


@pytest.mark.parametrize("policy", ["reference", "adaptive"])
@pytest.mark.parametrize("ranks", [[0], [0, 0], [0, 2]])
def test_incomplete_or_duplicate_dp_ranks_cannot_be_idle(monkeypatch, clock, policy, ranks):
    monkeypatch.setenv("SLIME_ABORT_IDLE_POLICY", policy)
    monkeypatch.setenv("SLIME_ABORT_EXPECTED_DP_SIZE", "2")
    response = load(0)
    response["loads"] = [{**response["loads"][0], "dp_rank": rank} for rank in ranks]
    # Use the same response for preflight too, testing that coverage is checked
    # before as well as after abort.
    async def get(*args):
        return response

    async def post(*args, **kwargs):
        return None

    monkeypatch.setattr(control, "get", get)
    monkeypatch.setattr(control, "post", post)
    with pytest.raises(ValueError, match="DP coverage"):
        asyncio.run(control.abort_server_until_idle("http://server"))


def test_adaptive_discovers_dp_size_from_server_info(monkeypatch, clock, tmp_path):
    monkeypatch.delenv("SLIME_ABORT_EXPECTED_DP_SIZE")
    gets = []

    async def get(url):
        gets.append(url)
        return {"dp_size": 1} if url.endswith("/server_info") else load(0)

    async def post(*args, **kwargs):
        return None

    monkeypatch.setattr(control, "get", get)
    monkeypatch.setattr(control, "post", post)
    asyncio.run(control.abort_server_until_idle("http://server"))
    assert gets[0] == "http://server/server_info"
    assert len(gets) == 4
    assert metric_rows(tmp_path)[0]["expected_dp_size"] == 1


@pytest.mark.parametrize("timestamp", [None, False, -1, float("nan"), float("inf"), "1000"])
def test_invalid_snapshot_timestamp_is_rejected(monkeypatch, clock, timestamp):
    mock_server(monkeypatch, [load(0, timestamp=timestamp)])
    with pytest.raises(ValueError, match="snapshot timestamp"):
        asyncio.run(control.abort_server_until_idle("http://server"))


@pytest.mark.parametrize("timestamp", [None, 1000, "nonsense", "1970-01-01T00:16:40"])
def test_invalid_server_timestamp_is_rejected(monkeypatch, clock, timestamp):
    response = load(0)
    response["timestamp"] = timestamp

    async def get(*args):
        return response

    monkeypatch.setattr(control, "get", get)
    with pytest.raises(ValueError, match="timestamp"):
        asyncio.run(control.abort_server_until_idle("http://server"))


def test_every_dp_rank_must_have_a_fresh_idle_snapshot(monkeypatch, clock, tmp_path):
    monkeypatch.setenv("SLIME_ABORT_EXPECTED_DP_SIZE", "2")
    stale = load(0)
    stale["loads"].append({**stale["loads"][0], "dp_rank": 1, "timestamp": 999})
    fresh = load(0)
    fresh["loads"].append({**fresh["loads"][0], "dp_rank": 1})
    responses = iter([fresh, stale, stale, fresh, fresh])

    async def get(*args):
        return next(responses)

    async def post(*args, **kwargs):
        return None

    monkeypatch.setattr(control, "get", get)
    monkeypatch.setattr(control, "post", post)
    asyncio.run(control.abort_server_until_idle("http://server"))
    row = metric_rows(tmp_path)[0]
    assert row["poll_count"] == 4 and row["last_snapshot_epoch_s"] == [1000, 1000]


def test_http_timeout_propagates_without_an_idle_success(monkeypatch, clock, tmp_path):
    mock_server(monkeypatch, [load(0)])

    async def timeout(operation, *, timeout):
        operation.close()
        raise TimeoutError("simulated HTTP deadline")

    monkeypatch.setattr(control.asyncio, "wait_for", timeout)
    with pytest.raises(TimeoutError, match="simulated HTTP deadline"):
        asyncio.run(control.abort_server_until_idle("http://server"))
    assert not metric_rows(tmp_path)[0]["succeeded"]
