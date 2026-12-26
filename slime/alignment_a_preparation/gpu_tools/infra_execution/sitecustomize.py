"""Task-local bootstrap; reuse the proven P13 loader without its lifecycle probes."""
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import runpy
import sys


if os.environ.get("SLIME_INFRA_RUN_DIR"):
    runpy.run_path(str(Path(__file__).parents[1] / "p13_online" / "sitecustomize.py"))

    class MetricsLoader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            method = getattr(self.original, "create_module", None)
            return method(spec) if method else None

        def exec_module(self, module):
            self.original.exec_module(module)
            if module.__name__ == "slime.backends.megatron_utils.stateless_adam":
                if os.environ.get("SLIME_INFRA_OPTIMIZER_VARIANT") == "inplace-mul":
                    import optimizer_inplace
                    optimizer_inplace.install(module)
                elif os.environ.get("SLIME_INFRA_OPTIMIZER_VARIANT") == "scratch":
                    import optimizer_scratch
                    optimizer_scratch.install(module)
                return
            import runtime_metrics
            if module.__name__ == "slime.utils.p1_profile":
                runtime_metrics.install_spans(module)
            elif module.__name__ == "slime.utils.rl_iteration_timer":
                runtime_metrics.install_iteration_timer(module)
            else:
                runtime_metrics.install_actor(module)

    class MetricsFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname not in {
                "slime.utils.p1_profile",
                "slime.utils.rl_iteration_timer",
                "slime.backends.megatron_utils.actor",
                "slime.backends.megatron_utils.stateless_adam",
            }:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                raise ImportError("Runtime measurement target missing: " + fullname)
            spec.loader = MetricsLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, MetricsFinder())
