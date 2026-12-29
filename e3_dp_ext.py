import threading
import time


class E3DPExt:
    def probe_groups(self):
        from vllm.distributed.parallel_state import (
            get_dp_group,
            get_pp_group,
            get_tp_group,
            get_world_group,
        )

        wg = get_world_group()
        return {
            "rank": self.rank,
            "dp_rank": self.parallel_config.data_parallel_rank,
            "world_size": wg.world_size,
            "world_ranks": list(wg.ranks),
            "tp_world_size": get_tp_group().world_size,
            "pp_world_size": get_pp_group().world_size,
            "dp_world_size": get_dp_group().world_size,
            "num_committed": (
                self.model_runner.extensible_kv_cache.num_committed_blocks
                if getattr(self.model_runner, "extensible_kv_cache", None) is not None
                else None
            ),
        }

    def min_on_dp0_only(self, timeout_s: float = 30.0):
        from vllm.v1.worker.gpu_worker import _min_across_ranks

        dp_rank = self.parallel_config.data_parallel_rank
        if dp_rank != 0:
            return {"dp_rank": dp_rank, "skipped": True, "blocked": False}
        res = {}

        def _call():
            t0 = time.perf_counter()
            try:
                val = _min_across_ranks(1)
                res["value"] = val
                res["elapsed_s"] = round(time.perf_counter() - t0, 3)
            except Exception as e:
                res["error"] = f"{type(e).__name__}: {e}"

        th = threading.Thread(target=_call, daemon=True)
        th.start()
        th.join(timeout=timeout_s)
        return {
            "dp_rank": dp_rank,
            "timeout_s": timeout_s,
            "blocked": th.is_alive(),
            "result": res,
        }
