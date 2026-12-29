import json
import os
import subprocess
import sys

from common import QWEN3_4B, live_resize_kv_cache, save_json


def run_mode(update_warmup_cap: bool):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM
    from vllm.v1.worker.gpu.warmup import (
        preserve_serving_state,
        run_kv_cache_sizing_warmup,
        warmup_kernels,
    )

    llm = LLM(
        model=QWEN3_4B,
        max_model_len=4096,
        gpu_memory_utilization=0.35,
        enable_prefix_caching=True,
        enforce_eager=False,
        dtype="bfloat16",
    )
    ec = llm.llm_engine.engine_core.engine_core
    worker = ec.model_executor.driver_worker.worker
    r = worker.model_runner
    kv = r.extensible_kv_cache
    assert kv is not None

    n_init = kv.num_committed_blocks
    phys_init = kv.physical_bytes
    wcap_init = kv.warmup_committable_blocks
    n_low = 64

    live_resize_kv_cache(ec, n_low, update_torch_limit=True, update_warmup_cap=update_warmup_cap)
    out = {
        "update_warmup_cap": update_warmup_cap,
        "n_init": n_init,
        "phys_init": phys_init,
        "warmup_cap_init": wcap_init,
        "max_num_seqs": r.scheduler_config.max_num_seqs,
        "n_low": n_low,
        "after_shrink": {
            "blocks": kv.num_committed_blocks,
            "phys": kv.physical_bytes,
            "warmup_cap": kv.warmup_committable_blocks,
        },
    }

    for step_name, fn in [
        ("after_recapture", lambda: (r.cudagraph_manager.release_graphs(), r.capture_model())),
        (
            "after_sizing_warmup",
            lambda: _run_sizing(r, worker),
        ),
        (
            "after_warmup_kernels",
            lambda: warmup_kernels(r, worker.execute_model, worker.sample_tokens),
        ),
    ]:
        try:
            fn()
            out[step_name] = {
                "blocks": kv.num_committed_blocks,
                "phys": kv.physical_bytes,
                "regrew": kv.num_committed_blocks > n_low,
            }
        except Exception as e:
            out[step_name] = {
                "error": f"{type(e).__name__}: {str(e)[:500]}",
                "blocks": kv.num_committed_blocks,
                "phys": kv.physical_bytes,
                "regrew": kv.num_committed_blocks > n_low,
            }

    out["regrew_on_any"] = any(
        out.get(k, {}).get("regrew", False)
        for k in ("after_recapture", "after_sizing_warmup", "after_warmup_kernels")
    )
    return out


def _run_sizing(r, worker):
    from vllm.v1.worker.gpu.warmup import preserve_serving_state, run_kv_cache_sizing_warmup

    with preserve_serving_state(r):
        run_kv_cache_sizing_warmup(r, worker.execute_model, worker.sample_tokens)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "without_cap":
        save_json("e2_low64_without_cap.json", run_mode(False))
    elif mode == "with_cap":
        save_json("e2_low64_with_cap.json", run_mode(True))
    else:
        merged = {}
        for k in ("without_cap", "with_cap"):
            rc = subprocess.run([sys.executable, __file__, k]).returncode
            fp = f"results/e2_low64_{k}.json"
            merged[k] = json.load(open(fp)) if rc == 0 and os.path.exists(fp) else {"failed": True, "rc": rc}
        save_json("e2_regrow_low64.json", merged)
