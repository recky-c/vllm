import gc
import json
import os
import subprocess
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from common import QWEN3_4B, save_json


def p1_explicit_bytes():
    import torch
    from vllm import LLM

    llm = LLM(
        model=QWEN3_4B,
        max_model_len=2048,
        kv_cache_memory_bytes=8 * 1024**3,
        enforce_eager=False,
        dtype="bfloat16",
    )
    ec = llm.llm_engine.engine_core.engine_core
    r = ec.model_executor.driver_worker.worker.model_runner
    return {
        "enable_extensible_kv_cache_config": ec.vllm_config.cache_config.enable_extensible_kv_cache,
        "extensible_kv_cache_is_none": r.extensible_kv_cache is None,
        "num_gpu_blocks": r.kv_cache_config.num_blocks,
    }


def p2_capacity_cap():
    from vllm import LLM

    llm = LLM(
        model=QWEN3_4B,
        max_model_len=2048,
        gpu_memory_utilization=0.30,
        enforce_eager=False,
        dtype="bfloat16",
    )
    ec = llm.llm_engine.engine_core.engine_core
    kv = ec.model_executor.driver_worker.worker.model_runner.extensible_kv_cache
    assert kv is not None
    cap = kv.capacity_blocks
    init_c = kv.num_committed_blocks
    kv.commit(2 * cap, shrink=False)
    after_c = kv.num_committed_blocks
    return {
        "capacity_blocks": cap,
        "committed_init": init_c,
        "requested_commit": 2 * cap,
        "committed_after": after_c,
        "clamped_to_capacity": after_c == cap,
    }


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "p1":
        save_json("e6_p1.json", p1_explicit_bytes())
    elif mode == "p2":
        save_json("e6_p2.json", p2_capacity_cap())
    else:
        out = {}
        for k in ("p1", "p2"):
            rc = subprocess.run([sys.executable, __file__, k]).returncode
            fp = f"results/e6_{k}.json"
            out[k] = json.load(open(fp)) if rc == 0 and os.path.exists(fp) else {"failed": True, "rc": rc}
        save_json("e6_capacity.json", out)
