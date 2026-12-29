import gc
import os
import statistics
import sys
import traceback

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from common import (
    MODEL_ROOT,
    PROMPTS,
    QWEN3_4B,
    compare_outputs,
    rebuild_scheduler_kv_manager,
    run_prompts,
    save_json,
)

CASES = {
    "qwen3_4b_tp2": {
        "model": QWEN3_4B,
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.35,
        "dtype": "bfloat16",
        "compiled": True,
        "cold_parity": True,
        "num_prompts": 8,
        "max_tokens": 32,
        "cycles": 5,
    },
    "moe_tp2": {
        "model": f"{MODEL_ROOT}/Qwen3-30B-A3B",
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.60,
        "dtype": "bfloat16",
        "moe_backend": "triton",
        "compiled": False,
        "cold_parity": True,
        "num_prompts": 4,
        "max_tokens": 24,
        "cycles": 3,
    },
    "gdn_tp2": {
        "model": f"{MODEL_ROOT}/Qwen3.5-35B-A3B",
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.70,
        "dtype": "bfloat16",
        "moe_backend": "triton",
        "compiled": False,
        "cold_parity": False,
        "num_prompts": 4,
        "max_tokens": 24,
        "cycles": 3,
    },
}


def resize_tp2_full(llm, ec, new_blocks: int):
    import time

    t0 = time.perf_counter()
    ec.reset_prefix_cache()
    t_rpc0 = time.perf_counter()
    wres = llm.collective_rpc("resize_kv_only", args=(new_blocks,))
    rpc_ms = (time.perf_counter() - t_rpc0) * 1000.0
    rebuild_scheduler_kv_manager(ec, new_blocks)
    total_ms = (time.perf_counter() - t0) * 1000.0
    sched_blocks = ec.scheduler.kv_cache_manager.block_pool.num_gpu_blocks
    assert sched_blocks == new_blocks, f"scheduler blocks {sched_blocks} != {new_blocks}"
    assert all(r["num_committed"] == new_blocks for r in wres), f"worker mismatch: {wres}"
    return wres, rpc_ms, total_ms


def per_prompt_diffs(ref, cand):
    diffs = []
    for i, (r, c) in enumerate(zip(ref, cand)):
        same_tok = r["token_ids"] == c["token_ids"]
        max_lp = max((abs(a - b) for a, b in zip(r["top1_logprobs"], c["top1_logprobs"])), default=0.0)
        if not same_tok or max_lp > 1e-4:
            diffs.append({"prompt_idx": i, "same_tokens": same_tok, "max_lp_diff": round(max_lp, 6)})
    return diffs


def main():
    import torch
    from vllm import LLM
    from vllm.config.compilation import CompilationConfig, CompilationMode

    case = sys.argv[1]
    cfg = CASES[case]
    out = {"case": case, "config": cfg, "mp_mode": os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"]}
    try:
        kwargs = dict(
            model=cfg["model"],
            tensor_parallel_size=2,
            max_model_len=cfg["max_model_len"],
            gpu_memory_utilization=cfg["gpu_memory_utilization"],
            enable_prefix_caching=True,
            enforce_eager=False,
            dtype=cfg["dtype"],
            worker_extension_cls="e1_redo.E1TPWorkerExt",
        )
        if not cfg["compiled"]:
            kwargs["compilation_config"] = CompilationConfig(mode=CompilationMode.NONE)
        if cfg.get("moe_backend"):
            kwargs["moe_backend"] = cfg["moe_backend"]

        llm = LLM(**kwargs)
        ec = llm.llm_engine.engine_core.engine_core
        init = llm.collective_rpc("get_kv_state")
        out["init_states"] = init
        out["scheduler_blocks_init"] = ec.scheduler.kv_cache_manager.block_pool.num_gpu_blocks
        n_init = min(s["num_committed"] for s in init)
        n_half = max(64, n_init // 2)
        out["n_init"] = n_init
        out["n_half"] = n_half

        ps = PROMPTS[:cfg["num_prompts"]]
        mt = cfg["max_tokens"]
        ref1 = run_prompts(llm, ps, max_tokens=mt)
        ec.reset_prefix_cache()
        ref2 = run_prompts(llm, ps, max_tokens=mt)
        mb, tp, lpb = compare_outputs(ref1, ref2)
        out["baseline_stock_vs_stock"] = {
            "exact": mb,
            "total": tp,
            "max_lp_diff": round(lpb, 6),
            "diffs": per_prompt_diffs(ref1, ref2),
        }

        s_rpc, g_rpc, s_tot, g_tot = [], [], [], []
        stable = True
        caps_ok = True
        for _ in range(cfg["cycles"]):
            sr, sr_ms, st_ms = resize_tp2_full(llm, ec, n_half)
            s_rpc.append(sr_ms)
            s_tot.append(st_ms)
            stable &= all(s["base_ptr"] == i["base_ptr"] for i, s in zip(init, sr))
            caps_ok &= all(s["captures"] == i["captures"] for i, s in zip(init, sr))

            gr, gr_ms, gt_ms = resize_tp2_full(llm, ec, n_init)
            g_rpc.append(gr_ms)
            g_tot.append(gt_ms)
            stable &= all(g["base_ptr"] == i["base_ptr"] for i, g in zip(init, gr))
            caps_ok &= all(g["captures"] == i["captures"] for i, g in zip(init, gr))

        resize_tp2_full(llm, ec, n_half)
        out_half = run_prompts(llm, ps, max_tokens=mt)
        resize_tp2_full(llm, ec, n_init)
        out_regrow = run_prompts(llm, ps, max_tokens=mt)

        out["scheduler_blocks_verified"] = True
        out["base_ptr_stable_all_ranks"] = stable
        out["captures_unchanged_all_ranks"] = caps_ok
        out["shrink_rpc_ms_median"] = round(statistics.median(s_rpc), 2)
        out["grow_rpc_ms_median"] = round(statistics.median(g_rpc), 2)
        out["shrink_total_ms_median"] = round(statistics.median(s_tot), 2)
        out["grow_total_ms_median"] = round(statistics.median(g_tot), 2)

        for label, a, b in [
            ("half_vs_ref1", ref1, out_half),
            ("half_vs_ref2", ref2, out_half),
            ("regrow_vs_ref1", ref1, out_regrow),
            ("regrow_vs_ref2", ref2, out_regrow),
            ("half_vs_regrow", out_regrow, out_half),
        ]:
            m, t, lp = compare_outputs(a, b)
            out[label] = {
                "exact": m,
                "total": t,
                "max_lp_diff": round(lp, 6),
                "diffs": per_prompt_diffs(a, b),
            }

        del llm, ec
        gc.collect()
        torch.cuda.empty_cache()

        if cfg["cold_parity"]:
            ckw = dict(kwargs)
            ckw.pop("worker_extension_cls", None)
            ckw["num_gpu_blocks_override"] = n_half
            llm_c = LLM(**ckw)
            cold_half = run_prompts(llm_c, ps, max_tokens=mt)
            mc, tc, lpc = compare_outputs(cold_half, out_half)
            out["parity_half_vs_cold"] = {
                "exact": mc,
                "total": tc,
                "max_lp_diff": round(lpc, 6),
                "diffs": per_prompt_diffs(cold_half, out_half),
            }
            del llm_c
            gc.collect()
            torch.cuda.empty_cache()
        out["ok"] = True
    except Exception as e:
        out["ok"] = False
        out["error_type"] = type(e).__name__
        out["error"] = str(e)[:1000]
        out["traceback_tail"] = traceback.format_exc()[-2000:]
    save_json(f"e9_{case}.json", out)


if __name__ == "__main__":
    main()
