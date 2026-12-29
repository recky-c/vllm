# Note: For this repro package, e7_models.py is used for the `mla` case
# (results/e7_mla.json). TP=2 MoE/GDN and EAGLE3/Mamba2 cases are superseded
# by e9_tp2_fixed.py (with lockstep scheduler rebuild) and
# e10_hybrid_eagle_parity.py (with cold fp8 parity & KVBlockZeroer checks).
import gc
import os
import statistics
import sys
import traceback

from common import (
    MODEL_ROOT,
    PROMPTS,
    compare_outputs,
    get_base_ptr,
    live_resize_kv_cache,
    run_prompts,
    save_json,
)

CASES = {
    "mla": {
        "model": f"{MODEL_ROOT}/DeepSeek-V2-Lite-Chat",
        "tp": 1,
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.60,
        "trust_remote_code": True,
        "dtype": "bfloat16",
        "moe_backend": "triton",
    },
    "mamba": {
        "model": f"{MODEL_ROOT}/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
        "tp": 1,
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.70,
        "trust_remote_code": True,
        "dtype": "auto",
    },
    "eagle3": {
        "model": f"{MODEL_ROOT}/Qwen3-4B",
        "tp": 1,
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.45,
        "dtype": "bfloat16",
        "speculative_config": {
            "method": "eagle3",
            "model": f"{MODEL_ROOT}/Qwen3-4B_eagle3",
            "num_speculative_tokens": 3,
        },
    },
    "moe_tp2": {
        "model": f"{MODEL_ROOT}/Qwen3-30B-A3B",
        "tp": 2,
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.60,
        "dtype": "bfloat16",
        "moe_backend": "triton",
    },
    "gdn_tp2": {
        "model": f"{MODEL_ROOT}/Qwen3.5-35B-A3B",
        "tp": 2,
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.70,
        "dtype": "bfloat16",
        "moe_backend": "triton",
    },
}


class E7TPExt:
    def get_kv_state(self):
        from vllm.compilation.counter import compilation_counter

        kv = self.model_runner.extensible_kv_cache
        return {
            "rank": self.rank,
            "num_committed": kv.num_committed_blocks if kv else None,
            "capacity": kv.capacity_blocks if kv else None,
            "phys_bytes": kv.physical_bytes if kv else None,
            "base_ptr": hex(get_base_ptr(kv)) if kv else None,
            "captures": compilation_counter.num_gpu_runner_capture_triggers,
            "pool_ids": list(self.model_runner.kv_cache_config.block_pool_ids),
        }

    def resize_kv_only(self, new_blocks: int):
        import time
        import torch
        from vllm.compilation.counter import compilation_counter
        from vllm.v1.kv_cache_interface import KVCacheViews
        from vllm.v1.worker.extensible_kv_cache import registers_kv_cache_memory
        from vllm.v1.worker.gpu.attn_utils import bind_kv_caches

        t0 = time.perf_counter()
        r = self.model_runner
        kv = r.extensible_kv_cache
        old_b = kv.num_committed_blocks
        old_p = kv.physical_bytes
        new_p = kv.physical_bytes_for(new_blocks)
        old_lim = kv.torch_memory_limit
        defrag = registers_kv_cache_memory(r.vllm_config)
        if new_blocks > old_b:
            torch.cuda.empty_cache()
            if old_lim is not None:
                kv.set_torch_memory_limit(max(0, old_lim - (new_p - old_p)))
            kv.commit(new_blocks, defragment=defrag, shrink=False)
        elif new_blocks < old_b:
            kv.commit(new_blocks, defragment=defrag, shrink=True)
            if old_lim is not None:
                kv.set_torch_memory_limit(old_lim + (old_p - new_p))
        kv.warmup_committable_blocks = kv.num_committed_blocks
        r.kv_cache_config.num_blocks = kv.num_committed_blocks
        layout = r.cache_config.get_resolved_kv_cache_layout()
        old_views_obj = r.kv_caches_by_layer
        old_memory = getattr(old_views_obj, "memory", None)
        old_kbs = getattr(old_views_obj, "kernel_block_sizes", tuple(r.kernel_block_sizes))
        views = dict(old_views_obj)
        committed = kv.committed_views(r.kv_cache_config, layout, r.kernel_block_sizes)
        if committed is not None:
            attn_groups = [g for gs in r.attn_groups + getattr(r.speculator, "attn_groups", []) for g in gs]
            fc = r.compilation_config.static_forward_context
            host_layers = {ln for t in r.kv_cache_config.kv_cache_tensors if t.host_resident for ln in t.layers}
            views = bind_kv_caches(
                views | committed,
                {k: v for k, v in fc.items() if k not in host_layers},
                r.kv_cache_config,
                r.vllm_config,
                attn_groups,
            )
            r.kv_caches = [c for c in views.values() if c.device == r.device]
        if old_memory is not None:
            r.kv_caches_by_layer = KVCacheViews(views, kv.committed_memory(old_memory), old_kbs)
        else:
            r.kv_caches_by_layer = views
        self.cache_config.num_gpu_blocks = kv.num_committed_blocks
        torch.cuda.synchronize()
        return {
            "rank": self.rank,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "num_committed": kv.num_committed_blocks,
            "phys_bytes": kv.physical_bytes,
            "base_ptr": hex(get_base_ptr(kv)),
            "captures": compilation_counter.num_gpu_runner_capture_triggers,
        }


def run_tp1(case, cfg):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from vllm import LLM
    from vllm.compilation.counter import compilation_counter
    from vllm.config.compilation import CompilationConfig, CompilationMode

    res = {"case": case, "config": cfg}
    kwargs = dict(
        model=cfg["model"],
        max_model_len=cfg["max_model_len"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        enable_prefix_caching=True,
        enforce_eager=False,
        dtype=cfg["dtype"],
        compilation_config=CompilationConfig(mode=CompilationMode.NONE),
    )
    if cfg.get("trust_remote_code"):
        kwargs["trust_remote_code"] = True
    if cfg.get("speculative_config"):
        kwargs["speculative_config"] = cfg["speculative_config"]
    if cfg.get("moe_backend"):
        kwargs["moe_backend"] = cfg["moe_backend"]

    try:
        llm = LLM(**kwargs)
        ec = llm.llm_engine.engine_core.engine_core
        r = ec.model_executor.driver_worker.worker.model_runner
        kv = r.extensible_kv_cache
        res["extensible_enabled"] = kv is not None
        res["layout"] = str(r.cache_config.get_resolved_kv_cache_layout().name)
        res["block_pool_ids"] = list(r.kv_cache_config.block_pool_ids)
        res["num_groups"] = len(r.kv_cache_config.kv_cache_groups)
        res["group_block_sizes"] = [g.block_size for g in r.kv_cache_config.kv_cache_groups]
        res["attn_backends"] = sorted({
            str(g.backend.get_name())
            for gs in r.attn_groups
            for g in gs
        })
        if kv is None:
            res["resize_ok"] = False
            res["reason"] = "extensible_kv_cache is None"
            return res

        cap_before = compilation_counter.num_gpu_runner_capture_triggers
        bptr0 = get_base_ptr(kv)
        n_init = kv.num_committed_blocks
        phys_init = kv.physical_bytes
        n_half = max(64, n_init // 2)
        res["n_init"] = n_init
        res["n_half"] = n_half
        res["phys_init"] = phys_init
        res["base_ptr"] = hex(bptr0)

        ref = run_prompts(llm, PROMPTS[:4], max_tokens=24)
        ec.reset_prefix_cache()
        ref2 = run_prompts(llm, PROMPTS[:4], max_tokens=24)
        mb, tpb, lpb = compare_outputs(ref, ref2)
        res["baseline_stock_vs_stock"] = {"exact": mb, "total": tpb, "max_lp_diff": round(lpb, 6)}
        s_ms, g_ms = [], []
        stable = True
        for _ in range(3):
            rs = live_resize_kv_cache(ec, n_half, update_torch_limit=True, update_warmup_cap=True)
            s_ms.append(rs["elapsed_ms"])
            stable &= (get_base_ptr(kv) == bptr0)
            rg = live_resize_kv_cache(ec, n_init, update_torch_limit=True, update_warmup_cap=True)
            g_ms.append(rg["elapsed_ms"])
            stable &= (get_base_ptr(kv) == bptr0)
        live_resize_kv_cache(ec, n_half, update_torch_limit=True, update_warmup_cap=True)
        out_half = run_prompts(llm, PROMPTS[:4], max_tokens=24)
        live_resize_kv_cache(ec, n_init, update_torch_limit=True, update_warmup_cap=True)
        out_regrow = run_prompts(llm, PROMPTS[:4], max_tokens=24)
        cap_after = compilation_counter.num_gpu_runner_capture_triggers
        mh, tp, lph = compare_outputs(ref, out_half)
        mr, _, lpr = compare_outputs(ref, out_regrow)
        res["resize_ok"] = True
        res["base_ptr_stable"] = stable
        res["shrink_ms_median"] = round(statistics.median(s_ms), 2)
        res["grow_ms_median"] = round(statistics.median(g_ms), 2)
        res["captures_before"] = cap_before
        res["captures_after"] = cap_after
        res["parity_half_vs_stock"] = {"exact": mh, "total": tp, "max_lp_diff": round(lph, 6)}
        res["parity_regrow_vs_stock"] = {"exact": mr, "total": tp, "max_lp_diff": round(lpr, 6)}

        # Also attempt dtype switch to fp8 using the naive Attention-only switcher (to record real failure modes on non-dense!)
        try:
            from vllm.config import get_layers_from_vllm_config
            from vllm.model_executor.layers.attention.attention import Attention

            attn_layers = get_layers_from_vllm_config(ec.vllm_config, Attention)
            res["num_attention_layers"] = len(attn_layers)
            try:
                from vllm.model_executor.layers.attention.mla_attention import MLAAttention
                res["num_mla_layers"] = len(get_layers_from_vllm_config(ec.vllm_config, MLAAttention))
            except Exception as me:
                res["num_mla_layers_error"] = f"{type(me).__name__}: {me}"
            bs_before = [g.block_size for g in r.kv_cache_config.kv_cache_groups]
            if len(attn_layers) == 0:
                res["dtype_switch_fp8"] = {
                    "ok": False,
                    "error": "no Attention layers found (model uses MLAAttention)",
                    "block_size_before": bs_before,
                }
            else:
                from e1_redo import switch_kv_cache_dtype
                sw = switch_kv_cache_dtype(ec, "fp8")
                bs_after = [g.block_size for g in r.kv_cache_config.kv_cache_groups]
                o_fp8 = run_prompts(llm, PROMPTS[:2], max_tokens=8)
                res["dtype_switch_fp8"] = {
                    "ok": True,
                    "info": sw,
                    "block_size_before": bs_before,
                    "block_size_after": bs_after,
                    "sample": o_fp8[0]["text"][:80],
                }
        except Exception as e:
            res["dtype_switch_fp8"] = {
                "ok": False,
                "error_type": type(e).__name__,
                "error": str(e)[:500],
            }

        del llm, ec, r, kv
        gc.collect()
        torch.cuda.empty_cache()

        # Independent cold parity at n_half (if resize_ok)
        try:
            ckw = dict(kwargs)
            ckw["num_gpu_blocks_override"] = n_half
            llm_c = LLM(**ckw)
            cold_half = run_prompts(llm_c, PROMPTS[:4], max_tokens=24)
            mc, tpc, lpc = compare_outputs(cold_half, out_half)
            res["parity_half_vs_cold"] = {"exact": mc, "total": tpc, "max_lp_diff": round(lpc, 6)}
            del llm_c
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            res["parity_half_vs_cold_error"] = f"{type(e).__name__}: {str(e)[:400]}"
    except Exception as e:
        res["resize_ok"] = False
        res["error_type"] = type(e).__name__
        res["error"] = str(e)[:800]
        res["traceback_tail"] = traceback.format_exc()[-1500:]
    return res


def run_tp2(case, cfg):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    import time
    import torch
    from vllm import LLM
    from vllm.config.compilation import CompilationConfig, CompilationMode

    res = {"case": case, "config": cfg}
    if torch.cuda.device_count() < 2:
        res["skipped"] = True
        return res
    kwargs = dict(
        model=cfg["model"],
        tensor_parallel_size=2,
        max_model_len=cfg["max_model_len"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        enable_prefix_caching=True,
        enforce_eager=False,
        dtype=cfg["dtype"],
        compilation_config=CompilationConfig(mode=CompilationMode.NONE),
        worker_extension_cls="e7_models.E7TPExt",
    )
    if cfg.get("moe_backend"):
        kwargs["moe_backend"] = cfg["moe_backend"]
    try:
        llm = LLM(**kwargs)
        init = llm.collective_rpc("get_kv_state")
        res["init_states"] = init
        if any(s["num_committed"] is None for s in init):
            res["resize_ok"] = False
            res["reason"] = "extensible_kv_cache disabled on one or more ranks"
            return res
        n_init = min(s["num_committed"] for s in init)
        n_half = max(64, n_init // 2)
        ref = run_prompts(llm, PROMPTS[:4], max_tokens=24)
        llm.reset_prefix_cache()
        ref2 = run_prompts(llm, PROMPTS[:4], max_tokens=24)
        mb, tpb, lpb = compare_outputs(ref, ref2)
        res["baseline_stock_vs_stock"] = {"exact": mb, "total": tpb, "max_lp_diff": round(lpb, 6)}
        s_ms, g_ms = [], []
        stable = True
        caps_ok = True
        for _ in range(3):
            llm.reset_prefix_cache()
            t0 = time.perf_counter()
            sr = llm.collective_rpc("resize_kv_only", args=(n_half,))
            s_ms.append((time.perf_counter() - t0) * 1000.0)
            stable &= all(s["base_ptr"] == i["base_ptr"] for i, s in zip(init, sr))
            caps_ok &= all(s["captures"] == i["captures"] for i, s in zip(init, sr))

            llm.reset_prefix_cache()
            t1 = time.perf_counter()
            gr = llm.collective_rpc("resize_kv_only", args=(n_init,))
            g_ms.append((time.perf_counter() - t1) * 1000.0)
            stable &= all(g["base_ptr"] == i["base_ptr"] for i, g in zip(init, gr))
            caps_ok &= all(g["captures"] == i["captures"] for i, g in zip(init, gr))

        llm.reset_prefix_cache()
        llm.collective_rpc("resize_kv_only", args=(n_half,))
        out_half = run_prompts(llm, PROMPTS[:4], max_tokens=24)
        llm.reset_prefix_cache()
        llm.collective_rpc("resize_kv_only", args=(n_init,))
        out_regrow = run_prompts(llm, PROMPTS[:4], max_tokens=24)
        mh, tp, lph = compare_outputs(ref, out_half)
        mr, _, lpr = compare_outputs(ref, out_regrow)
        res["resize_ok"] = True
        res["n_init"] = n_init
        res["n_half"] = n_half
        res["base_ptr_stable_all_ranks"] = stable
        res["captures_unchanged_all_ranks"] = caps_ok
        res["shrink_rpc_ms_median"] = round(statistics.median(s_ms), 2)
        res["grow_rpc_ms_median"] = round(statistics.median(g_ms), 2)
        res["parity_half_vs_stock"] = {"exact": mh, "total": tp, "max_lp_diff": round(lph, 6)}
        res["parity_regrow_vs_stock"] = {"exact": mr, "total": tp, "max_lp_diff": round(lpr, 6)}
    except Exception as e:
        res["resize_ok"] = False
        res["error_type"] = type(e).__name__
        res["error"] = str(e)[:800]
        res["traceback_tail"] = traceback.format_exc()[-1500:]
    return res


if __name__ == "__main__":
    case = sys.argv[1]
    cfg = CASES[case]
    res = run_tp2(case, cfg) if cfg["tp"] > 1 else run_tp1(case, cfg)
    save_json(f"e7_{case}.json", res)
