import gc
import os
import statistics
import sys
import time
import traceback

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from common import (
    MODEL_ROOT,
    PROMPTS,
    compare_outputs,
    get_base_ptr,
    live_resize_kv_cache,
    rebuild_scheduler_kv_manager,
    run_prompts,
    save_json,
)

CASES = {
    "eagle3": {
        "model": f"{MODEL_ROOT}/Qwen3-4B",
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.45,
        "dtype": "bfloat16",
        "speculative_config": {
            "method": "eagle3",
            "model": f"{MODEL_ROOT}/Qwen3-4B_eagle3",
            "num_speculative_tokens": 3,
        },
        "cold_half_parity": False,
    },
    "mamba": {
        "model": f"{MODEL_ROOT}/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
        "max_model_len": 2048,
        "gpu_memory_utilization": 0.70,
        "trust_remote_code": True,
        "dtype": "auto",
        "cold_half_parity": True,
    },
}


def switch_fp8_with_zeroer_and_mamba(engine_core, target_dtype_str="fp8"):
    import torch
    from vllm.config import get_layers_from_vllm_config, set_current_vllm_config
    from vllm.model_executor.layers.attention.attention import Attention, _init_kv_cache_quant
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import get_attn_backend
    from vllm.v1.core.kv_cache_planning import (
        get_global_kv_cache_groups,
        plan_kv_cache,
        resolve_mamba_block_size,
    )
    from vllm.v1.core.kv_cache_utils import (
        resolve_cache_hit_alignment_tokens,
        resolve_kv_cache_block_sizes,
    )

    t0 = time.perf_counter()
    engine_core.reset_prefix_cache()
    vllm_config = engine_core.vllm_config
    worker = engine_core.model_executor.driver_worker.worker
    runner = worker.model_runner
    old_kv = runner.extensible_kv_cache
    attn_layers = get_layers_from_vllm_config(vllm_config, Attention)
    draft_names = set(getattr(runner.speculator, "draft_attn_layer_names", set()) or set())

    info = {
        "block_size_before": vllm_config.cache_config.block_size,
        "mamba_block_size_before": vllm_config.cache_config.mamba_block_size,
        "group_block_sizes_before": [g.block_size for g in runner.kv_cache_config.kv_cache_groups],
        "num_attention_layers": len(attn_layers),
        "draft_attn_layer_names_count": len(draft_names),
        "draft_layers_in_attn_map": sorted(draft_names & set(attn_layers.keys())),
        "extensible_used": False,
    }

    if runner.cudagraph_manager is not None:
        runner.cudagraph_manager.release_graphs()
    for layer in attn_layers.values():
        layer.kv_cache = torch.tensor([])
    runner.kv_caches = []
    if hasattr(runner.kv_caches_by_layer, "clear"):
        runner.kv_caches_by_layer.clear()
    runner.kv_caches_by_layer = {}
    if old_kv is not None:
        old_kv.free()
        runner.extensible_kv_cache = None
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    vllm_config.cache_config.enable_extensible_kv_cache = False
    worker.cache_config.enable_extensible_kv_cache = False
    runner.cache_config.enable_extensible_kv_cache = False
    vllm_config.cache_config.cache_dtype = target_dtype_str
    worker.cache_config.cache_dtype = target_dtype_str
    runner.cache_config.cache_dtype = target_dtype_str
    runner.kv_cache_dtype = (
        runner.dtype if target_dtype_str == "auto" else STR_DTYPE_TO_TORCH_DTYPE[target_dtype_str]
    )

    with set_current_vllm_config(vllm_config):
        for prefix, layer in attn_layers.items():
            layer.kv_cache_dtype = target_dtype_str
            layer.kv_cache_torch_dtype = (
                layer.act_dtype if target_dtype_str == "auto" else STR_DTYPE_TO_TORCH_DTYPE[target_dtype_str]
            )
            layer.attn_backend = get_attn_backend(
                layer.head_size,
                layer.act_dtype,
                target_dtype_str,
                use_mla=False,
                has_sink=layer.has_sink,
                attn_type=layer.attn_type,
                has_sliding_window=layer.sliding_window is not None,
            )
            impl_cls = layer.attn_backend.get_impl_cls()
            layer.impl = impl_cls(
                layer.num_heads,
                layer.head_size,
                layer.impl.scale if hasattr(layer.impl, "scale") else 1.0 / (layer.head_size ** 0.5),
                layer.num_kv_heads,
                getattr(layer.impl, "alibi_slopes", None),
                layer.sliding_window,
                target_dtype_str,
                getattr(layer.impl, "logits_soft_cap", None),
                layer.attn_type,
                layer.kv_sharing_target_layer_name,
            )
            layer.backend = AttentionBackendEnum[layer.attn_backend.get_name()]
            if layer.quant_config is None:
                _init_kv_cache_quant(layer, layer.quant_config, prefix)
            layer.query_quant = None
            if (
                layer.impl.supports_quant_query_input
                and (target_dtype_str.startswith("fp8") or target_dtype_str.startswith("nvfp4"))
                and not target_dtype_str.endswith("per_token_head")
            ):
                is_per_head = hasattr(layer, "q_scale") and layer.q_scale.numel() == layer.num_kv_heads
                bs = layer.head_size * layer.num_heads // layer.num_kv_heads
                layer.query_quant = QuantFP8(
                    static=True,
                    group_shape=GroupShape(-1, bs) if is_per_head else GroupShape.PER_TENSOR,
                ).to(runner.device)
            layer.to(runner.device)
            layer.process_weights_after_loading()

        layer_configs = [runner.get_kv_cache_layer_configs()]
        mamba_bs = resolve_mamba_block_size(vllm_config, layer_configs)
        if mamba_bs is not None and mamba_bs != vllm_config.cache_config.mamba_block_size:
            vllm_config.cache_config.mamba_block_size = mamba_bs
            engine_core.model_executor.set_mamba_block_size(mamba_bs)
            layer_configs = [runner.get_kv_cache_layer_configs()]

        global_groups = get_global_kv_cache_groups(vllm_config, layer_configs)
        avail = [engine_core.available_gpu_memory_for_kv_cache]
        sched_kv_cfg, worker_cfgs = plan_kv_cache(vllm_config, layer_configs, avail, global_groups)
        if sched_kv_cfg.kv_cache_groups:
            participating = [g.block_size for g in sched_kv_cfg.kv_cache_groups if g.prefix_cacheable]
            vllm_config.cache_config.block_size = min(
                participating if participating else [g.block_size for g in sched_kv_cfg.kv_cache_groups]
            )
        block_size, hash_block_size = resolve_kv_cache_block_sizes(sched_kv_cfg, vllm_config)
        align = resolve_cache_hit_alignment_tokens(sched_kv_cfg, vllm_config, block_size, hash_block_size)
        for cfg in (*worker_cfgs, sched_kv_cfg):
            cfg.hash_block_size = hash_block_size
            cfg.cache_hit_alignment_tokens = align

        wcfg = worker_cfgs[0]
        runner.initialize_kv_cache(wcfg, extensible=False)
        if wcfg.needs_kv_cache_zeroing and hasattr(runner, "_init_kv_zero_meta"):
            runner._init_kv_zero_meta()
        if runner.cudagraph_manager is not None:
            runner.capture_model()

    worker.cache_config.num_gpu_blocks = wcfg.num_blocks
    vllm_config.cache_config.num_gpu_blocks = wcfg.num_blocks
    rebuild_scheduler_kv_manager(engine_core, wcfg.num_blocks, kv_cache_config=sched_kv_cfg)
    torch.cuda.synchronize()
    info.update({
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "num_blocks_after": wcfg.num_blocks,
        "bytes_per_block_after": sum(t.block_stride for t in wcfg.kv_cache_tensors if not t.host_resident),
        "block_size_after": vllm_config.cache_config.block_size,
        "mamba_block_size_after": vllm_config.cache_config.mamba_block_size,
        "group_block_sizes_after": [g.block_size for g in wcfg.kv_cache_groups],
        "needs_kv_cache_zeroing": wcfg.needs_kv_cache_zeroing,
        "kv_block_zeroer_built": runner.kv_block_zeroer is not None,
    })
    return info


def main():
    import torch
    from vllm import LLM
    from vllm.compilation.counter import compilation_counter
    from vllm.config.compilation import CompilationConfig, CompilationMode

    case = sys.argv[1]
    cfg = CASES[case]
    out = {"case": case, "config": cfg}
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

    ps = PROMPTS[:4]
    mt = 24
    try:
        llm = LLM(**kwargs)
        ec = llm.llm_engine.engine_core.engine_core
        r = ec.model_executor.driver_worker.worker.model_runner
        kv = r.extensible_kv_cache
        assert kv is not None
        n_init = kv.num_committed_blocks
        n_half = max(64, n_init // 2)
        bptr0 = get_base_ptr(kv)
        cap0 = compilation_counter.num_gpu_runner_capture_triggers
        out["n_init"] = n_init
        out["n_half"] = n_half
        out["group_block_sizes_init"] = [g.block_size for g in r.kv_cache_config.kv_cache_groups]
        out["needs_zeroing_init"] = r.kv_cache_config.needs_kv_cache_zeroing
        out["kv_block_zeroer_init"] = r.kv_block_zeroer is not None

        ref1 = run_prompts(llm, ps, max_tokens=mt)
        ec.reset_prefix_cache()
        ref2 = run_prompts(llm, ps, max_tokens=mt)
        mb, tp, lpb = compare_outputs(ref1, ref2)
        out["baseline_stock_vs_stock"] = {"exact": mb, "total": tp, "max_lp_diff": round(lpb, 6)}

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
        out_half = run_prompts(llm, ps, max_tokens=mt)
        live_resize_kv_cache(ec, n_init, update_torch_limit=True, update_warmup_cap=True)
        out_regrow = run_prompts(llm, ps, max_tokens=mt)
        cap1 = compilation_counter.num_gpu_runner_capture_triggers

        out["resize"] = {
            "base_ptr_stable": stable,
            "captures_before": cap0,
            "captures_after": cap1,
            "shrink_ms_median": round(statistics.median(s_ms), 2),
            "grow_ms_median": round(statistics.median(g_ms), 2),
        }
        for label, a, b in [
            ("half_vs_ref1", ref1, out_half),
            ("half_vs_ref2", ref2, out_half),
            ("regrow_vs_ref1", ref1, out_regrow),
            ("regrow_vs_ref2", ref2, out_regrow),
        ]:
            m, t, lp = compare_outputs(a, b)
            out[label] = {"exact": m, "total": t, "max_lp_diff": round(lp, 6)}

        # Live fp8 switch (explicitly non-extensible here; extensible tested in E8)
        sw = switch_fp8_with_zeroer_and_mamba(ec, "fp8")
        out_fp8_live = run_prompts(llm, ps, max_tokens=mt)
        sw["sample_outputs"] = [o["text"][:80] for o in out_fp8_live[:2]]
        out["dtype_switch_fp8"] = sw

        del llm, ec, r, kv
        gc.collect()
        torch.cuda.empty_cache()

        if cfg["cold_half_parity"]:
            ckw = dict(kwargs)
            ckw["num_gpu_blocks_override"] = n_half
            llm_ch = LLM(**ckw)
            cold_half = run_prompts(llm_ch, ps, max_tokens=mt)
            mc, tc, lpc = compare_outputs(cold_half, out_half)
            out["parity_half_vs_cold"] = {"exact": mc, "total": tc, "max_lp_diff": round(lpc, 6)}
            del llm_ch
            gc.collect()
            torch.cuda.empty_cache()

        # Independent cold fp8 launch parity
        fkw = dict(kwargs)
        fkw["kv_cache_dtype"] = "fp8"
        llm_cf = LLM(**fkw)
        ec_cf = llm_cf.llm_engine.engine_core.engine_core
        r_cf = ec_cf.model_executor.driver_worker.worker.model_runner
        out["cold_fp8_config"] = {
            "group_block_sizes": [g.block_size for g in r_cf.kv_cache_config.kv_cache_groups],
            "needs_kv_cache_zeroing": r_cf.kv_cache_config.needs_kv_cache_zeroing,
            "num_blocks": r_cf.kv_cache_config.num_blocks,
            "bytes_per_block": sum(t.block_stride for t in r_cf.kv_cache_config.kv_cache_tensors if not t.host_resident),
        }
        cf1 = run_prompts(llm_cf, ps, max_tokens=mt)
        ec_cf.reset_prefix_cache()
        cf2 = run_prompts(llm_cf, ps, max_tokens=mt)
        for label, a, b in [
            ("cold_fp8_stock_vs_stock", cf1, cf2),
            ("live_fp8_vs_cold_fp8_1", cf1, out_fp8_live),
            ("live_fp8_vs_cold_fp8_2", cf2, out_fp8_live),
        ]:
            m, t, lp = compare_outputs(a, b)
            out[label] = {"exact": m, "total": t, "max_lp_diff": round(lp, 6)}
        out["cold_fp8_sample_outputs"] = [o["text"][:80] for o in cf1[:2]]
        out["ok"] = True
    except Exception as e:
        out["ok"] = False
        out["error_type"] = type(e).__name__
        out["error"] = str(e)[:1000]
        out["traceback_tail"] = traceback.format_exc()[-2000:]
    save_json(f"e10_{case}.json", out)


if __name__ == "__main__":
    main()
