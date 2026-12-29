import gc
import os
import time
import traceback

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from common import (
    PROMPTS,
    QWEN3_4B,
    compare_outputs,
    get_base_ptr,
    live_resize_kv_cache,
    rebuild_scheduler_kv_manager,
    run_prompts,
    save_json,
)


def switch_kv_cache_dtype_extensible(engine_core, target_dtype_str: str):
    import torch
    from vllm.config import get_layers_from_vllm_config, set_current_vllm_config
    from vllm.model_executor.layers.attention.attention import Attention, _init_kv_cache_quant
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
    from vllm.utils.extensible_tensor import granule_size
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import get_attn_backend
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, plan_kv_cache
    from vllm.v1.core.kv_cache_utils import (
        resolve_cache_hit_alignment_tokens,
        resolve_kv_cache_block_sizes,
    )
    from vllm.v1.kv_cache_interface import KVCacheViews
    from vllm.v1.worker.extensible_kv_cache import (
        KV_CACHE_NON_TORCH_RESERVE_BYTES,
        pad_kv_cache_segments,
        registers_kv_cache_memory,
    )
    from vllm.v1.worker.gpu.attn_utils import bind_kv_caches

    t0 = time.perf_counter()
    engine_core.reset_prefix_cache()
    vllm_config = engine_core.vllm_config
    worker = engine_core.model_executor.driver_worker.worker
    runner = worker.model_runner
    old_kv = runner.extensible_kv_cache
    attn_layers = get_layers_from_vllm_config(vllm_config, Attention)

    t_rel0 = time.perf_counter()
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
    t_rel_ms = (time.perf_counter() - t_rel0) * 1000.0

    # Keep ExtensibleKVCache enabled!
    vllm_config.cache_config.enable_extensible_kv_cache = True
    worker.cache_config.enable_extensible_kv_cache = True
    runner.cache_config.enable_extensible_kv_cache = True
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
        global_groups = get_global_kv_cache_groups(vllm_config, layer_configs)
        avail = [engine_core.available_gpu_memory_for_kv_cache]
        sched_kv_cfg, worker_cfgs = plan_kv_cache(vllm_config, layer_configs, avail, global_groups)
        block_size, hash_block_size = resolve_kv_cache_block_sizes(sched_kv_cfg, vllm_config)
        align = resolve_cache_hit_alignment_tokens(sched_kv_cfg, vllm_config, block_size, hash_block_size)
        for cfg in (*worker_cfgs, sched_kv_cfg):
            cfg.hash_block_size = hash_block_size
            cfg.cache_hit_alignment_tokens = align

        layout = runner.cache_config.get_resolved_kv_cache_layout()
        defrag = registers_kv_cache_memory(vllm_config)
        wcfg = pad_kv_cache_segments(
            worker_cfgs[0],
            layout,
            granule_size(runner.device.index),
            registers_memory=defrag,
        )
        worker._kv_cache_config = wcfg
        runner.initialize_kv_cache(wcfg, extensible=True)
        if wcfg.needs_kv_cache_zeroing and hasattr(runner, "_init_kv_zero_meta"):
            runner._init_kv_zero_meta()

        t_cap0 = time.perf_counter()
        if runner.cudagraph_manager is not None:
            runner.capture_model()
        t_cap_ms = (time.perf_counter() - t_cap0) * 1000.0

        # Commit final blocks on the fresh ExtensibleKVCache and rebind views.
        new_kv = runner.extensible_kv_cache
        assert new_kv is not None
        target_blocks = min(wcfg.num_blocks, new_kv.capacity_blocks)
        new_kv.commit(target_blocks, defragment=defrag, shrink=True)
        new_kv.warmup_committable_blocks = new_kv.num_committed_blocks
        runner.kv_cache_config.num_blocks = new_kv.num_committed_blocks

        old_views_obj = runner.kv_caches_by_layer
        old_memory = getattr(old_views_obj, "memory", None)
        old_kbs = getattr(old_views_obj, "kernel_block_sizes", tuple(runner.kernel_block_sizes))
        committed = new_kv.committed_views(runner.kv_cache_config, layout, runner.kernel_block_sizes)
        views = dict(old_views_obj)
        if committed is not None:
            attn_groups = [
                g
                for groups in runner.attn_groups + getattr(runner.speculator, "attn_groups", [])
                for g in groups
            ]
            fc = runner.compilation_config.static_forward_context
            host_layers = {
                ln
                for t in runner.kv_cache_config.kv_cache_tensors
                if t.host_resident
                for ln in t.layers
            }
            views = bind_kv_caches(
                views | committed,
                {k: v for k, v in fc.items() if k not in host_layers},
                runner.kv_cache_config,
                runner.vllm_config,
                attn_groups,
            )
            runner.kv_caches = [c for c in views.values() if c.device == runner.device]
        if old_memory is not None:
            runner.kv_caches_by_layer = KVCacheViews(views, new_kv.committed_memory(old_memory), old_kbs)
        else:
            runner.kv_caches_by_layer = views

        # Recompute torch allocator limit using measure_kv_cache_blocks formula.
        torch.cuda.empty_cache()
        free_mem, _ = torch.cuda.mem_get_info(runner.device)
        left_free = free_mem - KV_CACHE_NON_TORCH_RESERVE_BYTES
        torch_limit = torch.cuda.memory_reserved(runner.device) + max(left_free, 0)
        new_kv.set_torch_memory_limit(torch_limit)

    worker.cache_config.num_gpu_blocks = new_kv.num_committed_blocks
    vllm_config.cache_config.num_gpu_blocks = new_kv.num_committed_blocks
    rebuild_scheduler_kv_manager(engine_core, new_kv.num_committed_blocks, kv_cache_config=sched_kv_cfg)
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    bpb = sum(t.block_stride for t in wcfg.kv_cache_tensors if not t.host_resident)
    first_layer = next(iter(attn_layers.values()))
    return {
        "target_dtype": target_dtype_str,
        "extensible_enabled": runner.extensible_kv_cache is not None,
        "base_ptr": hex(get_base_ptr(new_kv)),
        "capacity_blocks": new_kv.capacity_blocks,
        "num_blocks": new_kv.num_committed_blocks,
        "bytes_per_block": bpb,
        "physical_bytes": new_kv.physical_bytes,
        "needs_kv_cache_zeroing": wcfg.needs_kv_cache_zeroing,
        "total_ms": round(total_ms, 2),
        "release_ms": round(t_rel_ms, 2),
        "capture_ms": round(t_cap_ms, 2),
        "layer0_dtype": first_layer.kv_cache_dtype,
        "layer0_has_query_quant": first_layer.query_quant is not None,
        "layer0_q_scale_device": str(first_layer._q_scale.device),
    }


def main():
    import torch
    from vllm import LLM
    from vllm.compilation.counter import compilation_counter
    from vllm.config.compilation import CompilationConfig, CompilationMode

    out = {}
    try:
        llm = LLM(
            model=QWEN3_4B,
            max_model_len=4096,
            gpu_memory_utilization=0.35,
            kv_cache_dtype="auto",
            enable_prefix_caching=True,
            enforce_eager=False,
            dtype="bfloat16",
            compilation_config=CompilationConfig(mode=CompilationMode.NONE),
        )
        ec = llm.llm_engine.engine_core.engine_core
        r = ec.model_executor.driver_worker.worker.model_runner
        kv0 = r.extensible_kv_cache
        assert kv0 is not None
        out["init"] = {
            "extensible_enabled": True,
            "base_ptr": hex(get_base_ptr(kv0)),
            "num_blocks": kv0.num_committed_blocks,
            "bytes_per_block": kv0.bytes_per_block,
        }
        bf16_ref = run_prompts(llm)

        # 1) First switch bf16 -> fp8 (keeps ExtensibleKVCache ON; may include FP8 JIT)
        sw_fp8_1 = switch_kv_cache_dtype_extensible(ec, "fp8")
        out["switch_fp8_1_cold_jit"] = sw_fp8_1
        out_fp8_1 = run_prompts(llm)

        # 2) Graph-free live resize IN fp8!
        kv_fp8 = r.extensible_kv_cache
        assert kv_fp8 is not None
        cap_fp8_before = compilation_counter.num_gpu_runner_capture_triggers
        bptr_fp8 = get_base_ptr(kv_fp8)
        n_fp8 = kv_fp8.num_committed_blocks
        n_fp8_half = max(64, n_fp8 // 2)
        rs_fp8 = live_resize_kv_cache(ec, n_fp8_half, update_torch_limit=True, update_warmup_cap=True)
        out_fp8_half = run_prompts(llm)
        rg_fp8 = live_resize_kv_cache(ec, n_fp8, update_torch_limit=True, update_warmup_cap=True)
        cap_fp8_after = compilation_counter.num_gpu_runner_capture_triggers
        out["resize_in_fp8"] = {
            "n_init": n_fp8,
            "n_half": n_fp8_half,
            "shrink_ms": round(rs_fp8["elapsed_ms"], 2),
            "grow_ms": round(rg_fp8["elapsed_ms"], 2),
            "base_ptr_stable": (get_base_ptr(kv_fp8) == bptr_fp8),
            "captures_before": cap_fp8_before,
            "captures_after": cap_fp8_after,
            "scheduler_blocks_after_grow": ec.scheduler.kv_cache_manager.block_pool.num_gpu_blocks,
        }

        # 3) Switch back fp8 -> bf16 + graph-free live resize IN bf16
        sw_bf16 = switch_kv_cache_dtype_extensible(ec, "auto")
        out["switch_back_bf16"] = sw_bf16
        out_bf16_rt = run_prompts(llm)
        kv_bf16 = r.extensible_kv_cache
        assert kv_bf16 is not None
        cap_b_before = compilation_counter.num_gpu_runner_capture_triggers
        bptr_b = get_base_ptr(kv_bf16)
        n_b = kv_bf16.num_committed_blocks
        n_b_half = max(64, n_b // 2)
        rs_b = live_resize_kv_cache(ec, n_b_half, update_torch_limit=True, update_warmup_cap=True)
        rg_b = live_resize_kv_cache(ec, n_b, update_torch_limit=True, update_warmup_cap=True)
        cap_b_after = compilation_counter.num_gpu_runner_capture_triggers
        out["resize_in_bf16"] = {
            "n_init": n_b,
            "n_half": n_b_half,
            "shrink_ms": round(rs_b["elapsed_ms"], 2),
            "grow_ms": round(rg_b["elapsed_ms"], 2),
            "base_ptr_stable": (get_base_ptr(kv_bf16) == bptr_b),
            "captures_before": cap_b_before,
            "captures_after": cap_b_after,
        }

        # 4) Second switch bf16 -> fp8 (warm, no JIT)
        sw_fp8_2 = switch_kv_cache_dtype_extensible(ec, "fp8")
        out["switch_fp8_2_warm"] = sw_fp8_2
        out_fp8_2 = run_prompts(llm)

        m_rt, tp, lp_rt = compare_outputs(bf16_ref, out_bf16_rt)
        out["parity_roundtrip_bf16_vs_stock"] = {"exact": m_rt, "total": tp, "max_lp_diff": round(lp_rt, 6)}

        del llm, ec, r, kv0, kv_fp8, kv_bf16
        gc.collect()
        torch.cuda.empty_cache()

        # 5) Independent cold fp8 launch for parity
        llm_cold = LLM(
            model=QWEN3_4B,
            max_model_len=4096,
            gpu_memory_utilization=0.35,
            kv_cache_dtype="fp8",
            enable_prefix_caching=True,
            enforce_eager=False,
            dtype="bfloat16",
            compilation_config=CompilationConfig(mode=CompilationMode.NONE),
        )
        fp8_cold = run_prompts(llm_cold)
        for label, cand in [
            ("parity_fp8_1_vs_cold", out_fp8_1),
            ("parity_fp8_half_vs_cold", out_fp8_half),
            ("parity_fp8_2_vs_cold", out_fp8_2),
        ]:
            m, t, lp = compare_outputs(fp8_cold, cand)
            out[label] = {"exact": m, "total": t, "max_lp_diff": round(lp, 6)}
        out["ok"] = True
    except Exception as e:
        out["ok"] = False
        out["error_type"] = type(e).__name__
        out["error"] = str(e)[:1000]
        out["traceback_tail"] = traceback.format_exc()[-2000:]
    save_json("e8_extensible_dtype.json", out)


if __name__ == "__main__":
    main()
