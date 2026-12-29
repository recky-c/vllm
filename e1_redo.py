import gc
import json
import os
import statistics
import subprocess
import sys
import time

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


def e1_part1_tp1():
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    import vllm
    from vllm import LLM
    from vllm.compilation.counter import compilation_counter

    print("=== [E1-N1 Part 1] TP=1 ExtensibleKVCache Live Resize (ac1fe14) ===")
    llm = LLM(
        model=QWEN3_4B,
        max_model_len=4096,
        gpu_memory_utilization=0.45,
        enable_prefix_caching=True,
        enforce_eager=False,
        dtype="bfloat16",
    )
    ec = llm.llm_engine.engine_core.engine_core
    kv = ec.model_executor.driver_worker.worker.model_runner.extensible_kv_cache
    assert kv is not None

    captures_before = compilation_counter.num_gpu_runner_capture_triggers
    base_ptr_init = get_base_ptr(kv)
    n_init = kv.num_committed_blocks
    phys_init = kv.physical_bytes
    n_half = max(64, n_init // 2)
    stock_ref = run_prompts(llm)

    shrink_ms, grow_ms, mem_s, mem_g = [], [], [], []
    base_ptr_stable = True
    for _ in range(5):
        torch.cuda.empty_cache()
        f0 = torch.cuda.mem_get_info()[0]
        rs = live_resize_kv_cache(ec, n_half, update_torch_limit=True, update_warmup_cap=True)
        f1 = torch.cuda.mem_get_info()[0]
        shrink_ms.append(rs["elapsed_ms"])
        mem_s.append(f1 - f0)
        base_ptr_stable &= (get_base_ptr(kv) == base_ptr_init)

        torch.cuda.empty_cache()
        f2 = torch.cuda.mem_get_info()[0]
        rg = live_resize_kv_cache(ec, n_init, update_torch_limit=True, update_warmup_cap=True)
        f3 = torch.cuda.mem_get_info()[0]
        grow_ms.append(rg["elapsed_ms"])
        mem_g.append(f3 - f2)
        base_ptr_stable &= (get_base_ptr(kv) == base_ptr_init)

    rs_last = live_resize_kv_cache(ec, n_half, update_torch_limit=True, update_warmup_cap=True)
    out_half = run_prompts(llm)
    live_resize_kv_cache(ec, n_init, update_torch_limit=True, update_warmup_cap=True)
    out_regrow = run_prompts(llm)
    captures_after = compilation_counter.num_gpu_runner_capture_triggers
    m_rg, total_p, lp_rg = compare_outputs(stock_ref, out_regrow)
    phys_half = rs_last["new_phys"]
    del llm, ec, kv
    gc.collect()
    torch.cuda.empty_cache()

    llm_cold = LLM(
        model=QWEN3_4B,
        max_model_len=4096,
        gpu_memory_utilization=0.45,
        num_gpu_blocks_override=n_half,
        enable_prefix_caching=True,
        enforce_eager=False,
        dtype="bfloat16",
    )
    cold_half = run_prompts(llm_cold)
    m_ch, _, lp_ch = compare_outputs(cold_half, out_half)
    del llm_cold
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "vllm_version": vllm.__version__,
        "base_ptr_hex": hex(base_ptr_init),
        "base_ptr_stable": base_ptr_stable,
        "n_init": n_init,
        "n_half": n_half,
        "phys_delta_expected_bytes": phys_init - phys_half,
        "mem_delta_shrink_median_bytes": int(statistics.median(mem_s)),
        "mem_delta_grow_median_bytes": int(statistics.median(mem_g)),
        "shrink_ms_all": [round(x, 2) for x in shrink_ms],
        "shrink_ms_median": round(statistics.median(shrink_ms), 2),
        "grow_ms_all": [round(x, 2) for x in grow_ms],
        "grow_ms_median": round(statistics.median(grow_ms), 2),
        "captures_before": captures_before,
        "captures_after": captures_after,
        "parity_half_vs_cold": {"exact": m_ch, "total": total_p, "max_lp_diff": round(lp_ch, 6)},
        "parity_regrow_vs_stock": {"exact": m_rg, "total": total_p, "max_lp_diff": round(lp_rg, 6)},
    }


class E1TPWorkerExt:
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
        }

    def resize_kv_only(self, new_blocks: int):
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


def e1_part2_tp2():
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    import torch
    from vllm import LLM

    if torch.cuda.device_count() < 2:
        return {"skipped": True}
    print("=== [E1-N1 Part 2] TP=2 Lockstep Live Resize ===")
    llm = LLM(
        model=QWEN3_4B,
        tensor_parallel_size=2,
        max_model_len=4096,
        gpu_memory_utilization=0.35,
        enable_prefix_caching=True,
        enforce_eager=False,
        dtype="bfloat16",
        worker_extension_cls="e1_redo.E1TPWorkerExt",
    )
    init_states = llm.collective_rpc("get_kv_state")
    n_init = min(s["num_committed"] for s in init_states)
    n_half = max(64, n_init // 2)
    ref = run_prompts(llm)
    llm.reset_prefix_cache()
    t0 = time.perf_counter()
    s_res = llm.collective_rpc("resize_kv_only", args=(n_half,))
    s_ms = (time.perf_counter() - t0) * 1000.0
    out_half = run_prompts(llm)
    llm.reset_prefix_cache()
    t1 = time.perf_counter()
    g_res = llm.collective_rpc("resize_kv_only", args=(n_init,))
    g_ms = (time.perf_counter() - t1) * 1000.0
    out_regrow = run_prompts(llm)
    m_h, tp, lp_h = compare_outputs(ref, out_half)
    m_g, _, lp_g = compare_outputs(ref, out_regrow)
    return {
        "init_states": init_states,
        "shrink_res": s_res,
        "shrink_rpc_ms": round(s_ms, 2),
        "grow_res": g_res,
        "grow_rpc_ms": round(g_ms, 2),
        "base_ptr_stable_all_ranks": all(
            s["base_ptr"] == i["base_ptr"] and g["base_ptr"] == i["base_ptr"]
            for i, s, g in zip(init_states, s_res, g_res)
        ),
        "captures_unchanged_all_ranks": all(
            s["captures"] == i["captures"] and g["captures"] == i["captures"]
            for i, s, g in zip(init_states, s_res, g_res)
        ),
        "parity_half_vs_stock": {"exact": m_h, "total": tp, "max_lp_diff": round(lp_h, 6)},
        "parity_regrow_vs_stock": {"exact": m_g, "total": tp, "max_lp_diff": round(lp_g, 6)},
    }


def e1_part3_inflight():
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from vllm.compilation.counter import compilation_counter

    print("=== [E1-N2] In-Flight Shrink via pause_scheduler(mode='keep', clear_cache=True) ===")
    prompts_16 = [
        f"Topic {i}: Write a detailed technical explanation of distributed systems concept number {i}, focusing on consistency, latency, and fault tolerance."
        for i in range(16)
    ]
    llm = LLM(
        model=QWEN3_4B,
        max_model_len=2048,
        max_num_seqs=32,
        gpu_memory_utilization=0.40,
        enable_prefix_caching=True,
        enforce_eager=False,
        dtype="bfloat16",
    )
    engine = llm.llm_engine
    ec = engine.engine_core.engine_core
    sched = ec.scheduler
    kv = ec.model_executor.driver_worker.worker.model_runner.extensible_kv_cache
    n_init = kv.num_committed_blocks
    n_new = max(128, n_init // 3)
    captures_before = compilation_counter.num_gpu_runner_capture_triggers

    sp = SamplingParams(temperature=0.0, max_tokens=96, ignore_eos=True)
    for i, p in enumerate(prompts_16):
        engine.add_request(f"req-{i}", p, sp)
    for _ in range(20):
        engine.step()

    running_before = len(sched.running)
    assert running_before == 16, f"Expected 16 running, got {running_before}"

    t_reconf = time.perf_counter()
    # Use the existing keep+clear pause contract (preempts via reset_prefix_cache).
    ec.pause_scheduler(mode="keep", clear_cache=True)
    running_after_pause = len(sched.running)
    waiting_after_pause = len(sched.waiting)
    preempted_via_pause = sum(1 for r in sched.requests.values() if r.num_preemptions > 0)

    resize_info = live_resize_kv_cache(ec, n_new, update_torch_limit=True, update_warmup_cap=True)
    # Match #55018: only admission limit (max_num_active_reqs) is updated.
    sched.max_num_active_reqs = 6
    ec.resume_scheduler()
    reconf_ms = (time.perf_counter() - t_reconf) * 1000.0

    completed = {}
    max_running_after = 0
    steps_after = 0
    while engine.has_unfinished_requests():
        step_outs = engine.step()
        steps_after += 1
        max_running_after = max(max_running_after, len(sched.running))
        for ro in step_outs:
            if ro.finished:
                completed[ro.request_id] = list(ro.outputs[0].token_ids)

    captures_after = compilation_counter.num_gpu_runner_capture_triggers
    return {
        "n_init_blocks": n_init,
        "n_new_blocks": resize_info["new_blocks"],
        "shrink_pct": round(100.0 * (1.0 - resize_info["new_blocks"] / n_init), 1),
        "running_before_pause": running_before,
        "running_after_keep_clear_pause": running_after_pause,
        "waiting_after_keep_clear_pause": waiting_after_pause,
        "preempted_via_pause_contract": preempted_via_pause,
        "reconf_total_ms": round(reconf_ms, 2),
        "resize_only_ms": round(resize_info["elapsed_ms"], 2),
        "completed_requests": len(completed),
        "failed_requests": 16 - len(completed),
        "max_running_after_cap_6": max_running_after,
        "steps_to_drain": steps_after,
        "captures_before": captures_before,
        "captures_after": captures_after,
    }


def switch_kv_cache_dtype(engine_core, target_dtype_str: str, move_scales_to_device: bool = True):
    import torch
    from vllm.config import get_layers_from_vllm_config, set_current_vllm_config
    from vllm.model_executor.layers.attention.attention import Attention, _init_kv_cache_quant
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
    from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import get_attn_backend
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, plan_kv_cache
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

    t_rel0 = time.perf_counter()
    if runner.cudagraph_manager is not None:
        runner.cudagraph_manager.release_graphs()
    for layer in attn_layers.values():
        layer.kv_cache = torch.tensor([])
    runner.kv_caches = []
    runner.kv_caches_by_layer = {}
    if old_kv is not None:
        old_kv.free()
        runner.extensible_kv_cache = None
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    t_rel_ms = (time.perf_counter() - t_rel0) * 1000.0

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
                qq = QuantFP8(
                    static=True,
                    group_shape=GroupShape(-1, bs) if is_per_head else GroupShape.PER_TENSOR,
                )
                layer.query_quant = qq.to(runner.device) if move_scales_to_device else qq
            if move_scales_to_device:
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

        wcfg = worker_cfgs[0]
        runner.initialize_kv_cache(wcfg, extensible=False)
        t_cap0 = time.perf_counter()
        if runner.cudagraph_manager is not None:
            runner.capture_model()
        t_cap_ms = (time.perf_counter() - t_cap0) * 1000.0
    worker.cache_config.num_gpu_blocks = wcfg.num_blocks
    vllm_config.cache_config.num_gpu_blocks = wcfg.num_blocks
    rebuild_scheduler_kv_manager(engine_core, wcfg.num_blocks, kv_cache_config=sched_kv_cfg)
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    bpb = sum(t.block_stride for t in wcfg.kv_cache_tensors if not t.host_resident)
    first_layer = next(iter(attn_layers.values()))
    return {
        "target_dtype": target_dtype_str,
        "num_blocks": wcfg.num_blocks,
        "bytes_per_block": bpb,
        "total_ms": round(total_ms, 2),
        "release_ms": round(t_rel_ms, 2),
        "capture_ms": round(t_cap_ms, 2),
        "layer0_dtype": first_layer.kv_cache_dtype,
        "layer0_has_query_quant": first_layer.query_quant is not None,
        "layer0_q_scale_device": str(first_layer._q_scale.device),
    }


def e1_part4_dtype():
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from vllm import LLM
    from vllm.config.compilation import CompilationConfig, CompilationMode

    print("=== [E1-N3 Part 1] Live bf16 <-> fp8 Rebuild (CompilationMode.NONE) ===")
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
    bf16_bpb = sum(t.block_stride for t in r.kv_cache_config.kv_cache_tensors if not t.host_resident)
    bf16_init = r.kv_cache_config.num_blocks
    bf16_ref = run_prompts(llm)

    sw_fp8 = switch_kv_cache_dtype(ec, "fp8")
    out_fp8_live = run_prompts(llm)
    sw_bf16 = switch_kv_cache_dtype(ec, "auto")
    out_bf16_rt = run_prompts(llm)
    m_rt, total_p, lp_rt = compare_outputs(bf16_ref, out_bf16_rt)
    del llm, ec, r
    gc.collect()
    torch.cuda.empty_cache()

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
    m_fp8, _, lp_fp8 = compare_outputs(fp8_cold, out_fp8_live)
    del llm_cold
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "bf16_init_blocks": bf16_init,
        "bf16_bytes_per_block": bf16_bpb,
        "switch_to_fp8": sw_fp8,
        "switch_back_to_bf16": sw_bf16,
        "density_ratio_fp8_vs_bf16": round(sw_fp8["num_blocks"] / max(1, sw_bf16["num_blocks"]), 3),
        "bytes_per_block_ratio": round(bf16_bpb / max(1, sw_fp8["bytes_per_block"]), 3),
        "parity_live_fp8_vs_cold_fp8": {"exact": m_fp8, "total": total_p, "max_lp_diff": round(lp_fp8, 6)},
        "parity_roundtrip_bf16_vs_stock": {"exact": m_rt, "total": total_p, "max_lp_diff": round(lp_rt, 6)},
    }


def e1_part5_compile_spy():
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import torch
    from vllm import LLM
    from vllm.config import get_layers_from_vllm_config
    from vllm.model_executor.layers.attention.attention import Attention

    print("=== [E1-N3 Part 2] VLLM_COMPILE query_quant spy ===")
    llm = LLM(
        model=QWEN3_4B,
        max_model_len=2048,
        gpu_memory_utilization=0.35,
        kv_cache_dtype="auto",
        enforce_eager=False,
        dtype="bfloat16",
    )
    ec = llm.llm_engine.engine_core.engine_core
    attn_layers = get_layers_from_vllm_config(ec.vllm_config, Attention)
    layer0_name, layer0 = next(iter(attn_layers.items()))
    _ = run_prompts(llm, PROMPTS[:2], max_tokens=8)
    orig_qq = layer0.query_quant

    class SpyQueryQuant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.call_count = 0

        def forward(self, x, scale=None):
            self.call_count += 1
            return x, scale

    spy = SpyQueryQuant()
    layer0.query_quant = spy
    layer0.kv_cache_dtype = "fp8"
    _ = run_prompts(llm, PROMPTS[:2], max_tokens=8)
    compiled_calls = spy.call_count
    dummy_q = torch.zeros((4, layer0.num_heads * layer0.head_size), dtype=torch.bfloat16, device="cuda")
    layer0.query_quant(dummy_q, None)
    direct_calls = spy.call_count - compiled_calls
    layer0.query_quant = orig_qq
    return {
        "layer0_name": layer0_name,
        "compilation_mode": str(ec.vllm_config.compilation_config.mode),
        "orig_query_quant_was_none": orig_qq is None,
        "spy_calls_during_compiled_inference": compiled_calls,
        "spy_calls_on_direct_call": direct_calls,
        "trap_confirmed": orig_qq is None and compiled_calls == 0 and direct_calls == 1,
    }


if __name__ == "__main__":
    # Note: p2 (TP=2 without scheduler rebuild) and p4 (non-extensible dtype switch)
    # are superseded by e9_tp2_fixed.py and e8_extensible_dtype.py respectively;
    # E1TPWorkerExt and switch_kv_cache_dtype remain importable for e9 and e4.
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {
        "p1": e1_part1_tp1,
        "p3": e1_part3_inflight,
        "p5": e1_part5_compile_spy,
    }
    if mode in fns:
        save_json(f"e1_{mode}.json", fns[mode]())
    else:
        for k in ("p1", "p3", "p5"):
            subprocess.run([sys.executable, __file__, k], check=False)
