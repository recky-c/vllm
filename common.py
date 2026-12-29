import gc
import json
import os
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

PROMPTS = [
    "Explain virtual memory management in GPU drivers in two sentences.",
    "Write a concise Python function to compute Fibonacci numbers iteratively.",
    "What is the difference between prefill and decode in LLM inference?",
    "List three benefits of paged attention for serving large language models.",
    "Summarize how a binary search tree maintains sorted order.",
    "In distributed computing, what is two-phase commit used for?",
    "Translate 'The quick brown fox jumps over the lazy dog' to French.",
    "Give two reasons CUDA graph capture reduces CPU launch overhead.",
]

MODEL_ROOT = os.environ.get("MODEL_ROOT", "/models")
QWEN3_4B = f"{MODEL_ROOT}/Qwen3-4B"


def run_prompts(llm, prompts=PROMPTS, max_tokens=32):
    from vllm import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=5)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    results = []
    for o in outs:
        comp = o.outputs[0]
        lps = []
        for step_lp in comp.logprobs or []:
            if step_lp:
                lps.append(float(next(iter(step_lp.values())).logprob))
        results.append(
            {
                "token_ids": list(comp.token_ids),
                "text": comp.text,
                "top1_logprobs": lps,
            }
        )
    return results


def compare_outputs(ref, cand):
    exact = 0
    max_lp_diff = 0.0
    for r, c in zip(ref, cand):
        if r["token_ids"] == c["token_ids"]:
            exact += 1
        for a, b in zip(r["top1_logprobs"], c["top1_logprobs"]):
            d = abs(a - b)
            if d > max_lp_diff:
                max_lp_diff = d
    return exact, len(ref), max_lp_diff


def rebuild_scheduler_kv_manager(engine_core, new_blocks, kv_cache_config=None):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    sched = engine_core.scheduler
    old_mgr = sched.kv_cache_manager
    cfg = kv_cache_config if kv_cache_config is not None else old_mgr.kv_cache_config
    cfg.num_blocks = new_blocks
    sched.cache_config.num_gpu_blocks = new_blocks
    old_n = max(1, old_mgr.block_pool.num_gpu_blocks)
    watermark_ratio = old_mgr.watermark_blocks / old_n
    new_mgr = KVCacheManager(
        kv_cache_config=cfg,
        max_model_len=old_mgr.max_model_len,
        scheduler_block_size=sched.block_size,
        hash_block_size=(
            cfg.hash_block_size
            if (kv_cache_config is not None and getattr(cfg, "hash_block_size", None) is not None)
            else old_mgr.block_pool.hash_block_size
        ),
        max_in_flight_tokens=getattr(sched, "max_num_scheduled_tokens", None),
        enable_caching=old_mgr.enable_caching,
        num_hash_lookahead_tokens=old_mgr.block_pool.num_hash_lookahead_tokens,
        collect_stats=old_mgr.collect_stats,
        enable_kv_cache_events=old_mgr.enable_kv_cache_events,
        dcp_world_size=sched.dcp_world_size,
        metrics_collector=old_mgr.metrics_collector,
        watermark=watermark_ratio,
        enable_mamba_shared_prefix_checkpoint=old_mgr.mamba_shared_prefix_checkpoint,
    )
    sched.kv_cache_manager = new_mgr


def get_base_ptr(kv_cache):
    buf = kv_cache.buffer
    return getattr(buf, "base_ptr", None) or buf._buffer.base_ptr


def live_resize_kv_cache(engine_core, new_blocks, update_torch_limit=True, update_warmup_cap=False):
    import torch
    from vllm.v1.kv_cache_interface import KVCacheViews
    from vllm.v1.worker.extensible_kv_cache import registers_kv_cache_memory
    from vllm.v1.worker.gpu.attn_utils import bind_kv_caches

    t0 = time.perf_counter()
    engine_core.reset_prefix_cache()
    worker = engine_core.model_executor.driver_worker.worker
    runner = worker.model_runner
    kv_cache = runner.extensible_kv_cache
    assert kv_cache is not None

    old_blocks = kv_cache.num_committed_blocks
    old_phys = kv_cache.physical_bytes
    new_phys = kv_cache.physical_bytes_for(new_blocks)
    old_limit = kv_cache.torch_memory_limit
    defrag = registers_kv_cache_memory(runner.vllm_config)

    if new_blocks > old_blocks:
        torch.cuda.empty_cache()
        if update_torch_limit and old_limit is not None:
            kv_cache.set_torch_memory_limit(max(0, old_limit - (new_phys - old_phys)))
        kv_cache.commit(new_blocks, defragment=defrag, shrink=False)
    elif new_blocks < old_blocks:
        kv_cache.commit(new_blocks, defragment=defrag, shrink=True)
        if update_torch_limit and old_limit is not None:
            kv_cache.set_torch_memory_limit(old_limit + (old_phys - new_phys))

    if update_warmup_cap:
        kv_cache.warmup_committable_blocks = kv_cache.num_committed_blocks

    runner.kv_cache_config.num_blocks = kv_cache.num_committed_blocks
    layout = runner.cache_config.get_resolved_kv_cache_layout()
    old_views_obj = runner.kv_caches_by_layer
    old_memory = getattr(old_views_obj, "memory", None)
    old_kbs = getattr(old_views_obj, "kernel_block_sizes", tuple(runner.kernel_block_sizes))
    committed = kv_cache.committed_views(runner.kv_cache_config, layout, runner.kernel_block_sizes)
    views = dict(old_views_obj)
    if committed is not None:
        attn_groups = [
            group
            for groups in runner.attn_groups + getattr(runner.speculator, "attn_groups", [])
            for group in groups
        ]
        forward_context = runner.compilation_config.static_forward_context
        host_resident_layers = {
            layer_name
            for t in runner.kv_cache_config.kv_cache_tensors
            if t.host_resident
            for layer_name in t.layers
        }
        layers_to_rebind = {
            name: layer
            for name, layer in forward_context.items()
            if name not in host_resident_layers
        }
        views = bind_kv_caches(
            views | committed,
            layers_to_rebind,
            runner.kv_cache_config,
            runner.vllm_config,
            attn_groups,
        )
        runner.kv_caches = [
            cache for cache in views.values() if cache.device == runner.device
        ]
    if old_memory is not None:
        memory = kv_cache.committed_memory(old_memory)
        runner.kv_caches_by_layer = KVCacheViews(views, memory, old_kbs)
    else:
        runner.kv_caches_by_layer = views

    worker.cache_config.num_gpu_blocks = kv_cache.num_committed_blocks
    rebuild_scheduler_kv_manager(engine_core, kv_cache.num_committed_blocks)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "old_blocks": old_blocks,
        "new_blocks": kv_cache.num_committed_blocks,
        "old_phys": old_phys,
        "new_phys": kv_cache.physical_bytes,
        "old_limit": old_limit,
        "new_limit": kv_cache.torch_memory_limit,
        "elapsed_ms": elapsed_ms,
    }


def save_json(name, obj):
    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    print(f"SAVED {path}")
    print(json.dumps(obj, indent=2))
