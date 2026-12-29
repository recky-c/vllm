import os
import subprocess
import sys
import traceback

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from common import QWEN3_4B, get_base_ptr, save_json


def run_case(explicit_extensible: bool):
    import torch
    from vllm import LLM
    from vllm.v1.worker.extensible_kv_cache import registers_kv_cache_memory

    out = {"source_note": "If NixlConnector fails to init without peer, finding 5 stays source-only."}
    try:
        kwargs = dict(
            model=QWEN3_4B,
            max_model_len=2048,
            gpu_memory_utilization=0.35,
            enable_prefix_caching=True,
            enforce_eager=False,
            dtype="bfloat16",
            kv_transfer_config={"kv_connector": "NixlConnector", "kv_role": "kv_both"},
        )
        if explicit_extensible:
            kwargs["enable_extensible_kv_cache"] = True
        llm = LLM(**kwargs)
        ec = llm.llm_engine.engine_core.engine_core
        r = ec.model_executor.driver_worker.worker.model_runner
        kv = r.extensible_kv_cache
        out["init_ok"] = True
        out["extensible_enabled"] = kv is not None
        out["registers_kv_cache_memory"] = registers_kv_cache_memory(r.vllm_config)
        if kv is not None:
            n_init = kv.num_committed_blocks
            n_half = max(64, n_init // 2)
            out["base_ptr_init"] = hex(get_base_ptr(kv))
            out["num_physical_chunks_init"] = kv.buffer.num_physical_chunks
            out["physical_bytes_init"] = kv.physical_bytes
            kv.commit(n_half, defragment=True, shrink=True)
            out["num_physical_chunks_after_shrink"] = kv.buffer.num_physical_chunks
            out["physical_bytes_after_shrink"] = kv.physical_bytes

            # Write canary into committed layer 0 block 1 view.
            layout = r.cache_config.get_resolved_kv_cache_layout()
            r.kv_cache_config.num_blocks = kv.num_committed_blocks
            views = kv.committed_views(r.kv_cache_config, layout, r.kernel_block_sizes)
            first_view = next(iter(views.values()))
            flat = first_view.view(torch.uint8).reshape(-1)
            canary_len = min(4096, flat.numel())
            canary_slice_start = min(flat.numel() - canary_len, max(0, canary_len))
            flat[canary_slice_start : canary_slice_start + canary_len].fill_(0x5A)
            torch.cuda.synchronize()
            before_sum = int(flat[canary_slice_start : canary_slice_start + canary_len].sum().item())

            kv.commit(n_init, defragment=True, shrink=False)
            torch.cuda.synchronize()
            after_sum = int(flat[canary_slice_start : canary_slice_start + canary_len].sum().item())
            out["canary_before_sum"] = before_sum
            out["canary_after_defrag_grow_sum"] = after_sum
            out["canary_survived"] = after_sum == before_sum and before_sum > 0
            out["canary_zeroed"] = after_sum == 0
            out["num_physical_chunks_after_grow"] = kv.buffer.num_physical_chunks
            out["physical_bytes_after_grow"] = kv.physical_bytes
            out["base_ptr_after_grow"] = hex(get_base_ptr(kv))

            # Control: non-defrag grow preserves committed data.
            kv.commit(n_half, defragment=False, shrink=True)
            flat[canary_slice_start : canary_slice_start + canary_len].fill_(0x3C)
            b2 = int(flat[canary_slice_start : canary_slice_start + canary_len].sum().item())
            kv.commit(n_init, defragment=False, shrink=False)
            a2 = int(flat[canary_slice_start : canary_slice_start + canary_len].sum().item())
            out["control_non_defrag_canary_survived"] = a2 == b2 and b2 > 0
    except Exception as e:
        out["init_ok"] = False
        out["error_type"] = type(e).__name__
        out["error"] = str(e)
        out["traceback_tail"] = traceback.format_exc()[-1500:]
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "default":
        save_json("e5_rdma_defrag.json", run_case(False))
    elif mode == "explicit":
        save_json("e5_rdma_defrag_explicit.json", run_case(True))
    else:
        for k in ("default", "explicit"):
            subprocess.run([sys.executable, __file__, k], check=False)
