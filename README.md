# `vllm#73184` Phase 3 (L4) PoC Scripts & Raw Results

> **Disclaimer:** These scripts are **PoC-only** and directly poke vLLM engine internals (worker KV managers, attention layers, scale buffers, scheduler `KVCacheManager`, `warmup_committable_blocks`). They are **not intended for merge** and exist only as a reproducible reference for the findings posted on `vllm-project/vllm#73184`. Actual PRs will be written against the agreed upstream design.

## Environment

- **Hardware:** 2× NVIDIA H20 (95.08 GiB/GPU)
- **vLLM commit:** `ac1fe1498142dc2fd0e268b4fc8687f24f314414` (`0.36.0rc1.dev689+gac1fe1498`)
- **Stack:** `torch 2.14.0+cu130`, `CUDA 13.0`
- **MoE backend:** `--moe-backend triton` (used on all MoE / hybrid runs)
- **Model directory:** Controlled via `MODEL_ROOT` (default `/models`).

## Expected Model Directories (under `$MODEL_ROOT`)

| Local directory | Hugging Face model |
|---|---|
| `Qwen3-4B` | `Qwen/Qwen3-4B` |
| `Qwen3-4B_eagle3` | `Qwen/Qwen3-4B` EAGLE3 draft checkpoint (e.g. `AngelSlim/Qwen3-4B_eagle3`) |
| `DeepSeek-V2-Lite-Chat` | `deepseek-ai/DeepSeek-V2-Lite-Chat` |
| `Qwen3-30B-A3B` | `Qwen/Qwen3-30B-A3B` |
| `Qwen3.5-35B-A3B` | `Qwen/Qwen3.5-35B-A3B` |
| `NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` |

## Running

```bash
export MODEL_ROOT=/path/to/models

# Core resize, in-flight shrink, and VLLM_COMPILE query_quant check
./run.sh e1_redo.py p1
./run.sh e1_redo.py p3
./run.sh e1_redo.py p5

# TP=2 lockstep resize with scheduler rebuild
./run.sh e9_tp2_fixed.py qwen3_4b_tp2
./run.sh e9_tp2_fixed.py moe_tp2
./run.sh e9_tp2_fixed.py gdn_tp2

# Extensible bf16 <-> fp8 switch + post-switch graph-free resize
./run.sh e8_extensible_dtype.py

# Additional model families
./run.sh e7_models.py mla
./run.sh e10_hybrid_eagle_parity.py eagle3
./run.sh e10_hybrid_eagle_parity.py mamba

# Design-gap reproductions (Gaps 1, 3, 4, 5, 6)
./run.sh e3_dp_driver.py
./run.sh e2_regrow.py
./run.sh e4_scales.py
./run.sh e5_rdma_defrag.py
./run.sh e6_capacity.py
```

`run.sh` sets `PYTHONPATH` to this directory, defaults `MODEL_ROOT=/models`, sets `FLASHINFER_DISABLE_VERSION_CHECK=1`, and writes outputs into `results/`.

## Experiment → Claim → Result JSON

| Command | Claim / Finding | Result JSON (`results/`) |
|---|---|---|
| `e1_redo.py p1` / `p3` / `p5` | TP=1 graph-free resize (`VLLM_COMPILE`, `captures 1->1`, `60.9 / 27.8 ms`, `8/8, 0.0`); in-flight shrink via `keep`+`clear` (`65.0 ms`, `16/16`, `<= 6`); `VLLM_COMPILE` `query_quant` branch freeze (`0` vs `1`) | `e1_p1.json`, `e1_p3.json`, `e1_p5.json` |
| `e9_tp2_fixed.py <case>` | TP=2 lockstep resize with scheduler `KVCacheManager` rebuilt (`VLLM_ENABLE_V1_MULTIPROCESSING=0`): `Qwen3-4B` TP=2 (`75.5 / 16.3 ms`, `8/8, 0.0`), `Qwen3-30B-A3B` MoE TP=2 (`75.3 / 19.7 ms`, `4/4, 0.0`), `Qwen3.5-35B-A3B` GDN TP=2 (`42.5 / 18.6 ms`, `4/4, 0.0`) | `e9_qwen3_4b_tp2.json`, `e9_moe_tp2.json`, `e9_gdn_tp2.json` |
| `e8_extensible_dtype.py` | `bf16 <-> fp8` recreating `ExtensibleKVCache` (`CompilationMode.NONE`, staying in extensible mode): `9.36 s` (1st w/ FP8 kernel init), `3.25 s` back to `bf16`, `3.64 s` warm 2nd; post-switch resize `fp8` (`59.2 / 18.7 ms`) & `bf16` (`58.8 / 20.4 ms`); output checks `8/8, 0.0` (no output check after post-roundtrip `bf16` resize) | `e8_extensible_dtype.json` |
| `e7_models.py mla` | `DeepSeek-V2-Lite` (MLA) graph-free resize (`47.9 / 23.4 ms`, `4/4, 0.0`) & `MLAAttention` dtype gap (27 MLA / 0 `Attention` layers) | `e7_mla.json` |
| `e10_hybrid_eagle_parity.py <case>` | `EAGLE3` resize (`61.5 / 21.7 ms`, `4/4, 0.0`) + non-extensible `fp8` parity (`4/4, 0.0`, incl. draft layer 36); `Nemotron-3-Nano` hybrid Mamba2 resize & non-extensible `fp8` noise baseline | `e10_eagle3.json`, `e10_mamba.json` |
| `e3_dp_driver.py` (+ `e3_dp_ext.py`) | Gap 1: `_min_across_ranks` spans lockstep MoE DP ranks (`world_size=2` at `DP=2, EP, TP=1`; DP0-only call blocked `25.01 s`) | `e3_dp_world_group.json` |
| `e2_regrow.py` | Gap 3: stale `warmup_committable_blocks` lets `warmup_kernels()` re-grow `64 -> 1025` blocks (`0.56 -> 9.07 GiB`); refreshing keeps `64` | `e2_regrow_low64.json` |
| `e4_scales.py` | Gap 4: rebuilt layer (`scales + query_quant`) left on CPU triggers `cudaErrorIllegalAddress (700)` on next kernel; moving to device succeeds | `e4_scales.json` |
| `e5_rdma_defrag.py` | Gap 5: without IMEX `vllm.py#L3747-L3756` disables extensible KV by default under `NixlConnector`; forced on, `commit(defragment=True)` zeroes canary `368640 -> 0` while `defragment=False` preserves it | `e5_rdma_defrag.json`, `e5_rdma_defrag_explicit.json` |
| `e6_capacity.py` | Gap 6: `kv_cache_memory_bytes` disables extensible KV (`910` blocks); default launch clamps `commit(4142)` to startup capacity `2071` (`1992` committed) | `e6_capacity.json` |

## Notes

- **Field-unit note for `e8_extensible_dtype.json`:** `init.bytes_per_block` (`9437184`) comes from `ExtensibleKVCache.bytes_per_block` (all 36 layers combined), whereas `switch_*.bytes_per_block` (`131072` in `fp8`, `262144` in `bf16`) records the per-layer `block_stride` from `kv_cache_tensors`. Total block count doubled as expected (`2560 -> 5224` at `24.69 GiB` physical memory).
- **Extensible dtype rebuild semantics:** `e8_extensible_dtype.py` frees the old `ExtensibleKVCache` and initializes a fresh `ExtensibleKVCache` with `extensible=True` for the new dtype (rather than falling back to non-extensible KV), preserving graph-free resize after the switch.
- Sliding Window Attention (SWA) was not tested because no SWA safetensors checkpoint was available on the test host.
- All hard-coded local paths and usernames have been sanitized (`$MODEL_ROOT` in JSONs and `os.environ.get("MODEL_ROOT", "/models")` in Python scripts).
