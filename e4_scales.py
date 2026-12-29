import json
import os
import subprocess
import sys
import traceback

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from common import PROMPTS, QWEN3_4B, run_prompts, save_json
from e1_redo import switch_kv_cache_dtype


def run_variant(move_to_device: bool):
    import torch
    from vllm import LLM
    from vllm.config.compilation import CompilationConfig, CompilationMode

    llm = LLM(
        model=QWEN3_4B,
        max_model_len=2048,
        gpu_memory_utilization=0.35,
        kv_cache_dtype="auto",
        enable_prefix_caching=True,
        enforce_eager=False,
        dtype="bfloat16",
        compilation_config=CompilationConfig(mode=CompilationMode.NONE),
    )
    ec = llm.llm_engine.engine_core.engine_core
    res = {"move_scales_to_device": move_to_device}
    try:
        info = switch_kv_cache_dtype(ec, "fp8", move_scales_to_device=move_to_device)
        res["switch_info"] = info
        outs = run_prompts(llm, PROMPTS[:2], max_tokens=8)
        res["generate_ok"] = True
        res["sample_text"] = outs[0]["text"]
    except Exception as e:
        res["generate_ok"] = False
        res["error_type"] = type(e).__name__
        res["error"] = str(e)
        res["traceback_tail"] = traceback.format_exc()[-1200:]
    return res


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "no_move":
        save_json("e4_no_move.json", run_variant(False))
    elif mode == "move":
        save_json("e4_move.json", run_variant(True))
    else:
        out = {}
        for k in ("no_move", "move"):
            p = subprocess.run([sys.executable, __file__, k])
            fp = f"results/e4_{k}.json"
            if os.path.exists(fp):
                out[k] = json.load(open(fp))
            else:
                out[k] = {"crashed_or_no_json": True, "rc": p.returncode}
        save_json("e4_scales.json", out)
