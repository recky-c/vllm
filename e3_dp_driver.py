import json
import os
import subprocess
import sys
import time
import urllib.request

from common import MODEL_ROOT, save_json


def wait_health(url, proc, timeout_s=600):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def post_rpc(base, method, args=None):
    body = {"method": method}
    if args is not None:
        body["args"] = args
    req = urllib.request.Request(
        f"{base}/collective_rpc",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode())


def main():
    env = dict(os.environ)
    env["VLLM_SERVER_DEV_MODE"] = "1"
    env["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + ":" + env.get("PYTHONPATH", "")
    port = 18080
    base = f"http://127.0.0.1:{port}"
    logf = open("results/e3_server.log", "w")
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", f"{MODEL_ROOT}/Qwen3-30B-A3B",
        "--data-parallel-size", "2",
        "--enable-expert-parallel",
        "--max-model-len", "2048",
        "--gpu-memory-utilization", "0.6",
        "--port", str(port),
        "--worker-extension-cls", "e3_dp_ext.E3DPExt",
        "--moe-backend", "triton",
        "--enforce-eager",
    ]
    print("Starting:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    out = {}
    try:
        ready = wait_health(f"{base}/health", proc, timeout_s=480)
        out["server_ready"] = ready
        if not ready:
            out["error"] = "server did not become healthy"
        else:
            out["probe_groups"] = post_rpc(base, "probe_groups")
            print("probe_groups:", json.dumps(out["probe_groups"], indent=2), flush=True)
            t0 = time.perf_counter()
            try:
                out["min_on_dp0_only"] = post_rpc(base, "min_on_dp0_only", [25.0])
            except Exception as e:
                out["min_on_dp0_only_error"] = f"{type(e).__name__}: {e}"
            out["min_on_dp0_only_elapsed_s"] = round(time.perf_counter() - t0, 2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        logf.close()
    save_json("e3_dp_world_group.json", out)


if __name__ == "__main__":
    main()
