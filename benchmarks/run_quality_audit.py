import argparse, subprocess, json, os, re, time, urllib.request, urllib.error

parser = argparse.ArgumentParser(description="Automated Python code, strict JSON, and math quality audit for pruning modes.")
parser.add_argument("--engine-root", required=True, help="Root folder of compiled basalt release (containing bin/basalt.exe, serve/, tools/, .venv/)")
parser.add_argument("--model", required=True, help="Path to Qwen4-35B-A3B-NVFP4.basalt")
parser.add_argument("--profile", default="", help="Optional expert routing profile (.prof)")
parser.add_argument("--out-dir", default="./quality_audit_out", help="Output folder for logs and quality_audit.json")
parser.add_argument("--port", type=int, default=8091, help="Temporary local server port")
args = parser.parse_args()

EXE = os.path.join(args.engine_root, "bin", "basalt.exe")
os.makedirs(args.out_dir, exist_ok=True)

PROMPTS = {
    "code": (
        "Write a single self-contained Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
        "that merges overlapping or adjacent integer intervals, handles empty lists and unsorted input, and returns sorted tuples. "
        "Output ONLY the Python code in a ```python block, no explanation."
    ),
    "json": (
        "Return a valid JSON object with keys 'name' (string 'basalt'), 'version' (string '0.7.3'), "
        "'features' (array of exactly 3 strings: 'nvfp4', 'dflash2', 'avx2_v4'), and 'exact' (boolean true). "
        "Output ONLY raw valid JSON, no markdown fences."
    ),
    "math": (
        "A server processes 14 windows per second, each accepting 5 tokens. After a 25% latency reduction per window "
        "and a 20% increase in accepted tokens per window, what is the exact new throughput in tokens per second? "
        "Show the brief calculation and end with 'ANSWER: <number>'."
    ),
}

ARMS = [
    ("exact_v4_t16",     []),
    ("skip1_raw",        ["--route-tail-skip", "1"]),
    ("skip1_renorm",     ["--route-tail-skip", "1", "--exp", "prune_renorm=1"]),
    ("skip2_renorm",     ["--route-tail-skip", "2", "--exp", "prune_renorm=1"]),
    ("skip3_renorm",     ["--route-tail-skip", "3", "--exp", "prune_renorm=1"]),
    ("adapt_w12_renorm", ["--route-tail-skip", "1", "--exp", "prune_max_w=0.12", "--exp", "prune_renorm=1"]),
]

def run_server_eval(arm_name, extra_args):
    subprocess.run(["powershell", "-Command", "Get-Process -Name 'basalt*' -ErrorAction SilentlyContinue | Stop-Process -Force"], check=False)
    time.sleep(1)
    cmd = [
        EXE, "serve",
        "--model", args.model,
        "--host", "127.0.0.1", "--port", str(args.port),
        "--max-context", "32768", "--kv", "nvfp4", "--max-running", "1",
        "--expert-cache", "3000", "--ple-io", "direct", "--ple-row-cache", "262144",
        "--resident-budget-gib", "10.0", "--pool-workers", "4",
        "--adapt-every", "4", "--adapt-swaps", "16", "--adapt-decay", "0.92",
        "--spec", "16",
    ]
    if args.profile:
        cmd += ["--expert-profile", args.profile]
    cmd += extra_args

    logf = open(os.path.join(args.out_dir, f"{arm_name}.log"), "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd=args.engine_root)
    try:
        ready = False
        for _ in range(90):
            time.sleep(1)
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=2).read()
                ready = True
                break
            except Exception:
                if proc.poll() is not None:
                    break
        if not ready:
            return {"error": "server failed to start"}
        res = {}
        for pname, prompt in PROMPTS.items():
            body = json.dumps({
                "model": "qwen4",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 512,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            data = None
            dt = 0.0
            for _ in range(40):
                req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
                t0 = time.perf_counter()
                try:
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    dt = time.perf_counter() - t0
                    break
                except urllib.error.HTTPError as he:
                    if he.code == 503:
                        time.sleep(2)
                        continue
                    raise
            if data is None:
                return {"error": "503 timeout"}
            txt = data["choices"][0]["message"].get("content") or ""
            ctok = data.get("usage", {}).get("completion_tokens", 0)
            res[pname] = {"text": txt, "tokens": ctok, "sec": round(dt, 3), "tps": round(ctok / max(dt, 1e-6), 1)}
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        logf.close()

def grade(arm_res):
    scores = {}
    code_txt = arm_res["code"]["text"]
    m = re.search(r"```(?:python)?\s*(.*?)```", code_txt, re.S)
    code_src = m.group(1) if m else code_txt
    try:
        ns = {}
        exec(code_src, ns)
        fn = ns["merge_intervals"]
        assert fn([]) == []
        assert fn([(5, 6), (1, 3), (2, 4), (4, 5)]) == [(1, 6)]
        assert fn([(10, 12), (1, 2), (4, 5)]) == [(1, 2), (4, 5), (10, 12)]
        scores["code_pass"] = True
    except Exception as e:
        scores["code_pass"] = f"FAIL({type(e).__name__}: {e})"
    jtxt = re.sub(r"^```(?:json)?\s*|\s*```$", "", arm_res["json"]["text"].strip(), flags=re.S).strip()
    try:
        obj = json.loads(jtxt)
        scores["json_pass"] = (
            obj.get("name") == "basalt" and obj.get("version") == "0.7.3" and
            obj.get("features") == ["nvfp4", "dflash2", "avx2_v4"] and obj.get("exact") is True
        )
    except Exception as e:
        scores["json_pass"] = f"FAIL({type(e).__name__})"
    scores["math_pass"] = ("112" in arm_res["math"]["text"])
    return scores

all_res = {}
print(f"{'Arm':<18} | {'code':<10} | {'json':<8} | {'math':<6} | {'code tok/s':<10} | {'math tok/s'}")
print("-" * 78)
for name, extra in ARMS:
    r = run_server_eval(name, extra)
    if "error" in r:
        print(f"{name:<18} | ERROR: {r['error']}")
        all_res[name] = r
        continue
    g = grade(r)
    r["grade"] = g
    all_res[name] = r
    print(f"{name:<18} | {str(g['code_pass']):<10} | {str(g['json_pass']):<8} | {str(g['math_pass']):<6} | {r['code']['tps']:8.1f}   | {r['math']['tps']:8.1f}")

with open(os.path.join(args.out_dir, "quality_audit.json"), "w", encoding="utf-8") as f:
    json.dump(all_res, f, indent=2)
