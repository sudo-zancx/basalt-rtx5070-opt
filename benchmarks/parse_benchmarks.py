import argparse, json, re, os

parser = argparse.ArgumentParser(description="Parse basalt-bench JSON outputs and engine.log telemetry.")
parser.add_argument("--out-dir", default="./bench_out", help="Directory containing *.json and logs_* folders")
args = parser.parse_args()
out_dir = args.out_dir

arms = ["upstream_v073_default", "release_exact_prod", "release_maxspeed_exp"]
summary = {}

def load_json_any(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "utf-16", "utf-16-le", "cp1252"):
        try:
            txt = raw.decode(enc)
            i = txt.find("{")
            if i >= 0:
                return json.loads(txt[i:])
        except Exception:
            pass
    raise RuntimeError(f"Could not decode {path}")

print(f"{'Profile':<22} | {'conv tok/s (±sd)':<18} | {'struct tok/s (±sd)':<19} | {'prose tok/s (±sd)':<18} | {'dm_wait':<9} | {'swaps GiB':<9} | {'lossy'}")
print("-" * 116)
for arm in arms:
    jpath = os.path.join(out_dir, f"{arm}.json")
    if not os.path.exists(jpath):
        continue
    data = load_json_any(jpath)
    res = {"lossy": bool(data.get("lossy", False)), "summary": data.get("summary", [])}
    by_test = {}
    for row in data.get("summary", []):
        by_test[row.get("test", "")] = {
            "tps": round(row.get("tok_s_mean", 0.0), 2),
            "sd": round(row.get("tok_s_stddev", 0.0), 2),
        }
    logp = os.path.join(out_dir, f"logs_{arm}", "engine.log")
    dm_waits = []
    sw_in = sw_out = 0.0
    max_avg_t = 0.0
    drop_info = "0.0%"
    if os.path.exists(logp):
        txt = open(logp, "r", encoding="utf-8", errors="ignore").read()
        for m in re.finditer(r"total:\s+([0-9.]+)\s+ms/window waited", txt):
            dm_waits.append(float(m.group(1)))
        for m in re.finditer(r"shared swaps copied ([0-9.]+) MiB in, ([0-9.]+) MiB out", txt):
            sw_in += float(m.group(1))
            sw_out += float(m.group(2))
        for m in re.finditer(r"avg T ([0-9.]+)", txt):
            max_avg_t = max(max_avg_t, float(m.group(1)))
        ms = re.findall(r"dropped \(([0-9.]+)%\);\s*([0-9.]+)% of all", txt)
        if ms:
            drop_info = f"{ms[-1][1]}% all ({ms[-1][0]}% miss)"
    res["dm_wait_mean_ms"] = round(sum(dm_waits) / len(dm_waits), 2) if dm_waits else 0.0
    res["swaps_total_gib"] = round((sw_in + sw_out) / 1024.0, 1)
    res["max_avg_t"] = round(max_avg_t, 2)
    res["drop_info"] = drop_info
    summary[arm] = res
    c = by_test.get("tg conv", {"tps": 0, "sd": 0})
    s = by_test.get("tg struct", {"tps": 0, "sd": 0})
    p = by_test.get("tg prose", {"tps": 0, "sd": 0})
    print(f"{arm:<22} | {c['tps']:6.1f} (±{c['sd']:4.1f})    | {s['tps']:6.1f} (±{s['sd']:4.1f})     | {p['tps']:6.1f} (±{p['sd']:4.1f})    | {res['dm_wait_mean_ms']:6.2f} ms | {res['swaps_total_gib']:7.1f}   | {res['lossy']}")

with open(os.path.join(out_dir, "final_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
