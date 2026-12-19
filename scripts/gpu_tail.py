#!/usr/bin/env python3
"""Distribution of GPU time over ALL pipelines of a run (needs VICTORY_GPU_TIME_TOP=4096 or VICTORY_GPU_TIME_ALL=1).

usage: gpu_tail.py <run.log> [--last N windows=8] [--frames F | --ms-per-frame M] [--console console.tsv] [--tsv out.tsv]
Frames: --frames F, else sum(gpu_ms)/M for --ms-per-frame M (the report's `perf steady` figure), else 1.
"""
import re, sys, argparse, collections
ap = argparse.ArgumentParser()
ap.add_argument("log"); ap.add_argument("--last", type=int, default=8)
ap.add_argument("--frames", type=float); ap.add_argument("--ms-per-frame", type=float)
ap.add_argument("--console", default=None); ap.add_argument("--tsv"); ap.add_argument("--top", type=int, default=40)
a = ap.parse_args()
row = re.compile(r"^\s+([0-9.]+) ms\s+[0-9.]+% x(\d+)\s+(.*?)(?: window_s=([0-9.]+) gpu_ms=([0-9.]+).*)?$")
wins, cur = [], None
for line in open(a.log, errors="replace"):
    if "GPU time by pipeline:" in line:
        cur = []; continue
    if cur is None: continue
    m = row.match(line.rstrip("\n"))
    if not m:
        cur = None; continue
    cur.append((float(m[1]), int(m[2]), m[3]))
    if m[5]:
        wins.append((float(m[5]), float(m[4]), cur)); cur = None
steady = wins[-a.last:]
tot = sum(w[0] for w in steady)
frames = a.frames or (tot / a.ms_per_frame if a.ms_per_frame else 1.0)
agg = collections.defaultdict(lambda: [0.0, 0])
for _, _, rows in steady:
    for ms, n, lab in rows:
        agg[lab][0] += ms; agg[lab][1] += n
console = {}
if a.console:
    for l in open(a.console):
        if l.startswith("#"): continue
        p = l.rstrip().split("\t")
        if len(p) >= 4: console[p[0]] = (p[1], int(p[3]))
def kind(lab):
    if lab.startswith("compute:"): return "compute"
    if lab.startswith("(no pipeline"): return "none"
    if lab.startswith("("): return "none"
    return "graphics"
def family(lab):
    m = re.search(r"\(([^)]*)\)", lab)
    n = m[1] if m else lab
    if lab.startswith("compute:"):
        return n.split(":")[0]
    return re.sub(r"\d+$", "", n.split(":")[-1])
def cinstr(lab):
    t = 0
    for h in re.findall(r"(?:compute|mesh|vertex|pixel):([0-9a-f]{16})", lab):
        if h in console: t += console[h][1]
    return t
rows = []
for lab, (ms, n) in agg.items():
    rows.append(dict(lab=lab, kind=kind(lab), fam=family(lab), mspf=ms / frames, bpf=n / frames,
                     usb=1000 * ms / max(n, 1), cin=cinstr(lab)))
rows.sort(key=lambda r: -r["mspf"])
print(f"windows {len(steady)} of {len(wins)}; sum gpu_ms {tot:.0f}; frames {frames:.1f}; pipelines {len(rows)}; total {sum(r['mspf'] for r in rows):.2f} ms/frame")
if a.tsv:
    with open(a.tsv, "w") as f:
        f.write("rank\tms_per_frame\tbinds_per_frame\tus_per_bind\tkind\tconsole_instrs\tlabel\n")
        for i, r in enumerate(rows, 1):
            f.write(f"{i}\t{r['mspf']:.4f}\t{r['bpf']:.3f}\t{r['usb']:.2f}\t{r['kind']}\t{r['cin']}\t{r['lab']}\n")
def band(lo, hi):
    sel = rows[lo:hi]
    s = sum(r["mspf"] for r in sel)
    c = sum(r["mspf"] for r in sel if r["kind"] == "compute"); g = sum(r["mspf"] for r in sel if r["kind"] == "graphics")
    b = sum(r["bpf"] for r in sel)
    return f"ranks {lo+1}-{min(hi,len(rows))}: {s:.2f} ms/frame (compute {c:.2f}, graphics {g:.2f}), {b:.0f} binds/frame, {1000*s/max(b,1e-9):.1f} us/bind"
for lo, hi in [(0, 10), (10, 40), (40, 100), (100, 200), (200, 400), (400, 10**6)]: print(band(lo, hi))
print("\n-- tail (rank > top) by us/bind bucket --")
tail = rows[a.top:]
bk = [(0, 10), (10, 20), (20, 50), (50, 100), (100, 300), (300, 1000), (1000, 1e12)]
for lo, hi in bk:
    sel = [r for r in tail if lo <= r["usb"] < hi]
    print(f"  {lo:>5}-{hi:<8.0f} us/bind: {len(sel):4d} pipelines {sum(r['mspf'] for r in sel):6.2f} ms/frame {sum(r['bpf'] for r in sel):8.1f} binds/frame")
print("\n-- tail by kind --")
for k in ("compute", "graphics", "none"):
    sel = [r for r in tail if r["kind"] == k]
    print(f"  {k:9s} {len(sel):4d} pipelines {sum(r['mspf'] for r in sel):6.2f} ms/frame {sum(r['bpf'] for r in sel):8.1f} binds/frame")
print("\n-- tail by family (top 25) --")
fam = collections.defaultdict(lambda: [0, 0.0, 0.0, "x"])
for r in tail:
    f = fam[(r["kind"], r["fam"])]; f[0] += 1; f[1] += r["mspf"]; f[2] += r["bpf"]
for (k, n), v in sorted(fam.items(), key=lambda kv: -kv[1][1])[:25]:
    print(f"  {k:8s} {n[:44]:44s} {v[0]:4d} pipes {v[1]:6.2f} ms/f {v[2]:7.1f} binds/f {1000*v[1]/max(v[2],1e-9):7.1f} us/bind")
print("\n-- ranks 41..80 --")
for i, r in enumerate(rows[a.top:a.top+40], a.top + 1):
    print(f"  {i:4d} {r['mspf']:6.3f} ms/f {r['bpf']:7.1f} b/f {r['usb']:7.1f} us/b cons={r['cin']:6d} {r['lab'][:110]}")
