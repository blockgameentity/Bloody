#!/usr/bin/env python3
"""Frame-time modes of identical plain loads: per-side table and what separates the modes.

    scripts/shell python3 -I scripts/mode_diff.py target/loop/w149-ab target/loop/w152-ab ...

Reads every side dir (`report.json` + `counters-*.json`) of the given `--ab-live` outputs and prints
  1. per side: steady fps, frame ms, GPU busy, job-thread CPU, and per stage ms/frame, calls/frame and
     us/call over the steady window (`perf.frame.stages`): same work slower = calls/frame equal, us/call up;
  2. the counters (whole run, thread names folded: guest-23 -> guest) that sit outside the fast sides'
     range in every slow side, with the ratio (fast = steady fps >= FAST, slow < SLOW).
Plain-ish sides only: a side whose env switches off a big feature (VICTORY_VRAM_TILES=0) is skipped.
"""
import glob, json, os, re, statistics as st, sys

FAST, SLOW = 10.3, 6.0
STAGES = ["table_stamp", "stamp", "stamp_cbv", "bind_placed", "texture", "publish", "submit", "slot_wait", "execute", "readable"]


def sides(dirs):
    out = []
    for d in dirs:
        for s in sorted(glob.glob(os.path.join(d, "*") + "/")):
            rj, cj = os.path.join(s, "report.json"), glob.glob(os.path.join(s, "counters-*.json"))
            if not os.path.exists(rj) or not cj or "vram_tiles" in s:
                continue
            r = json.load(open(rj))
            fps = r["perf"].get("steady_fps")
            if fps:
                out.append(dict(name=os.path.basename(os.path.dirname(d + "/")) + "/" + os.path.basename(s.rstrip("/")),
                                r=r, c=json.load(open(cj[0])), fps=fps))
    return sorted(out, key=lambda s: -s["fps"])


def fold(c):
    o = {}
    for k, v in c.items():
        if not isinstance(v, (int, float)) or k.startswith("smaps") or re.search(r"\.(p50|p99|max)_us$", k):
            continue
        o[re.sub(r"^(t\.[a-z_]+)\.([A-Za-z\-]+?)-?\d*\.", r"\1.\2*.", k)] = o.get(re.sub(r"^(t\.[a-z_]+)\.([A-Za-z\-]+?)-?\d*\.", r"\1.\2*.", k), 0) + v
    return o


def table(S):
    print("side".ljust(34), "fps  frame GPU% jobs%", *[x[:10].rjust(10) for x in STAGES])
    for label, f in (("ms/frame", lambda s, x: s["ms_frame"]), ("calls/frame", lambda s, x: s["calls_frame"]),
                     ("us/call", lambda s, x: 1000 * s["ms_frame"] / max(s["calls_frame"], 1e-9))):
        print("--", label)
        for s in S:
            p = s["r"]["perf"]; fr = p.get("frame") or {}
            stg = {x["stage"]: x for x in fr.get("stages", [])}
            jobs = sorted((t["core_pct"] for t in p.get("threads", []) if t["name"].startswith("guest-")), reverse=True)[:5]
            print(s["name"][:33].ljust(34), "%5.1f %5.0f %4.0f %5.0f" % (s["fps"], fr.get("wall_ms", 0), p.get("gpu_busy_pct") or 0,
                  sum(jobs) / len(jobs) if jobs else 0), *[("%10.1f" % f(stg[x], x)) if x in stg else "         -" for x in STAGES])


def separate(S, top):
    fast = [s for s in S if s["fps"] >= FAST]; slow = [s for s in S if s["fps"] < SLOW]
    if not fast or not slow:
        print("no fast and slow sides among the given runs"); return
    F = {s["name"]: fold(s["c"]) for s in S}
    rows = []
    for k in set(k for f in F.values() for k in f):
        fv = [F[s["name"]].get(k, 0) for s in fast]; sv = [F[s["name"]].get(k, 0) for s in slow]
        if max(fv + sv) < 1e-3:
            continue
        lo, hi = min(fv), max(fv)
        if all(x > hi for x in sv) or all(x < lo for x in sv):
            fm, sm = st.mean(fv), st.mean(sv)
            rows.append((abs(sm - fm) / (st.pstdev(fv) or 1e-12), k, fm, sm))
    rows.sort(reverse=True)
    print("counters outside the fast range in every slow side (whole run; z vs the fast spread):")
    for z, k, fm, sm in rows[:top]:
        print("%7.1f %-52s fast %12.4g slow %12.4g x%.2f" % (z, k, fm, sm, (sm + 1e-12) / (fm + 1e-12)))


if __name__ == "__main__":
    S = sides(sys.argv[1:] or sorted(glob.glob("target/loop/w1*-ab")))
    table(S)
    separate(S, 40)
