"""EXPLORATORY, development images 27/28/31 only. Not part of the locked test.

Questions fixed before running:
 1. On the same observed pixels, does averaging direct + rebuild-first scores beat direct alone?
 2. Do spots where the two models disagree hold the mistakes, more than simply
    flagging the same number of the direct model's least certain spots?
Thresholds are always chosen on the other two images (leave-one-image-out).
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
sys.path.insert(0, str(Path(__file__).resolve().parent))
import study as S

OUT = S.ROOT/"var/accuracy/combination-exploratory"; RADIUS = 6; FRACTIONS = (.3, .4, .5); ARMS = ("direct", "rebuild", "average")
IDS = [27, 28, 31]; POLICY = "strongest-r10-e25"; FLOOR = .1

def peaks(s): return S.extract_detections(s, FLOOR, RADIUS, 4000)

def field(job):
    fid, seed = job; image = S.read_image(S.DATA/"image"/f"{fid}.png"); values = image.astype(np.float32)/255
    truth = S.load_annotations(S.DATA/"bbox"/f"{fid}.txt", image.shape); rows = []
    def both(mask):
        obs = np.where(mask, values, 0).astype(np.float32)
        return S.scores_for("direct", obs, mask), S.scores_for("reconstruction-mask", obs, mask)
    def record(sampling, f, d, r):
        rows.append({"frame": fid, "seed": seed, "sampling": sampling, "fraction": f, "truth": truth, "shape": image.shape,
                     "direct": peaks(d), "rebuild": peaks(r), "average": peaks((d+r)/2)})
    for f in FRACTIONS: record("random", f, *both(S.generate_mask(image.shape, f, seed)))
    mask = S.generate_mask(image.shape, .2, seed)
    s = S.scores_for("direct", np.where(mask, values, 0).astype(np.float32), mask); rng = np.random.default_rng([seed, fid, 99])
    for f in FRACTIONS:                       # the direct model alone chooses pixels, exactly as in the locked study
        mask = S.next_mask(s, mask, int(round(mask.size*f)), S.POLICIES[POLICY], rng); s, r = both(mask); record("adaptive", f, s, r)
    return rows

def keep(ps, t): return [p for p in ps if p["score"] >= t]
def near(a, b):
    """For each detection in a: is there one in b within 4 px?"""
    if not a or not b: return np.zeros(len(a), bool)
    xy = lambda q: np.array([(p["x"], p["y"]) for p in q]); return cdist(xy(a), xy(b)).min(1) <= 4
def metric(ps, r): return S.calculate_metrics(ps, r["truth"], r["shape"])

def main():
    OUT.mkdir(parents=True, exist_ok=True); t = time.time(); rows = []
    with ProcessPoolExecutor(4) as pool:
        for i, r in enumerate(pool.map(field, [(i, s) for i in IDS for s in S.SEEDS]), 1): rows += r; print(i, "/ 9", round(time.time()-t), "s", flush=True)
    result = []
    for sampling in ("adaptive", "random"):
        for f in FRACTIONS:
            g = [r for r in rows if (r["sampling"], r["fraction"]) == (sampling, f)]; thr = {}
            for arm in ARMS:
                cache = {t: [metric(keep(r[arm], t), r) for r in g] for t in S.GRID}
                for held in IDS:
                    thr[arm, held] = max(S.GRID, key=lambda t: S.pooled([m for m, r in zip(cache[t], g) if r["frame"] != held])["f1"])
            arms = {a: [] for a in (*ARMS, "both agree", "either")}; flag = dict(n=0, caught=0, control=0, errors=0, agreed=0, agreed_right=0, donly=0, donly_right=0, ronly=0, ronly_right=0)
            for r in g:
                D, R, A = (keep(r[a], thr[a, r["frame"]]) for a in ARMS); dn, rn = near(D, R), near(R, D)
                extra = [p for p, m in zip(R, rn) if not m]
                for a, ps in (("direct", D), ("rebuild", R), ("average", A), ("both agree", [p for p, m in zip(D, dn) if m]), ("either", D+extra)):
                    arms[a].append((r["frame"], metric(ps, r)))
                m = arms["direct"][-1][1]; right = np.zeros(len(D), bool); right[m["matched_prediction_indices"]] = True
                missed = [{"x": float(x), "y": float(y)} for i, (x, y) in enumerate(np.asarray(r["truth"])) if i not in set(m["matched_annotation_indices"])]
                n = int((~dn).sum())+len(extra); errors = int((~right).sum())+len(missed)
                # an error is caught if a flagged spot sits on it
                caught = int((~right & ~dn).sum())+int(near(missed, extra).sum())
                lg = lambda p: np.log(p/(1-p)); t = min(thr["direct", r["frame"]], 1-1e-6)
                allp = sorted(r["direct"], key=lambda p: abs(lg(min(p["score"], 1-1e-6))-lg(t)))[:n]
                wrong = [p for p, ok in zip(D, right) if not ok]; ids = {(p["x"], p["y"]) for p in allp}
                below = [p for p in allp if p["score"] < t]
                control = sum((p["x"], p["y"]) in ids for p in wrong)+int(near(missed, below).sum())
                for k, v in dict(n=n, caught=caught, control=control, errors=errors, agreed=int(dn.sum()), agreed_right=int((right & dn).sum()), donly=int((~dn).sum()),
                                 donly_right=int((right & ~dn).sum()), ronly=len(extra), ronly_right=int(near(extra, missed).sum())).items(): flag[k] += v
            entry = {"sampling": sampling, "fraction": f, "runs": len(g), "thresholds": {f"{a}/{i}": v for (a, i), v in thr.items()},
                     "arms": {a: {**S.pooled([m for _, m in v]), "by_image": {i: S.pooled([m for k, m in v if k == i])["f1"] for i in IDS}} for a, v in arms.items()}, "flags": flag}
            result.append(entry); print(f"\n{sampling} {f:.0%}")
            for a, v in entry["arms"].items(): print(f"  {a:11s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f}  by image", [round(x, 3) for x in v["by_image"].values()])
            print("  flags", flag)
    (OUT/"results.json").write_text(json.dumps({"status": "exploratory, development images only", "results": result}, indent=2))

if __name__ == "__main__": main()
