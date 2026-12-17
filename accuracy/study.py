"""Matched-budget study: direct, reconstruction-first and adaptive acquisition.

  python accuracy/study.py dev      tune every arm on development fields 27/28/31
  python accuracy/study.py lock     freeze checkpoints + operating points (hashes)
  python accuracy/study.py confirm  evaluate the 18 reserved fields exactly once
"""
import argparse, csv, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from auditstem.science.engine import (calculate_metrics, extract_detections, generate_mask,
    interpolate_observations, load_annotations, read_image)
from auditstem.science.learning import predict_scores

DATA = ROOT/"data-quality-audit/physics-evidence/wse2-full"
OUT = ROOT/"var/accuracy/final-study"
DIRECT = ROOT/"accuracy/v2-normalized/model.pt"
RECON = {v: ROOT/f"accuracy/v2-reconstruction-{v}/model.pt" for v in ("mask", "ones")}
SEEDS = (125, 126, 127)
UNIFORM = (.1, .2, .3, .4, .5, 1.)
ADAPTIVE = (.3, .4, .5)          # all start from the same 20% uniform preview
TTA = [0, 1, 2, 3]
RADII = (6, 8, 10)
GRID = sorted({round(float(t), 6) for t in [*np.arange(.1, .85, .05), *np.arange(.85, .99501, .0025), .9975, .999, .9995]})
POLICIES = {f"{rank}-r{r}-e{int(e*100)}": {"rank": rank, "radius": r, "explore": e}
            for rank in ("strongest", "ambiguous") for r in (6, 10) for e in (.25, .5)}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def scores_for(arm, observed, mask):
    if arm.startswith("reconstruction"):
        variant = arm.split("-")[1]
        rec = interpolate_observations(observed, mask)
        return predict_scores(rec, mask if variant == "mask" else np.ones_like(mask), RECON[variant], TTA)[0]
    return predict_scores(observed, mask, DIRECT, TTA)[0]

def next_mask(scores, mask, total, policy, rng):
    """Choose new pixels from scores and the mask only: no labels, no hidden values."""
    new = total - int(mask.sum()); explore = int(round(new*policy["explore"])); target = new-explore
    mask = mask.copy(); peaks = extract_detections(scores, .3, 6, 4000)
    if policy["rank"] == "ambiguous": peaks.sort(key=lambda p: abs(p["score"]-.9))
    r = policy["radius"]; h, w = mask.shape; yy, xx = np.mgrid[-r:r+1, -r:r+1]; disk = yy**2+xx**2 <= r*r
    for p in peaks:
        if target <= 0: break
        y, x = int(p["y"])+yy[disk], int(p["x"])+xx[disk]; ok = (y>=0)&(y<h)&(x>=0)&(x<w); y, x = y[ok], x[ok]
        free = ~mask[y, x]; y, x = y[free][:target], x[free][:target]
        mask[y, x] = True; target -= len(y)
    free = np.flatnonzero(~mask); pick = rng.choice(free, total-int(mask.sum()), replace=False)
    mask.flat[pick] = True
    return mask

def field(job):
    """All requested arms for one field and mask seed -> peaks per (arm, budget, radius)."""
    fid, seed, arms, policies = job
    image = read_image(DATA/"image"/f"{fid}.png"); values = image.astype(np.float32)/255
    truth = load_annotations(DATA/"bbox"/f"{fid}.txt", image.shape); rows = []
    def record(arm, f, scores, mask, seconds):
        assert int(mask.sum()) == int(round(mask.size*f))
        for r in RADII:
            rows.append({"frame": fid, "seed": seed, "arm": arm, "fraction": f, "radius": r, "seconds": seconds,
                         "pixels": int(mask.sum()), "peaks": extract_detections(scores, .1, r, 2000), "truth": truth, "shape": image.shape})
    preview = None
    for arm in arms:
        for f in UNIFORM:
            if f == 1 and seed != SEEDS[0]: continue
            mask = generate_mask(image.shape, f, seed); observed = np.where(mask, values, 0).astype(np.float32)
            t = time.perf_counter(); s = scores_for(arm, observed, mask); record(arm, f, s, mask, time.perf_counter()-t)
            if arm == "direct" and f == .2: preview = s
    for name in policies:
        mask = generate_mask(image.shape, .2, seed)
        s = preview if preview is not None else scores_for("direct", np.where(mask, values, 0).astype(np.float32), mask)
        preview = s; rng = np.random.default_rng([seed, fid, 99]); t = time.perf_counter()
        for f in ADAPTIVE:
            mask = next_mask(s, mask, int(round(mask.size*f)), POLICIES[name], rng)
            s = scores_for("direct", np.where(mask, values, 0).astype(np.float32), mask)
            record(f"adaptive:{name}", f, s, mask, time.perf_counter()-t)
    return rows

def run(ids, arms, policies, workers=4):
    jobs = [(f, s, arms, policies) for f in ids for s in SEEDS]; out = []; t = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(field, jobs), 1):
            out += r; print(f"{i}/{len(jobs)} {time.time()-t:.0f}s", flush=True)
    return out

def score(row, threshold):
    return calculate_metrics([p for p in row["peaks"] if p["score"] >= threshold], row["truth"], row["shape"])

def pooled(ms):
    tp, fp, fn = (sum(m[k] for m in ms) for k in ("true_positives", "false_positives", "false_negatives"))
    return {"tp": tp, "fp": fp, "fn": fn, "precision": tp/max(1,tp+fp), "recall": tp/max(1,tp+fn), "f1": 2*tp/max(1,2*tp+fp+fn)}

def dev():
    split = json.loads((ROOT/"accuracy/split-v2.json").read_text()); ids = split["validation_ids"]
    rows = run(ids, ["direct", "reconstruction-mask", "reconstruction-ones"], list(POLICIES)); table = []
    for arm, f in sorted({(r["arm"], r["fraction"]) for r in rows}):
        best = None
        for radius in RADII:
            group = [r for r in rows if (r["arm"], r["fraction"], r["radius"]) == (arm, f, radius)]
            for t in GRID:
                p = pooled([score(r, t) for r in group])
                if best is None or (p["f1"], p["precision"]) > (best["f1"], best["precision"]):
                    best = {"arm": arm, "fraction": f, "threshold": t, "radius": radius, **p}
        table.append(best)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"development.json").write_text(json.dumps(table, indent=2))
    for r in table: print(f"{r['arm']:32s} {r['fraction']:.1f} thr={r['threshold']:.4f} r={r['radius']} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")

def lock():
    if (OUT/"locked-plan.json").exists(): raise SystemExit("Already locked.")
    table = json.loads((OUT/"development.json").read_text())
    mean = lambda arm, fs: float(np.mean([r["f1"] for r in table if r["arm"] == arm and r["fraction"] in fs]))
    recon = max(("reconstruction-mask", "reconstruction-ones"), key=lambda a: mean(a, (.2, .3, .4, .5)))
    policy = max(POLICIES, key=lambda p: mean(f"adaptive:{p}", ADAPTIVE))
    arms = ["direct", recon, f"adaptive:{policy}"]
    split = json.loads((ROOT/"accuracy/split-v2.json").read_text())
    used = set(split["train_ids"])|set(split["validation_ids"])|set(split["consumed_baseline_test_ids"])
    assert len(split["confirmation_ids"]) == 18 and not used & set(split["confirmation_ids"])
    plan = {"status": "locked_before_confirmation", "locked_at": datetime.now().isoformat(timespec="seconds"),
        "image_ids": split["confirmation_ids"], "mask_seeds": SEEDS, "arms": arms, "policy": POLICIES[policy],
        "checkpoints": {"direct": sha(DIRECT), recon: sha(RECON[recon.split('-')[1]])}, "study_script_sha256": sha(__file__),
        "operating_points": [{k: r[k] for k in ("arm","fraction","threshold","radius")} for r in table if r["arm"] in arms],
        "primary_endpoint": "pooled F1 at 40% observed; paired image bootstrap differences",
        "comparisons": [["direct", recon], [f"adaptive:{policy}", "direct"]], "matching_tolerance_pixels": 4,
        "selection": "development fields 27/28/31 only: recon by mean F1 at 20-50%, policy by mean F1 at 30-50%"}
    (OUT/"locked-plan.json").write_text(json.dumps(plan, indent=2)); print(json.dumps(plan, indent=2))

def confirm():
    plan = json.loads((OUT/"locked-plan.json").read_text())
    if (OUT/"confirmation-started.txt").exists(): raise SystemExit("Confirmation was already run once; refusing to repeat.")
    arms = plan["arms"]; recon = arms[1]; policy = arms[2].split(":")[1]
    assert sha(__file__) == plan["study_script_sha256"] and sha(DIRECT) == plan["checkpoints"]["direct"] and sha(RECON[recon.split("-")[1]]) == plan["checkpoints"][recon]
    (OUT/"confirmation-started.txt").write_text(datetime.now().isoformat())
    rows = run(plan["image_ids"], arms[:2], [policy]); points = {(p["arm"], p["fraction"]): p for p in plan["operating_points"]}; cases = []
    coords = []
    for r in rows:
        p = points[(r["arm"], r["fraction"])]
        if r["radius"] != p["radius"]: continue
        m = score(r, p["threshold"])
        cases.append({k: r[k] for k in ("frame","seed","arm","fraction","pixels","seconds")} |
                     {k: m[k] for k in ("true_positives","false_positives","false_negatives","precision","recall","f1","localization_error_pixels")})
        coords += [{"frame": r["frame"], "seed": r["seed"], "arm": r["arm"], "fraction": r["fraction"], **d} for d in r["peaks"] if d["score"] >= p["threshold"]]
    ids = plan["image_ids"]; draws = np.random.default_rng(1252026).integers(0, len(ids), (5000, len(ids))); boot = {}; summary = []
    for arm, f in sorted({(c["arm"], c["fraction"]) for c in cases}):
        g = [c for c in cases if (c["arm"], c["fraction"]) == (arm, f)]
        counts = np.array([[sum(c[k] for c in g if c["frame"] == i) for k in ("true_positives","false_positives","false_negatives")] for i in ids], float)
        tp, fp, fn = counts[draws].sum(1).T; boot[(arm, f)] = 2*tp/(2*tp+fp+fn); q = np.quantile(boot[(arm, f)], [.025, .975])
        errs = [(c["localization_error_pixels"], c["true_positives"]) for c in g if c["true_positives"]]
        summary.append({"arm": arm, "fraction": f, **pooled(g), "f1_low": q[0], "f1_high": q[1],
            "localization_error_pixels": sum(a*b for a, b in errs)/sum(b for _, b in errs), "median_seconds": float(np.median([c["seconds"] for c in g])), "runs": len(g)})
    f1 = {(s["arm"], s["fraction"]): s["f1"] for s in summary}; diffs = []
    for a, b in plan["comparisons"]:
        for f in sorted({x for (n, x) in f1 if n == a} & {x for (n, x) in f1 if n == b}):
            q = np.quantile(boot[(a, f)]-boot[(b, f)], [.025, .975])
            diffs.append({"a": a, "b": b, "fraction": f, "f1_difference": f1[(a, f)]-f1[(b, f)], "low": q[0], "high": q[1]})
    (OUT/"confirmation.json").write_text(json.dumps({"plan": plan, "summary": summary, "differences": diffs, "cases": cases}, indent=2))
    for name, data in (("cases", cases), ("summary", summary), ("differences", diffs), ("coordinates", coords)):
        with (OUT/f"{name}.csv").open("w", newline="") as h: w = csv.DictWriter(h, list(data[0])); w.writeheader(); w.writerows(data)
    for s in summary: print(f"{s['arm']:32s} {s['fraction']:.1f} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} [{s['f1_low']:.3f},{s['f1_high']:.3f}] loc={s['localization_error_pixels']:.2f} t={s['median_seconds']:.2f}")
    for d in diffs: print(f"{d['a']} - {d['b']} @{d['fraction']}: {d['f1_difference']:+.3f} [{d['low']:+.3f},{d['high']:+.3f}]")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("dev", "lock", "confirm")); {"dev": dev, "lock": lock, "confirm": confirm}[ap.parse_args().cmd]()
