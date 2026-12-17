"""FOLLOW-UP: does matching brightness to the training images repair adaptive sampling?

Fixed before running (16 Dec 2026):
 - Rule: after the 20% random preview, multiply pixel values so the preview's mean equals the median mean of the 64 training
   images (0.231). Only measured pixels are used. For random sampling the 40% mask's own mean is used. Nothing is retrained and
   every locked threshold stays the same.
 - Main check: the 22 images from the earlier pilot test. They were not used to train or tune these models, nor to find this
   rule, but they are not untouched: the pilot model was scored on them.
 - Main number: adaptive 40% F1, with the rule minus without, paired bootstrap over images (5,000 draws).
 - The 18 final-test images are also reported, but they suggested the rule, so they cannot confirm it."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import study as S
PLAN = json.loads((S.ROOT/"results/locked-plan.json").read_text()); ARM = PLAN["arms"][2]; PT = {(p["arm"], p["fraction"]): p for p in PLAN["operating_points"]}
SPLIT = json.loads((S.ROOT/"accuracy/split-v2.json").read_text()); PILOT, FINAL = SPLIT["consumed_baseline_test_ids"], PLAN["image_ids"]; LEVEL = .231
assert not set(PILOT) & set(FINAL+SPLIT["train_ids"]+SPLIT["validation_ids"])
def one(job):
    fid, seed, fix = job; im = S.read_image(S.DATA/"image"/f"{fid}.png"); raw = im.astype(np.float32)/255; truth = S.load_annotations(S.DATA/"bbox"/f"{fid}.txt", im.shape); out = []
    def look(m, k): return S.scores_for("direct", np.where(m, np.clip(raw*k, 0, 1), 0).astype(np.float32), m)
    def add(arm, f, s): p = PT[arm, f]; q = S.calculate_metrics(S.extract_detections(s, p["threshold"], p["radius"], 2000), truth, im.shape); out.append({"frame": fid, "seed": seed, "fix": fix, "arm": arm.split(":")[0], "fraction": f, "brightness": float(raw.mean()), "tp": q["true_positives"], "fp": q["false_positives"], "fn": q["false_negatives"]})
    m = S.generate_mask(im.shape, .2, seed); k = LEVEL/raw[m].mean() if fix else 1; rng = np.random.default_rng([seed, fid, 99]); s = look(m, k)
    for f in (.3, .4): m = S.next_mask(s, m, round(m.size*f), S.POLICIES[ARM.split(":")[1]], rng); s = look(m, k); add(ARM, f, s)
    m = S.generate_mask(im.shape, .4, seed); add("direct", .4, look(m, LEVEL/raw[m].mean() if fix else 1)); return out
if __name__ == "__main__":
    jobs = [(f, s, x) for f in PILOT+FINAL for s in S.SEEDS for x in (False, True)]; R = []
    with ProcessPoolExecutor(4) as p:
        for i, r in enumerate(p.map(one, jobs), 1): R += r; print(i, len(jobs), flush=True) if i % 20 == 0 else None
    R = pd.DataFrame(R); R.to_csv(S.ROOT/"results/follow-up/brightness-fix-cases.csv", index=False); res = {}; F = lambda c: 2*c[..., 0]/(2*c[..., 0]+c[..., 1]+c[..., 2])
    for name, ids in (("pilot_22", PILOT), ("final_18", FINAL)):
        D = np.random.default_rng(1272026).integers(0, len(ids), (5000, len(ids)))
        C = {k: g.groupby("frame")[["tp", "fp", "fn"]].sum().loc[ids].to_numpy(float) for k, g in R[R.frame.isin(ids)].groupby(["arm", "fraction", "fix"])}
        def diff(a, b): d = F(C[a][D].sum(1))-F(C[b][D].sum(1)); return {"difference": float(F(C[a].sum(0))-F(C[b].sum(0))), "ci": np.quantile(d, [.025, .975]).tolist(), "better_on": int((F(C[a]) > F(C[b])).sum())}
        o = {f"{a} {int(f*100)}% {'fixed' if x else 'as locked'}": {"f1": float(F(c.sum(0))), "precision": c.sum(0)[0]/c.sum(0)[:2].sum(), "recall": c.sum(0)[0]/(c.sum(0)[0]+c.sum(0)[2]), "worst_image_f1": float(F(c).min())} for (a, f, x), c in C.items()}
        o["fix effect"] = {f"{a} {int(f*100)}%": diff((a, f, True), (a, f, False)) for a, f in (("adaptive", .3), ("adaptive", .4), ("direct", .4))}
        o["adaptive minus random at 40%"] = {"as locked": diff(("adaptive", .4, False), ("direct", .4, False)), "both fixed": diff(("adaptive", .4, True), ("direct", .4, True))}; res[name] = o
    (S.ROOT/"results/follow-up/brightness-fix.json").write_text(json.dumps({"rule": __doc__, "results": res}, indent=2)); print(json.dumps(res, indent=1))
