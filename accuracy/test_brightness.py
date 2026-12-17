"""FOLLOW-UP on used images: does image brightness cause the adaptive failure? Rescales pixel values before anything else runs.
Same masks seeds, locked thresholds. Also reports F1 at the best threshold for that image, to separate 'weak scores' from 'cannot see'."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import study as S
PLAN = json.loads((S.ROOT/"results/locked-plan.json").read_text()); ARM = PLAN["arms"][2]; PT = {(p["arm"], p["fraction"]): p for p in PLAN["operating_points"]}
means = pd.read_csv(S.ROOT/"results/follow-up/image-trace.csv").groupby("frame")["mean"].first()
def one(job):
    fid, seed, target = job; im = S.read_image(S.DATA/"image"/f"{fid}.png"); v = im.astype(np.float32)/255; truth = S.load_annotations(S.DATA/"bbox"/f"{fid}.txt", im.shape)
    v = np.clip(v*(1 if target is None else target/v.mean()), 0, 1); look = lambda m: S.scores_for("direct", np.where(m, v, 0).astype(np.float32), m); out = []
    m = S.generate_mask(im.shape, .2, seed); rng = np.random.default_rng([seed, fid, 99]); s = look(m)
    for f in (.3, .4): m = S.next_mask(s, m, round(m.size*f), S.POLICIES[ARM.split(":")[1]], rng); s = look(m)
    for arm, sc in ((ARM, s), ("direct", look(S.generate_mask(im.shape, .4, seed))), ("full", look(np.ones(im.shape, bool)))):
        p = PT[arm if arm != "full" else "direct", .4 if arm != "full" else 1.]; pk = S.extract_detections(sc, .1, p["radius"], 2000)
        for name, ts in (("locked", [p["threshold"]]), ("best", S.GRID)):
            b = max((S.calculate_metrics([d for d in pk if d["score"] >= t], truth, im.shape) | {"t": t} for t in ts), key=lambda q: q["f1"])
            out.append({"frame": fid, "seed": seed, "brightness": "original" if target is None else round(target, 3), "arm": arm.split(":")[0], "threshold": name, "t": b["t"], "tp": b["true_positives"], "fp": b["false_positives"], "fn": b["false_negatives"]})
    return out
if __name__ == "__main__":
    jobs = [(f, s, t) for f, ts in ((55, (None, .24, .205)), (68, (None, .24, .205)), (38, (None, .286)), (47, (None, .286))) for t in ts for s in S.SEEDS]
    with ProcessPoolExecutor(4) as p: R = pd.DataFrame([x for r in p.map(one, jobs) for x in r])
    R.to_csv(S.ROOT/"results/follow-up/brightness-test.csv", index=False); g = R.groupby(["frame", "brightness", "arm", "threshold"])[["tp", "fp", "fn"]].sum(); g["recall"] = g.tp/(g.tp+g.fn); g["precision"] = g.tp/(g.tp+g.fp); g["f1"] = 2*g.tp/(2*g.tp+g.fp+g.fn)
    print({k: v["threshold"] for k, v in PT.items()}); print(means.round(3).to_dict()); print(g.round(3).to_string())
