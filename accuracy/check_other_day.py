"""FOLLOW-UP: does sparse detection still agree with full scanning on the same material recorded on ANOTHER DAY?

Data: Khan et al., Zenodo 7696721 (CC BY 4.0), Exp_STEM_DayB_211images.zip. These images have NO defect markings, so this
measures agreement between a sparse scan and the same detector's full scan. It does NOT measure accuracy.

Fixed before running (16 Dec 2026):
 - Images: 30 evenly spaced files of the 211 (sorted by name), one random pattern (seed 125). File 0 is used only to check that
   the intensity conversion works and is never scored.
 - Intensity: the raw files use another scale, so measured pixels are shifted and stretched to the training images' median mean
   (0.231) and spread (0.0933). Only measured pixels set this; adaptive uses its 20% first look. Nothing is retrained and every
   locked threshold stays the same.
 - Main number: agreement F1 (4-pixel matching) of direct 50% with the full scan, bootstrap over images (5,000 draws).
 - Yardstick: the same code and conversion on the 18 marked test images, where accuracy against the markings is also reported.
Usage: python accuracy/check_other_day.py path/to/DayB.zip [--one]"""
import io, json, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from PIL import Image
import study as S
PLAN = json.loads((S.ROOT/"results/locked-plan.json").read_text()); ARM = PLAN["arms"][2]; PT = {(p["arm"], p["fraction"]): p for p in PLAN["operating_points"]}
MEAN, SD, SEED = .2310661615, .0933086628, 125
def names(z): return sorted(n for n in z.namelist() if n.lower().endswith(".tif"))
def one(job):
    group, fid, path = job; truth = None
    if group == "other day":
        with zipfile.ZipFile(path) as z: raw = np.array(Image.open(io.BytesIO(z.read(names(z)[fid])))).astype(np.float32)
    else: im = S.read_image(S.DATA/"image"/f"{fid}.png"); raw = im.astype(np.float32)/255; truth = S.load_annotations(S.DATA/"bbox"/f"{fid}.txt", im.shape)
    out = []; shape = raw.shape
    def fit(m): return raw[m].mean(), raw[m].std()
    def look(m, c): return S.scores_for("direct", np.where(m, np.clip((raw-c[0])/c[1]*SD+MEAN, 0, 1), 0).astype(np.float32), m)
    def add(arm, f, s):
        p = PT[arm, f]; d = S.extract_detections(s, p["threshold"], p["radius"], 2000); r = {"group": group, "image": fid, "arm": arm.split(":")[0], "fraction": f, "detections": len(d)}
        for k, t in (("agree", ref), ("true", truth)):
            if t is not None: q = S.calculate_metrics(d, t, shape); r |= {f"{k}_tp": q["true_positives"], f"{k}_fp": q["false_positives"], f"{k}_fn": q["false_negatives"]}
        out.append(r); return d
    ref = None; m = np.ones(shape, bool); ref = [(p["x"], p["y"]) for p in add("direct", 1.0, look(m, fit(m)))]
    for f in (.2, .3, .4, .5): m = S.generate_mask(shape, f, SEED); add("direct", f, look(m, fit(m)))
    m = S.generate_mask(shape, .2, SEED); c = fit(m); rng = np.random.default_rng([SEED, fid, 99]); s = look(m, c)
    for f in (.3, .4, .5): m = S.next_mask(s, m, round(m.size*f), S.POLICIES[ARM.split(":")[1]], rng); s = look(m, c); add(ARM, f, s)
    return out
if __name__ == "__main__":
    path = sys.argv[1]
    if "--one" in sys.argv: print(pd.DataFrame(one(("other day", 0, path))).to_string()); sys.exit()
    with zipfile.ZipFile(path) as z: n = len(names(z))
    jobs = [("other day", int(i), path) for i in np.linspace(1, n-1, 30).round()]+[("marked test images", i, path) for i in PLAN["image_ids"]]; R = []
    with ProcessPoolExecutor(4) as p:
        for i, r in enumerate(p.map(one, jobs), 1): R += r; print(i, len(jobs), flush=True) if i % 6 == 0 else None
    R = pd.DataFrame(R); R.to_csv(S.ROOT/"results/follow-up/other-day-cases.csv", index=False); res = {}; F = lambda c: 2*c[..., 0]/np.maximum(2*c[..., 0]+c[..., 1]+c[..., 2], 1)
    for g, G in R.groupby("group"):
        ids = sorted(G.image.unique()); D = np.random.default_rng(1272026).integers(0, len(ids), (5000, len(ids))); res[g] = {}
        for (a, f), x in G.groupby(["arm", "fraction"]):
            x = x.set_index("image").loc[ids]; o = {"detections_per_image": float(x.detections.median()), "fewest": int(x.detections.min()), "most": int(x.detections.max())}
            for k in ("agree", "true"):
                c = x[[f"{k}_tp", f"{k}_fp", f"{k}_fn"]]
                if c.notna().all(None): c = c.to_numpy(float); o[k] = {"f1": float(F(c.sum(0))), "ci": np.quantile(F(c[D].sum(1)), [.025, .975]).tolist(), "lowest_image": float(F(c).min())}
            res[g][f"{a} {int(f*100)}%"] = o
    (S.ROOT/"results/follow-up/other-day.json").write_text(json.dumps({"rule": __doc__, "results": res}, indent=2)); print(json.dumps(res, indent=1))
