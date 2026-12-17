"""FOLLOW-UP ANALYSIS on the already used test images: why does adaptive sampling lose on image 55?
Follows every annotated defect through the locked adaptive policy (20 -> 30 -> 40%) and the matched random 40% mask.
  python accuracy/explain_failure.py collect | analyse"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import study as S
from scipy.spatial import cKDTree
OUT = S.ROOT/"results/follow-up"; PLAN = json.loads((S.ROOT/"results/locked-plan.json").read_text()); ARM = PLAN["arms"][2]
PT = {(p["arm"], p["fraction"]): p for p in PLAN["operating_points"]}; disk = np.mgrid[-10:11, -10:11]; disk = disk[:, (disk**2).sum(0) <= 100]

def one(job):
    fid, seed = job; im = S.read_image(S.DATA/"image"/f"{fid}.png"); v = im.astype(np.float32)/255; truth = np.array(S.load_annotations(S.DATA/"bbox"/f"{fid}.txt", im.shape))
    look = lambda m: S.scores_for("direct", np.where(m, v, 0).astype(np.float32), m)
    def local(m):  # measured fraction within 10 pixels of each defect
        return [float(m[np.clip(int(y)+disk[0], 0, 1023), np.clip(int(x)+disk[1], 0, 1023)].mean()) for x, y in truth]
    def found(s, arm, f): p = PT[arm, f]; q = S.calculate_metrics(S.extract_detections(s, p["threshold"], p["radius"]), truth.tolist(), im.shape); return np.isin(np.arange(len(truth)), q["matched_annotation_indices"])
    def near(s): # strongest candidate (score over .3) within 10 pixels of each defect, and all candidates
        c = S.extract_detections(s, .3, 6, 4000)
        if not c: return np.zeros(len(truth)), 0, 0
        xy = np.array([[p["x"], p["y"]] for p in c]); sc = np.array([p["score"] for p in c]); t = cKDTree(xy); return np.array([max([sc[i] for i in t.query_ball_point(q, 10)], default=0) for q in truth]), len(c), int((cKDTree(truth).query(xy)[0] > 10).sum())
    m = S.generate_mask(im.shape, .2, seed); rng = np.random.default_rng([seed, fid, 99]); s = look(m); cand, n, false = near(s); f20 = found(s, "direct", .2); info = {"candidates_20": n, "false_candidates_20": false}; L = {}
    for f in (.3, .4): m = S.next_mask(s, m, round(m.size*f), S.POLICIES[ARM.split(":")[1]], rng); s = look(m); L[f] = local(m)
    c30 = found(s, ARM, .4); r = S.generate_mask(im.shape, .4, seed); rs = look(r); d = cKDTree(truth).query(truth, k=2)[0][:, 1]
    lat = np.abs(np.fft.fft2(v-v.mean()))**2; ky, kx = (np.fft.fftfreq(1024)[:, None], np.fft.fftfreq(1024)[None]); k = np.hypot(ky, kx); band = (k > .03) & (k < .2)
    info.update(mean=float(v.mean()), contrast=float(v.std()), lattice_peak_px=float(1/k.flat[np.argmax(np.where(band, lat, 0))]), noise_share=float(lat[k > .3].mean()*lat.size/lat.sum()), defects=len(truth), spacing=float(np.median(d)))
    return [{"frame": fid, "seed": seed, "defect": i, "candidate_20": float(cand[i]), "found_20": bool(f20[i]), "local_30": L[.3][i], "local_40": L[.4][i], "adaptive_40": bool(c30[i]), "random_40": bool(a), "spacing": float(d[i])} for i, a in enumerate(found(rs, "direct", .4))], {"frame": fid, "seed": seed, **info}

def collect():
    jobs = [(f, s) for f in PLAN["image_ids"] for s in S.SEEDS]; D, I = [], []
    with ProcessPoolExecutor(4) as p:
        for a, b in p.map(one, jobs): D += a; I.append(b); print(len(I), flush=True)
    pd.DataFrame(D).to_csv(OUT/"defect-trace.csv", index=False); pd.DataFrame(I).to_csv(OUT/"image-trace.csv", index=False)

def analyse():
    D, I = pd.read_csv(OUT/"defect-trace.csv"), pd.read_csv(OUT/"image-trace.csv"); D["marked"] = D.candidate_20 > 0
    c = pd.read_csv(S.ROOT/"results/cases.csv"); c = c[c.fraction == .4].groupby(["frame", "arm"])[["true_positives", "false_positives", "false_negatives"]].sum(); f = (2*c.true_positives/(2*c.true_positives+c.false_positives+c.false_negatives)).unstack()
    T = I.groupby("frame").mean().drop(columns="seed").join(D.groupby("frame").agg(marked_20=("marked", "mean"), found_20=("found_20", "mean"), local_40=("local_40", "mean"), adaptive_recall=("adaptive_40", "mean"), random_recall=("random_40", "mean"))); T["gain"] = f[ARM]-f["direct"]
    pd.set_option("display.width", 250, "display.max_columns", 40); print(T.sort_values("gain").round(3).to_string()); print(T.corr("spearman")["gain"].round(2).to_string())
    for n, g in (("image 55", D[D.frame == 55]), ("other 17", D[D.frame != 55])):
        print(n); print(g.groupby("marked").agg(n=("defect", "size"), local=("local_40", "mean"), adaptive=("adaptive_40", "mean"), random=("random_40", "mean")).round(3))
        b = pd.cut(g.local_40, [0, .3, .4, .6, .8, 1.01]); print(g.groupby(b, observed=True).agg(n=("defect", "size"), adaptive=("adaptive_40", "mean"), random=("random_40", "mean")).round(3))
if __name__ == "__main__": globals()[sys.argv[1]]()
