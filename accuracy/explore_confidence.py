"""FOLLOW-UP ANALYSIS, not a locked test: the 18 images scored here were already used once.

Fixed before running:
 - Score -> probability: logistic fit on logit(score), development images 27/28/31 only, one per sampling/budget.
 - A candidate is "right" if matched one-to-one to an annotation within 4 px. Candidates: peaks scoring >= 0.1.
 - Q1 Are raw scores / fitted probabilities reliable on the 18 images? (expected calibration error, 10 equal bins; Brier)
 - Q2 Does a fit made at 50% of pixels stay reliable at fewer pixels?
 - Q3 Do two-model disagreements mark mistakes on the 18 images? Control: same number of least-certain direct spots.
 - Q4 On the same pixels, direct vs rebuild-first F1 (rebuild threshold for adaptive pixels from development images).
Intervals: 5,000 bootstrap draws over images.
  python accuracy/explore_confidence.py collect | analyse
"""
import json, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0, str(Path(__file__).resolve().parent))
import study as S
from explore_combination import keep, metric, near, peaks

OUT = S.ROOT/"var/accuracy/confidence-followup"; DEV = [27, 28, 31]; POLICY = "strongest-r10-e25"
PLAN = json.loads((S.OUT/"locked-plan.json").read_text()); TEST = PLAN["image_ids"]
SETTINGS = [("random", f) for f in (.2, .3, .4, .5, 1.)]+[("adaptive", f) for f in (.3, .4, .5)]

def field(job):
    fid, seed = job; image = S.read_image(S.DATA/"image"/f"{fid}.png"); values = image.astype(np.float32)/255
    truth = S.load_annotations(S.DATA/"bbox"/f"{fid}.txt", image.shape); rows = []
    def both(mask, sampling, f):
        obs = np.where(mask, values, 0).astype(np.float32); d = S.scores_for("direct", obs, mask); r = S.scores_for("reconstruction-mask", obs, mask)
        rows.append({"frame": fid, "seed": seed, "sampling": sampling, "fraction": f, "truth": truth, "shape": image.shape, "direct": peaks(d), "rebuild": peaks(r)}); return d
    for s, f in SETTINGS:
        if s == "random" and (f < 1 or seed == S.SEEDS[0]):
            mask = S.generate_mask(image.shape, f, seed); d = both(mask, s, f)
            if f == .2: preview, pmask = d, mask
    d, mask = preview, pmask; rng = np.random.default_rng([seed, fid, 99])
    for f in (.3, .4, .5): mask = S.next_mask(d, mask, int(round(mask.size*f)), S.POLICIES[POLICY], rng); d = both(mask, "adaptive", f)
    return rows

def collect():
    OUT.mkdir(parents=True, exist_ok=True); rows = []; t = time.time(); jobs = [(i, s) for i in DEV+TEST for s in S.SEEDS]
    with ProcessPoolExecutor(4) as pool:
        for i, r in enumerate(pool.map(field, jobs), 1): rows += r; print(i, "/", len(jobs), round(time.time()-t), "s", flush=True)
    pickle.dump(rows, (OUT/"candidates.pkl").open("wb"))

logit = lambda p: np.log(np.clip(p, 1e-6, 1-1e-6)/(1-np.clip(p, 1e-6, 1-1e-6)))
def candidates(rows):
    s, y, f = [], [], []
    for r in rows:
        ok = np.zeros(len(r["direct"])); ok[metric(r["direct"], r)["matched_prediction_indices"]] = 1
        s += [p["score"] for p in r["direct"]]; y += ok.tolist(); f += [r["frame"]]*len(ok)
    return np.array(s, float), np.array(y), np.array(f)
def fit(s, y):
    x = logit(s); loss = lambda w: np.mean(np.logaddexp(0, w[0]*x+w[1])-y*(w[0]*x+w[1])); w = minimize(loss, [1., 0.]).x
    return lambda q: 1/(1+np.exp(-(w[0]*logit(q)+w[1])))
def bins(p, y):
    b = np.minimum((p*10).astype(int), 9); return [{"bin": i/10, "n": int((b==i).sum()), "said": float(p[b==i].mean()), "right": float(y[b==i].mean())} for i in range(10) if (b==i).any()]
def ece(p, y): return sum(b["n"]*abs(b["said"]-b["right"]) for b in bins(p, y))/len(p)

def analyse():
    rows = pickle.load((OUT/"candidates.pkl").open("rb")); pick = lambda s, f, ids: [r for r in rows if (r["sampling"], r["fraction"]) == (s, f) and r["frame"] in ids]
    draws = np.random.default_rng(1262026).integers(0, len(TEST), (5000, len(TEST))); q = lambda v: [float(x) for x in np.quantile(v, [.025, .975])]
    pts = {(p["arm"], p["fraction"]): p["threshold"] for p in PLAN["operating_points"]}; result = []; fits = {k: fit(*candidates(pick(*k, DEV))[:2]) for k in SETTINGS}
    for k in SETTINGS:
        s, f = k; s_, y, fr = candidates(pick(s, f, TEST)); p, p50 = fits[k](s_), fits[s, .5](s_)
        def ci(prob):
            idx = {i: np.flatnonzero(fr == i) for i in TEST}; v = []
            for d in draws[:1000]: j = np.concatenate([idx[TEST[i]] for i in d]); v.append(ece(prob[j], y[j]))
            return q(v)
        e = {"sampling": s, "fraction": f, "candidates": len(y)}
        for n, v in (("raw", s_), ("fitted", p), ("fitted_at_50", p50)): e[n] = {"ece": ece(v, y), "ece_ci": ci(v), "brier": float(np.mean((v-y)**2)), "bins": bins(v, y)}
        dev = pick(s, f, DEV); td = pts["direct" if s == "random" else f"adaptive:{POLICY}", f]
        tr = pts["reconstruction-mask", f] if s == "random" else max(S.GRID, key=lambda t: S.pooled([metric(keep(r["rebuild"], t), r) for r in dev])["f1"])
        C = {i: np.zeros(12) for i in TEST}
        for r in pick(s, f, TEST):
            D, R = keep(r["direct"], td), keep(r["rebuild"], tr); dn, rn = near(D, R), near(R, D); extra = [a for a, m in zip(R, rn) if not m]
            m, mr = metric(D, r), metric(R, r); right = np.zeros(len(D), bool); right[m["matched_prediction_indices"]] = True
            hit = set(m["matched_annotation_indices"]); missed = [{"x": float(x), "y": float(z)} for i, (x, z) in enumerate(np.asarray(r["truth"])) if i not in hit]
            n = int((~dn).sum())+len(extra); ctl = sorted(r["direct"], key=lambda a: abs(logit(a["score"])-logit(td)))[:n]; ids = {(a["x"], a["y"]) for a in ctl}
            control = sum((a["x"], a["y"]) in ids for a, ok in zip(D, right) if not ok)+int(near(missed, [a for a in ctl if a["score"] < td]).sum())
            C[r["frame"]] += [n, int((~right & ~dn).sum())+int(near(missed, extra).sum()), control, int((~right).sum())+len(missed), int(dn.sum()), int((right & dn).sum()),
                              *(m[x] for x in ("true_positives","false_positives","false_negatives")), *(mr[x] for x in ("true_positives","false_positives","false_negatives"))]
        M = np.array([C[i] for i in TEST]); tot = M.sum(0); B = M[draws].sum(1); F = lambda a, o: 2*a[..., o]/(2*a[..., o]+a[..., o+1]+a[..., o+2])
        g = lambda fn: {"value": float(fn(tot)), "ci": q(fn(B))}
        e["flags"] = {"total": int(tot[0]), "per_image": tot[0]/len(pick(s, f, TEST)), "are_mistakes": g(lambda a: a[..., 1]/a[..., 0]), "control_mistakes": g(lambda a: a[..., 2]/a[..., 0]),
                      "share_of_mistakes_caught": g(lambda a: a[..., 1]/a[..., 3]), "agreed_right": g(lambda a: a[..., 5]/a[..., 4]), "direct_precision": g(lambda a: a[..., 6]/(a[..., 6]+a[..., 7]))}
        e["f1"] = {"direct": g(lambda a: F(a, 6)), "rebuild": g(lambda a: F(a, 9)), "rebuild_minus_direct": g(lambda a: F(a, 9)-F(a, 6))}; result.append(e)
        show = lambda d: f"{d['value']:.3f} [{d['ci'][0]:.3f},{d['ci'][1]:.3f}]"
        print(f"\n{s} {f:.0%} n={len(y)}  "+"  ".join(f"{n}: ECE {e[n]['ece']:.3f} [{e[n]['ece_ci'][0]:.3f},{e[n]['ece_ci'][1]:.3f}] Brier {e[n]['brier']:.3f}" for n in ("raw","fitted","fitted_at_50")))
        for n in ("raw", "fitted"): print(f"   {n:6s}", " ".join(f"{b['said']:.2f}>{b['right']:.2f}({b['n']})" for b in e[n]["bins"]))
        print("   flags", e["flags"]["total"], f"{e['flags']['per_image']:.1f}/img", *(f"{a}={show(e['flags'][a])}" for a in ("are_mistakes","control_mistakes","share_of_mistakes_caught","agreed_right","direct_precision")))
        print("   F1", *(f"{a}={show(v)}" for a, v in e["f1"].items()))
    (OUT/"results.json").write_text(json.dumps({"status": "follow-up on already used images", "results": result}, indent=2))

if __name__ == "__main__": {"collect": collect, "analyse": analyse}[sys.argv[1]]()
