"""FOLLOW-UP: do two ideas from SmartEM (Meirovitch et al., Nature Methods 2026) improve adaptive sampling?

Fixed before running (16 Dec 2026):
 - Idea 1, mixed training. SmartEM trains its network on images that mix fast and slow scans. Our detector was trained only on
   evenly random pixels, but adaptive sampling gives it dense discs on a sparse background.
     "mixed"   = locked detector + 1,200 more training steps; half of the 30/40/50% examples use adaptive patterns.
     "control" = the same extra steps, crops and settings, with random patterns only. It shows what extra training alone does.
 - Idea 2, error network. SmartEM looks again where a second network predicts mistakes. "errors" trains a small network on the
   64 training images to predict the detector's misses and false alarms. The sampling rule is unchanged; only the map differs.
 - Every arm uses the brightness correction (measured mean -> 0.231). Thresholds are tuned per arm on development images
   27/28/31 only. The last training step is used, with no choice between checkpoints.
 - Main check: the 22 earlier pilot-test images (used before, so this is exploratory). Main numbers, F1 at 40% of pixels with a
   paired image bootstrap: (1) mixed minus control, both looking at candidates; (2) errors minus candidates, both with "mixed".
 - The 18 final-test images are also reported, but they have been used before and cannot confirm anything new.

  python accuracy/compare_smartem.py cache|train|evaluate CACHE_FOLDER      (the cache needs about 1.5 GB)"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import study as S
from auditstem.science.learning import _build_model, _torch, make_target

PLAN = json.loads((S.ROOT/"results/locked-plan.json").read_text()); SPLIT = json.loads((S.ROOT/"accuracy/split-v2.json").read_text())
TRAIN, DEV, PILOT, FINAL = SPLIT["train_ids"], SPLIT["validation_ids"], SPLIT["consumed_baseline_test_ids"], PLAN["image_ids"]
assert not (set(TRAIN)|set(DEV)) & set(PILOT+FINAL) and not set(PILOT) & set(FINAL)
POLICY, LEVEL, STEPS, SIZE = PLAN["policy"], .231, 1200, 128
POINT = {p["fraction"]: p["threshold"] for p in PLAN["operating_points"] if p["arm"].startswith("adaptive")} | {.2: next(p["threshold"] for p in PLAN["operating_points"] if p["arm"] == "direct" and p["fraction"] == .2)}
MODELS = S.ROOT/"accuracy/smartem"; CACHE = Path(sys.argv[2]) if len(sys.argv) > 2 else None
DETECTORS = {"locked": S.DIRECT, "control": MODELS/"control.pt", "mixed": MODELS/"mixed.pt"}

@lru_cache(maxsize=70)
def frame(fid):
    im = S.read_image(S.DATA/"image"/f"{fid}.png"); return im.astype(np.float32)/255, np.asarray(S.load_annotations(S.DATA/"bbox"/f"{fid}.txt", im.shape), float).reshape(-1, 2)
def look(raw, m, k): return np.where(m, np.clip(raw*k, 0, 1), 0).astype(np.float32)
def mistakes(scores, truth, threshold):
    found = np.array([(d["x"], d["y"]) for d in S.extract_detections(scores, threshold, 6, 2000)]).reshape(-1, 2)
    far = lambda a, b: a if not len(b) else a[cKDTree(b).query(a)[0] > 4] if len(a) else a
    return np.vstack([far(truth, found), far(found, truth)])

def cache_one(job):
    """Adaptive patterns, detector scores and detector mistakes on one training image."""
    fid, seed = job; raw, truth = frame(fid); m = S.generate_mask(raw.shape, .2, seed); k = LEVEL/raw[m].mean(); rng = np.random.default_rng([seed, fid, 7])
    masks, scores, wrong = [m], [], {}
    for i, f in enumerate((.2, .3, .4)):
        s = S.predict_scores(look(raw, m, k), m, S.DIRECT, S.TTA)[0]; scores.append(s.astype(np.float16)); wrong[str(i)] = mistakes(s, truth, POINT[f])
        m = S.next_mask(s, m, round(m.size*(f+.1)), POLICY, rng); masks.append(m)
    np.save(CACHE/f"{fid}-{seed}-m.npy", np.stack(masks)); np.save(CACHE/f"{fid}-{seed}-s.npy", np.stack(scores)); np.savez(CACHE/f"{fid}-{seed}-e.npz", **wrong)
    return sum(map(len, wrong.values()))
CACHE_SEEDS = (901, 902, 903)

def train(kind):
    """kind: control, mixed or errors. control and mixed draw identical crops, budgets and flips."""
    torch = _torch(); torch.manual_seed(16122026); rng = np.random.default_rng(16122026); pick = np.random.default_rng(5); t = time.time(); losses = []
    if kind == "errors":
        model = _build_model((16, 32, 64)); model.enc1[0] = torch.nn.Conv2d(3, 16, 3, padding=1); lr = .001
    else:
        source = torch.load(S.DIRECT, map_location="cpu", weights_only=True); model = _build_model(tuple(source["channels"]), architecture=source["architecture"]); model.load_state_dict(source["state_dict"]); lr = .0003
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001); bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([20.]))
    heat = lru_cache(maxsize=70)(lambda fid: make_target(frame(fid)[0].shape, frame(fid)[1]))
    for step in range(STEPS):
        X, Y = [], []
        for _ in range(4):
            fid = int(rng.choice(TRAIN)); raw, truth = frame(fid); h, w = raw.shape; seed = CACHE_SEEDS[int(rng.integers(3))]; level = int(rng.integers(3)); u = rng.random(2); jitter = rng.integers(-SIZE//4, SIZE//4+1, 2); base = int(rng.integers(2**31))
            if kind == "errors": pts = np.load(CACHE/f"{fid}-{seed}-e.npz")[str(level)]
            else: pts = truth
            if len(pts) and u[0] < .5: x, y = pts[int(u[1]*len(pts))]; left, top = int(np.clip(x-SIZE//2+jitter[0], 0, w-SIZE)), int(np.clip(y-SIZE//2+jitter[1], 0, h-SIZE))
            else: left, top = base % (w-SIZE+1), (base//1000) % (h-SIZE+1)
            box = np.s_[top:top+SIZE, left:left+SIZE]; stored = np.load(CACHE/f"{fid}-{seed}-m.npy", mmap_mode="r")
            if kind == "errors":
                m = np.array(stored[level][box]); k = LEVEL/raw.mean(); score = np.array(np.load(CACHE/f"{fid}-{seed}-s.npy", mmap_mode="r")[level][box], np.float32)
                chans = [look(raw[box], m, k), m.astype(np.float32), score]; target = make_target((h, w), pts, 3)[box]
            else:
                f = float(rng.choice([.2, .3, .4, .5, 1.])); adaptive = rng.random() < .5 and f in (.3, .4, .5)
                if kind == "mixed" and adaptive: m = np.array(stored[round(f*10)-2][box])
                else: m = S.generate_mask(raw.shape, f, base)[box]
                chans = [look(raw[box], m, LEVEL/raw.mean()), m.astype(np.float32)]; target = heat(fid)[box]
            turn, flip = int(pick.integers(4)), pick.random() < .5
            go = lambda a: (np.fliplr(np.rot90(a, turn)) if flip else np.rot90(a, turn)).copy()
            X.append(np.stack([go(c) for c in chans])); Y.append(go(target)[None])
        x, y = torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y)); opt.zero_grad(set_to_none=True); z = model(x); p = z.sigmoid()
        dice = 1-((2*(p*y).sum((1, 2, 3))+1)/(p.sum((1, 2, 3))+y.sum((1, 2, 3))+1)).mean(); loss = .5*bce(z, y)+.5*dice
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step(); losses.append(float(loss.detach()))
        if (step+1) % 200 == 0: print(kind, step+1, f"{np.mean(losses[-200:]):.4f} {time.time()-t:.0f}s", flush=True)
    meta = {"model_name": f"SmartEM-inspired follow-up: {kind}", "training_ids": TRAIN, "steps": STEPS, "learning_rate": lr, "threshold": .9, "brightness_level": LEVEL, "test_ids_used": []}
    arch = "unet_v1" if kind == "errors" else source["architecture"]; channels = [16, 32, 64] if kind == "errors" else list(source["channels"])
    torch.save({"architecture": arch, "channels": channels, "state_dict": model.state_dict(), "metadata": meta}, MODELS/f"{kind}.pt"); return kind

@lru_cache(maxsize=1)
def error_net():
    torch = _torch(); c = torch.load(MODELS/"errors.pt", map_location="cpu", weights_only=True); n = _build_model((16, 32, 64)); n.enc1[0] = torch.nn.Conv2d(3, 16, 3, padding=1); n.load_state_dict(c["state_dict"]); return n.eval()
def error_map(observed, m, scores):
    torch = _torch()
    with torch.inference_mode(): return error_net()(torch.from_numpy(np.stack([observed, m.astype(np.float32), scores.astype(np.float32)])[None])).sigmoid()[0, 0].numpy()

def evaluate_one(job):
    fid, seed, name = job; raw, truth = frame(fid); out = []; predict = lambda m, k: S.predict_scores(look(raw, m, k), m, DETECTORS[name], S.TTA)[0]
    def add(where, f, s): out.append({"frame": fid, "seed": seed, "detector": name, "where": where, "fraction": f, "peaks": S.extract_detections(s, .1, 6, 2000)})
    first = S.generate_mask(raw.shape, .2, seed); k = LEVEL/raw[first].mean(); preview = predict(first, k)
    for where in ("candidates", "errors"):
        m, s, rng = first, preview, np.random.default_rng([seed, fid, 99])
        for f in (.3, .4):
            m = S.next_mask(s if where == "candidates" else error_map(look(raw, m, k), m, s), m, round(m.size*f), POLICY, rng); assert int(m.sum()) == round(m.size*f); s = predict(m, k); add(where, f, s)
    m = S.generate_mask(raw.shape, .4, seed); add("random", .4, predict(m, LEVEL/raw[m].mean())); return out

def evaluate():
    import pandas as pd
    jobs = [(f, s, d) for f in DEV+PILOT+FINAL for s in S.SEEDS for d in DETECTORS]; R = []; t = time.time()
    with ProcessPoolExecutor(5) as pool:
        for i, r in enumerate(pool.map(evaluate_one, jobs), 1): R += r; print(i, len(jobs), f"{time.time()-t:.0f}s", flush=True) if i % 30 == 0 else None
    def count(r, th): q = S.calculate_metrics([p for p in r["peaks"] if p["score"] >= th], frame(r["frame"])[1], frame(r["frame"])[0].shape); return [q["true_positives"], q["false_positives"], q["false_negatives"]]
    F = lambda c: 2*c[..., 0]/(2*c[..., 0]+c[..., 1]+c[..., 2]); arms = sorted({(r["detector"], r["where"], r["fraction"]) for r in R}); thr, rows = {}, []
    for a in arms:
        g = [r for r in R if (r["detector"], r["where"], r["fraction"]) == a]; d = [r for r in g if r["frame"] in DEV]
        thr[a] = max(S.GRID, key=lambda th: float(F(np.sum([count(r, th) for r in d], 0).astype(float))))
        for r in g: tp, fp, fn = count(r, thr[a]); rows.append({"frame": r["frame"], "seed": r["seed"], "detector": a[0], "where": a[1], "fraction": a[2], "threshold": thr[a], "tp": tp, "fp": fp, "fn": fn})
    T = pd.DataFrame(rows); T.to_csv(S.ROOT/"results/follow-up/smartem-ideas-cases.csv", index=False); res = {}
    for label, ids in (("development_3", DEV), ("pilot_22", PILOT), ("final_18", FINAL)):
        D = np.random.default_rng(1282026).integers(0, len(ids), (5000, len(ids))); C = {k: g.groupby("frame")[["tp", "fp", "fn"]].sum().loc[ids].to_numpy(float) for k, g in T[T.frame.isin(ids)].groupby(["detector", "where", "fraction"])}
        def diff(a, b): d = F(C[a][D].sum(1))-F(C[b][D].sum(1)); return {"difference": float(F(C[a].sum(0))-F(C[b].sum(0))), "ci": np.quantile(d, [.025, .975]).tolist(), "better_on": int((F(C[a]) > F(C[b])).sum())}
        o = {" ".join(map(str, a)): {"f1": float(F(c.sum(0))), "precision": c.sum(0)[0]/c.sum(0)[:2].sum(), "recall": c.sum(0)[0]/(c.sum(0)[0]+c.sum(0)[2]), "worst_image_f1": float(F(c).min()), "threshold": thr[a]} for a, c in C.items()}
        o["differences"] = {f"{n} at {int(f*100)}%": diff((*a, f), (*b, f)) for f in (.3, .4) for n, a, b in (
            ("1. mixed minus control, candidates", ("mixed", "candidates"), ("control", "candidates")), ("2. errors minus candidates, mixed", ("mixed", "errors"), ("mixed", "candidates")),
            ("errors minus candidates, locked", ("locked", "errors"), ("locked", "candidates")), ("control minus locked, candidates", ("control", "candidates"), ("locked", "candidates")),
            ("mixed minus locked, candidates", ("mixed", "candidates"), ("locked", "candidates")), ("both ideas minus locked candidates", ("mixed", "errors"), ("locked", "candidates")))}
        o["differences"] |= {f"candidates minus random at 40%, {d}": diff((d, "candidates", .4), (d, "random", .4)) for d in DETECTORS}; res[label] = o
    (S.ROOT/"results/follow-up/smartem-ideas.json").write_text(json.dumps({"rule": __doc__, "results": res}, indent=2)); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True) if CACHE else None
    if sys.argv[1] == "cache":
        jobs = [(f, s) for f in TRAIN for s in CACHE_SEEDS]; t = time.time()
        with ProcessPoolExecutor(5) as pool:
            for i, n in enumerate(pool.map(cache_one, jobs), 1): print(i, len(jobs), n, f"{time.time()-t:.0f}s", flush=True) if i % 10 == 0 else None
    elif sys.argv[1] == "train":
        with ProcessPoolExecutor(3) as pool: print(list(pool.map(train, ("control", "mixed", "errors"))))
    else: evaluate()
