"""FOLLOW-UP ANALYSIS at 20% of pixels: FSHNet (the challenge's reference) rebuilds, then a detector looks.

Fixed before running:
 - FSHNet starts from the authors' weights and is retrained on our 64 training images only, time-boxed (default 75 min CPU).
   Target: the recorded image at FSHNet's 512 x 512 output size. Loss: their MSE + 0.01 total variation (their third term has
   no gradient). Checkpoint chosen by rebuild error on development images 27/28/31.
 - Detectors train on FSHNet rebuilds with the same parent, steps, optimiser, loss and patch recipe as our rebuild-first arm,
   in the same two input designs; the better on development is kept. They see only the 20% budget, which favours FSHNet.
 - Same masks as the other arms. Thresholds from development images. The 18 test images were already used once.
 - Compared: pooled F1 against direct and simple rebuild-first; 5,000 bootstrap draws over images.
  python accuracy/compare_fshnet.py rebuild | detector | evaluate | all
"""
import json, pickle, sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import study as S, fshnet_adapter as A
from explore_combination import keep, metric, peaks
from auditstem.science.learning import _build_model, make_target, predict_scores

OUT = S.ROOT/"var/accuracy/fshnet"; SPLIT = json.loads((S.ROOT/"accuracy/split-v2.json").read_text())
TRAIN, DEV = SPLIT["train_ids"], SPLIT["validation_ids"]; TEST = json.loads((S.OUT/"locked-plan.json").read_text())["image_ids"]
assert not set(TRAIN+DEV) & set(TEST)
def image(i): return S.read_image(S.DATA/"image"/f"{i}.png").astype(np.float32)/255
def observe(i, seed): v = image(i); m = S.generate_mask(v.shape, .2, seed); return v, np.where(m, v, 0).astype(np.float32), m

def inputs(v, m, seed):
    """Exactly the adapter's network inputs, plus the standardised 512 x 512 target."""
    o = v[m]; mean, std = o.mean(), o.std(); z = np.where(m, (v-mean)/std, 0)
    idx = np.random.default_rng(seed).permutation(np.flatnonzero(m)); fr = np.zeros((4, m.size))
    for k, part in enumerate(np.array_split(idx, 4)): fr[k, part] = z.flat[part]
    fr = fr.reshape(4, *m.shape); return fr.astype(np.float32), A.prior_input(fr).astype(np.float32)[None], (cv2.resize((v-mean)/std, (512, 512), interpolation=cv2.INTER_AREA))[None].astype(np.float32)

def rebuild(minutes=75):
    OUT.mkdir(parents=True, exist_ok=True); torch.manual_seed(1252026); rng = np.random.default_rng(1252026); net = A.network()
    devset = [tuple(torch.from_numpy(a)[None] for a in inputs(image(i), S.generate_mask((1024, 1024), .2, s), 0)) for i in DEV for s in S.SEEDS]
    def error():
        net.eval()
        with torch.inference_mode(): e = [float(((net(f, p)[1]-t)**2).mean()) for f, p, t in devset]
        net.train(); return float(np.mean(e))
    best = error(); log = [{"step": 0, "dev_mse": best}]; print("before retraining, dev error", best, flush=True); torch.save(net.state_dict(), OUT/"fshnet.pt")
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); images = {i: image(i) for i in TRAIN}; start = time.time(); step = 0
    while (gone := (time.time()-start)/60) < minutes:
        for g in opt.param_groups: g["lr"] = 1e-3*(1-gone/minutes)+2e-5
        batch = []
        for i in rng.choice(TRAIN, 4, replace=False):
            v = np.rot90(images[int(i)], int(rng.integers(4))); v = np.fliplr(v) if rng.random() < .5 else v; v = v.copy()
            batch.append(inputs(v, S.generate_mask(v.shape, .2, int(rng.integers(2**31))), int(rng.integers(2**31))))
        f, p, t = (torch.from_numpy(np.stack(b)) for b in zip(*batch)); out = net(f, p)[1]
        loss = ((out-t)**2).mean()+.01*(((out[..., 1:, :]-out[..., :-1, :])**2).mean()+((out[..., 1:]-out[..., :-1])**2).mean())
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 20 == 0:
            e = error(); log.append({"step": step, "minutes": gone, "train_loss": float(loss), "dev_mse": e}); print(log[-1], flush=True)
            if e < best: best = e; torch.save(net.state_dict(), OUT/"fshnet.pt")
    (OUT/"fshnet-training.json").write_text(json.dumps({"steps": step, "best_dev_mse": best, "log": log}, indent=2))

def load(): net = A.network(); net.load_state_dict(torch.load(OUT/"fshnet.pt", weights_only=True)); net.eval()
def scores(rec, m, variant, path): return predict_scores(rec, m if variant == "mask" else np.ones_like(m), path, S.TTA)[0]

def detector():
    load(); cache = []; t0 = time.time()
    for i in TRAIN:
        truth = S.load_annotations(S.DATA/"bbox"/f"{i}.txt", (1024, 1024)); heat = make_target((1024, 1024), truth)
        for s in range(4): _, o, m = observe(i, 5000+s); cache.append((A.reconstruct(o, m).astype(np.float32), m, truth, heat))
    print("rebuilt training images", round(time.time()-t0), "s", flush=True); result = {}
    parent = torch.load(S.ROOT/"var/checkpoints/improved/model.pt", map_location="cpu", weights_only=True); size = 128
    for variant in ("mask", "ones"):
        rng = np.random.default_rng(1252026); torch.manual_seed(1252026); arch = "unet_v1" if variant == "mask" else "normalized_unet_v2"
        model = _build_model(tuple(parent["channels"]), architecture=arch); state = model.state_dict()
        for n, v in parent["state_dict"].items():
            if state[n].shape == v.shape: state[n].copy_(v)
            else: state[n].zero_(); state[n][:, :2].copy_(v)
        model.load_state_dict(state); opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001); bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([20.])); options = []
        for epoch in range(1, 13):
            model.train()
            for _ in range(100):
                X, Y = [], []
                for _ in range(4):
                    rec, m, truth, heat = cache[int(rng.integers(len(cache)))]
                    if len(truth) and rng.random() < .5:
                        x, y = truth[int(rng.integers(len(truth)))]; left, top = (int(np.clip(c-64+rng.integers(-32, 33), 0, 1024-size)) for c in (x, y))
                    else: left, top = (int(rng.integers(1024-size+1)) for _ in range(2))
                    c = np.s_[top:top+size, left:left+size]; parts = [rec[c], np.ones((size, size)) if variant == "ones" else m[c], heat[c]]
                    k = int(rng.integers(4)); parts = [np.rot90(v, k) for v in parts]
                    if rng.random() < .5: parts = [np.fliplr(v) for v in parts]
                    X.append(np.stack(parts[:2]).astype(np.float32)); Y.append(parts[2][None].astype(np.float32).copy())
                x, y = torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y)); opt.zero_grad(set_to_none=True); lo = model(x); p = lo.sigmoid()
                dice = 1-((2*(p*y).sum((1, 2, 3))+1)/(p.sum((1, 2, 3))+y.sum((1, 2, 3))+1)).mean(); (.5*bce(lo, y)+.5*dice).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step()
            if epoch % 3 == 0:
                path = OUT/f"detector-{variant}-{epoch:02d}.pt"
                torch.save({"architecture": arch, "channels": list(parent["channels"]), "state_dict": model.state_dict(), "metadata": {"architecture_version": arch, "input_modes": ["fshnet"], "training_ids": TRAIN, "seed": 1252026}}, path)
                rows = cases(DEV, variant, path); b = tune(rows); options.append({"path": path.name, "variant": variant, **b}); print(options[-1], round(time.time()-t0), "s", flush=True)
        result[variant] = max(options, key=lambda o: o["f1"])
    best = max(result.values(), key=lambda o: o["f1"]); (OUT/"selected.json").write_text(json.dumps({"selected": best, "variants": result}, indent=2)); print("SELECTED", best)

def cases(ids, variant, path):
    rows = []
    for i in ids:
        for s in S.SEEDS:
            _, o, m = observe(i, s); rows.append({"frame": i, "seed": s, "shape": m.shape, "truth": S.load_annotations(S.DATA/"bbox"/f"{i}.txt", m.shape), "fshnet": peaks(scores(A.reconstruct(o, m).astype(np.float32), m, variant, path))})
    return rows
def tune(rows): return max(({"threshold": t, **S.pooled([metric(keep(r["fshnet"], t), r) for r in rows])} for t in S.GRID), key=lambda b: (b["f1"], b["precision"]))

def evaluate():
    load(); sel = json.loads((OUT/"selected.json").read_text())["selected"]; mine = cases(TEST, sel["variant"], OUT/sel["path"]); pickle.dump(mine, (OUT/"test-candidates.pkl").open("wb"))
    old = {(r["frame"], r["seed"]): r for r in pickle.load((S.ROOT/"var/accuracy/confidence-followup/candidates.pkl").open("rb")) if (r["sampling"], r["fraction"]) == ("random", .2)}
    pts = {(p["arm"], p["fraction"]): p["threshold"] for p in json.loads((S.OUT/"locked-plan.json").read_text())["operating_points"]}; C = {a: np.zeros((len(TEST), 3)) for a in ("direct", "simple rebuild", "fshnet")}
    for r in mine:
        o = old[r["frame"], r["seed"]]
        for a, ps in (("direct", keep(o["direct"], pts["direct", .2])), ("simple rebuild", keep(o["rebuild"], pts["reconstruction-mask", .2])), ("fshnet", keep(r["fshnet"], sel["threshold"]))):
            m = metric(ps, r); C[a][TEST.index(r["frame"])] += [m["true_positives"], m["false_positives"], m["false_negatives"]]
    draws = np.random.default_rng(1262026).integers(0, len(TEST), (5000, len(TEST))); F = lambda c: 2*c[..., 0]/(2*c[..., 0]+c[..., 1]+c[..., 2]); q = lambda v: [float(x) for x in np.quantile(v, [.025, .975])]; res = {}
    for a, c in C.items(): t = c.sum(0); res[a] = {"precision": t[0]/(t[0]+t[1]), "recall": t[0]/(t[0]+t[2]), "f1": float(F(t)), "f1_ci": q(F(c[draws].sum(1))), "f1_by_image": dict(zip(map(str, TEST), F(c).tolist()))}
    for a, b in (("direct", "fshnet"), ("simple rebuild", "fshnet")): res[f"{a} minus fshnet"] = {"f1": res[a]["f1"]-res[b]["f1"], "ci": q(F(C[a][draws].sum(1))-F(C[b][draws].sum(1)))}
    (OUT/"results.json").write_text(json.dumps({"status": "follow-up on already used images; 20% of pixels", "results": res}, indent=2))
    for k, v in res.items(): print(k, {x: y for x, y in v.items() if x != "f1_by_image"})

if __name__ == "__main__":
    for f in ((rebuild, detector, evaluate) if sys.argv[1] == "all" else (globals()[sys.argv[1]],)): f()
