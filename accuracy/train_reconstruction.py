"""Reconstruction-first detector trained with the same effort as direct v2.

Same 64 training images, parent checkpoint, optimizer, loss, seed, patch recipe,
1,200 steps, snapshot schedule and development selection as training_v2. Only the
detector input differs: nearest-neighbour fill plus smoothing of the same
observed pixels. Two input designs are trained; the better one on development
fields represents the reconstruction arm.

  mask : v1 U-Net, channels (reconstruction, original mask)
  ones : normalized v2 U-Net treating the reconstruction as a complete image
"""
import argparse, hashlib, json, sys, time
from functools import lru_cache
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from auditstem.science.engine import (calculate_metrics, extract_detections, generate_mask,
    interpolate_observations, load_annotations, read_image)
from auditstem.science.learning import _build_model, _torch, make_target, predict_scores

DATA = ROOT/"data-quality-audit/physics-evidence/wse2-full"
GRID = [.001,.005,.01,.025,.05,.1,.2,.3,.4,.5,.6,.7,.75,.8,.85,.9,.925,.95,.96,.97,.975,.98,.985,.99,.995,.999,.9999]
HALO = 24

def calibrate(path, variant, dev):
    cases = []
    for fid in dev:
        image = read_image(DATA/"image"/f"{fid}.png"); truth = load_annotations(DATA/"bbox"/f"{fid}.txt", image.shape)
        for f in (.2, .4, 1.):
            for seed in ((125,126,127) if f < 1 else (125,)):
                mask = generate_mask(image.shape, f, seed)
                rec = interpolate_observations(np.where(mask, image.astype(np.float32)/255, 0).astype(np.float32), mask)
                scores, _ = predict_scores(rec, mask if variant == "mask" else np.ones_like(mask), path, tta_rotations=[0])
                cases.append((f, extract_detections(scores, .00001, 6, 10000), truth, image.shape))
    best = []
    for f in (.2, .4, 1.):
        rows = []
        for t in GRID:
            c = np.zeros(3)
            for g, peaks, truth, shape in cases:
                if g == f:
                    m = calculate_metrics([p for p in peaks if p["score"] >= t][:2000], truth, shape)
                    c += [m["true_positives"], m["false_positives"], m["false_negatives"]]
            tp, fp, fn = c
            rows.append({"fraction": f, "threshold": t, "precision": tp/max(1,tp+fp), "recall": tp/(tp+fn), "f1": 2*tp/(2*tp+fp+fn)})
        best.append(max(rows, key=lambda r: (r["f1"], r["precision"])))
    return {"summaries": best, "selection_score": float(np.mean([b["f1"] for b in best if b["fraction"] < 1]))}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("variant", choices=("mask","ones")); a = ap.parse_args()
    out = ROOT/"accuracy"/f"v2-reconstruction-{a.variant}"; out.mkdir(parents=True, exist_ok=False)
    torch = _torch(); split = json.loads((ROOT/"accuracy/split-v2.json").read_text())
    train, dev = split["train_ids"], split["validation_ids"]
    assert not (set(train)|set(dev)) & set(split["test_ids"])
    rng = np.random.default_rng(1252026); torch.manual_seed(1252026)
    parent = ROOT/"var/checkpoints/improved/model.pt"
    source = torch.load(parent, map_location="cpu", weights_only=True); channels = tuple(source["channels"])
    arch = "unet_v1" if a.variant == "mask" else "normalized_unet_v2"
    model = _build_model(channels, architecture=arch); state = model.state_dict()
    for name, value in source["state_dict"].items():
        if state[name].shape == value.shape: state[name].copy_(value)
        else: state[name].zero_(); state[name][:, :2].copy_(value)
    model.load_state_dict(state)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([20.]))
    @lru_cache(maxsize=64)
    def frame(fid):
        image = read_image(DATA/"image"/f"{fid}.png"); truth = load_annotations(DATA/"bbox"/f"{fid}.txt", image.shape)
        return image.astype(np.float32)/255, truth, make_target(image.shape, truth)
    start = time.time(); records = []; size = 128
    for epoch in range(1, 13):
        model.train(); losses = []
        for _ in range(100):
            X, Y = [], []
            for _ in range(4):
                image, truth, target = frame(int(rng.choice(train))); h, w = image.shape
                if len(truth) and rng.random() < .5:
                    x, y = truth[int(rng.integers(len(truth)))]
                    left = int(np.clip(x-size//2+rng.integers(-size//4,size//4+1),0,w-size)); top = int(np.clip(y-size//2+rng.integers(-size//4,size//4+1),0,h-size))
                else: left, top = int(rng.integers(w-size+1)), int(rng.integers(h-size+1))
                f = float(rng.choice([.2,.4,1.])); full = generate_mask(image.shape, f, int(rng.integers(2**31)))
                # Halo makes the crop's reconstruction match a full-field reconstruction.
                y0, x0 = max(0, top-HALO), max(0, left-HALO); region = np.s_[y0:top+size+HALO, x0:left+size+HALO]
                m = full[region]; rec = interpolate_observations(np.where(m, image[region], 0), m)
                crop = np.s_[top-y0:top-y0+size, left-x0:left-x0+size]; rec, m = rec[crop], m[crop]
                heat = target[top:top+size, left:left+size]
                if a.variant == "ones": m = np.ones_like(m)
                k = int(rng.integers(4)); rec, m, heat = [np.rot90(v, k).copy() for v in (rec, m, heat)]
                if rng.random() < .5: rec, m, heat = [np.fliplr(v).copy() for v in (rec, m, heat)]
                X.append(np.stack((rec, m.astype(np.float32)))); Y.append(heat[None])
            x, y = torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y))
            opt.zero_grad(set_to_none=True); logits = model(x); p = logits.sigmoid()
            dice = 1-((2*(p*y).sum((1,2,3))+1)/(p.sum((1,2,3))+y.sum((1,2,3))+1)).mean()
            loss = .5*bce(logits, y)+.5*dice; loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step(); losses.append(float(loss.detach()))
        print(f"epoch {epoch} loss {np.mean(losses):.4f} {time.time()-start:.0f}s", flush=True)
        if epoch % 3 == 0:
            path = out/f"epoch-{epoch:03d}.pt"
            torch.save({"architecture": arch, "channels": list(channels), "state_dict": model.state_dict(),
                "metadata": {"model_name": f"Reconstruction-trained detector ({a.variant})", "architecture_version": arch,
                  "threshold": .9, "reconstruction_mask_mode": a.variant, "input_modes": ["interpolated"],
                  "training_ids": train, "validation_ids_used": dev, "test_ids_used": [], "epochs": epoch,
                  "steps_per_epoch": 100, "batch_size": 4, "patch_size": 128, "learning_rate": .0003, "seed": 1252026,
                  "sampling_fractions": [.2,.4,1.], "score_semantics": "uncalibrated sigmoid scores",
                  "source_checkpoint_sha256": hashlib.sha256(parent.read_bytes()).hexdigest()}}, path)
            cal = calibrate(path, a.variant, dev); records.append({"epoch": epoch, "path": path.name, **cal})
            print(json.dumps(records[-1]), flush=True)
            (out/"development.json").write_text(json.dumps(records, indent=2))
    best = max(records, key=lambda r: r["selection_score"])
    (out/"model.pt").write_bytes((out/best["path"]).read_bytes())
    (out/"selected.json").write_text(json.dumps({**best, "training_seconds": time.time()-start}, indent=2))
    print("SELECTED", best["epoch"], best["selection_score"], flush=True)
main()
