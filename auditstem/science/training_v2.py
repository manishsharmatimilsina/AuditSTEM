"""Direct-only normalized-feature training; confirmation fields stay unread."""
from __future__ import annotations

import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .engine import calculate_metrics, extract_detections, generate_mask, load_annotations, read_image
from .learning import _build_model, _torch, make_target


def calibrate_direct_checkpoint(data_root, checkpoint_path, image_ids=(27, 28, 31),
                                fractions=(0.2, 0.4, 1.0), seeds=(125, 126, 127)):
    """Budget-specific fixed-grid calibration on explicitly declared dev IDs."""
    from .learning import predict_scores
    root = Path(data_root)
    cache = []
    for frame_id in image_ids:
        image = read_image(root / "image" / f"{frame_id}.png")
        truth = load_annotations(root / "bbox" / f"{frame_id}.txt", image.shape)
        for fraction in fractions:
            for seed in seeds if fraction < 1 else seeds[:1]:
                mask = generate_mask(image.shape, fraction, seed)
                observed = np.where(mask, image.astype(np.float32) / 255, 0)
                scores, _ = predict_scores(observed, mask, checkpoint_path)
                peaks = extract_detections(scores, threshold=0.00001, radius=6, max_detections=10000)
                cache.append((int(frame_id), float(fraction), int(seed), peaks, truth, image.shape))
    grid = [.001, .005, .01, .025, .05, .1, .2, .3, .4, .5, .6, .7, .75, .8,
            .85, .9, .925, .95, .96, .97, .975, .98, .985, .99, .995, .999, .9999]
    summaries, details, thresholds = [], [], {}
    for fraction in fractions:
        cases = [c for c in cache if c[1] == fraction]
        candidates = []
        for threshold in grid:
            counts = np.zeros(3, dtype=np.float64)
            for frame_id, _, seed, peaks, truth, shape in cases:
                detections = [p for p in peaks if p["score"] >= threshold][:2000]
                m = calculate_metrics(detections, truth, shape)
                counts += [m["true_positives"], m["false_positives"], m["false_negatives"]]
            tp, fp, fn = counts
            p = float(tp / (tp + fp)) if tp + fp else 0.0
            r = float(tp / (tp + fn)) if tp + fn else 0.0
            f1 = float(2*tp / (2*tp+fp+fn)) if 2*tp+fp+fn else 0.0
            candidates.append({"fraction": float(fraction), "threshold": threshold,
                               "precision": p, "recall": r, "f1": f1,
                               "true_positives": int(tp), "false_positives": int(fp), "false_negatives": int(fn)})
        best = max(candidates, key=lambda row: (row["f1"], row["precision"]))
        summaries.append(best)
        details.extend(candidates)
        thresholds[str(float(fraction))] = best["threshold"]
    sparse = [s["f1"] for s in summaries if s["fraction"] < 1]
    return {"image_ids": list(image_ids), "seeds": list(seeds),
            "summaries": summaries, "thresholds_by_fraction": thresholds,
            "selection_metric": "mean_pooled_dev_F1_across_20_and_40_percent",
            "selection_score": float(np.mean(sparse)), "threshold_search": details,
            "scope": "development_only; no consumed baseline test or fresh confirmation image read"}


def train_normalized_model(data_root, split_path, initial_checkpoint_path, output_dir,
                           epochs=12, steps_per_epoch=100, batch_size=4, patch_size=128,
                           learning_rate=0.0003, seed=1252026, progress_callback=None):
    torch = _torch()
    root, directory = Path(data_root), Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    train_ids = split["train_ids"]
    dev_ids = split["validation_ids"]
    if set(dev_ids) != {27, 28, 31} or set(train_ids) & set(dev_ids):
        raise ValueError("Accuracy v2 training requires the frozen64-train/3-dev split.")
    if set(train_ids) & set(split.get("test_ids", [])):
        raise ValueError("Training and fresh confirmation IDs overlap.")
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = torch.load(initial_checkpoint_path, map_location="cpu", weights_only=True)
    channels = tuple(source["channels"])
    model = _build_model(channels, architecture="normalized_unet_v2")
    state = model.state_dict()
    for name, value in source["state_dict"].items():
        if name in state and state[name].shape == value.shape:
            state[name].copy_(value)
        elif name == "enc1.0.weight" and value.shape[1] == 2:
            state[name].zero_()
            state[name][:, :2].copy_(value)
    model.load_state_dict(state)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=0.0001)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([20.0], device=device))
    history, candidates = [], []
    start = time.perf_counter()
    source_hash = hashlib.sha256(Path(initial_checkpoint_path).read_bytes()).hexdigest()

    @lru_cache(maxsize=8)
    def frame(frame_id):
        image = read_image(root / "image" / f"{frame_id}.png")
        truth = load_annotations(root / "bbox" / f"{frame_id}.txt", image.shape)
        return image.astype(np.float32)/255, truth, make_target(image.shape, truth)

    def notify(row):
        if progress_callback:
            progress_callback(row)

    def snapshot(path, epoch):
        metadata = {
            "model_name": "Mask-normalized direct U-Net v2",
            "architecture_version": "normalized_unet_v2", "training_status": "development_candidate",
            "threshold": .9, "threshold_selection": "not_yet_calibrated_for_this_snapshot",
            "input_modes": ["masked", "full"], "ignores_unobserved_intensity_values": True,
            "training_ids": list(train_ids), "validation_ids_used": list(dev_ids), "test_ids_used": [],
            "confirmation_ids_used": [], "consumed_baseline_test_ids_used": [],
            "epochs": epoch, "steps_per_epoch": int(steps_per_epoch), "batch_size": int(batch_size),
            "patch_size": int(patch_size), "learning_rate": float(learning_rate), "seed": int(seed),
            "sampling_fractions": [.2, .4, 1.], "score_semantics": "uncalibrated sigmoid scores",
            "source_checkpoint_sha256": source_hash, "dataset_revision": split.get("dataset_revision"),
            "grouping_limitation": "Numbered image split; acquisition/session/specimen groups unresolved",
            "feature_channels": ["observed_intensity", "mask", "local_mean_sigma1", "local_mean_sigma3", "local_std_sigma3", "local_support_sigma1"],
        }
        torch.save({"architecture": "normalized_unet_v2", "channels": list(channels),
                    "state_dict": {k: v.detach().cpu() for k,v in model.state_dict().items()},
                    "metadata": metadata}, path)

    # Save an initialized candidate so exact backward-compatibility can be checked.
    snapshot(directory / "initialized.pt", 0)
    for epoch in range(int(epochs)):
        model.train()
        losses = []
        for step in range(int(steps_per_epoch)):
            inputs, targets = [], []
            for _ in range(int(batch_size)):
                image, truth, target = frame(int(rng.choice(train_ids)))
                height, width = image.shape
                size = min(int(patch_size), height, width)
                if len(truth) and rng.random() < .5:
                    x,y = truth[int(rng.integers(len(truth)))]
                    left = int(np.clip(x-size//2+rng.integers(-size//4,size//4+1),0,width-size))
                    top = int(np.clip(y-size//2+rng.integers(-size//4,size//4+1),0,height-size))
                else:
                    left,top = int(rng.integers(width-size+1)),int(rng.integers(height-size+1))
                fraction = float(rng.choice([.2,.4,1.]))
                mask = generate_mask(image.shape,fraction,int(rng.integers(2**31)))[top:top+size,left:left+size]
                observed = np.where(mask,image[top:top+size,left:left+size],0)
                heatmap = target[top:top+size,left:left+size].copy()
                k = int(rng.integers(4))
                observed,mask,heatmap = [np.rot90(a,k).copy() for a in (observed,mask,heatmap)]
                if rng.random()<.5:
                    observed,mask,heatmap = [np.fliplr(a).copy() for a in (observed,mask,heatmap)]
                inputs.append(np.stack((observed,mask.astype(np.float32))))
                targets.append(heatmap[None])
            x = torch.from_numpy(np.stack(inputs)).to(device)
            y = torch.from_numpy(np.stack(targets)).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            probability = logits.sigmoid()
            intersection = (probability*y).sum(dim=(1,2,3))
            dice = 1-((2*intersection+1)/(probability.sum(dim=(1,2,3))+y.sum(dim=(1,2,3))+1)).mean()
            loss = .5*bce(logits,y)+.5*dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if (step+1)%10==0 or step==0:
                notify({"phase":"training_v2","epoch":epoch+1,"epochs":int(epochs),
                        "step":step+1,"steps_per_epoch":int(steps_per_epoch),"loss":losses[-1]})
        history.append({"epoch":epoch+1,"mean_loss":float(np.mean(losses))})
        (directory/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        if (epoch+1)%3==0 or epoch+1==int(epochs):
            path = directory/f'epoch-{epoch+1:03d}.pt'
            snapshot(path,epoch+1)
            calibration = calibrate_direct_checkpoint(root,path,dev_ids)
            saved = torch.load(path,map_location='cpu',weights_only=True)
            saved['metadata'].update({"thresholds_by_fraction":calibration['thresholds_by_fraction'],
                "threshold":calibration['thresholds_by_fraction']['0.4'],
                "threshold_selection":"budget_specific_dev_F1_on_declared3frames3seeds",
                "validation_summary":calibration['summaries'],"dev_selection_score":calibration['selection_score']})
            torch.save(saved,path)
            record={"epoch":epoch+1,"checkpoint_path":str(path.resolve()),"calibration":calibration}
            candidates.append(record)
            (directory/f'dev-epoch-{epoch+1:03d}.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
            notify({"phase":"dev_calibration","epoch":epoch+1,"selection_score":calibration['selection_score'],
                    "summary":calibration['summaries']})
    best=max(candidates,key=lambda c:c['calibration']['selection_score'])
    selected=torch.load(best['checkpoint_path'],map_location='cpu',weights_only=True)
    selected['metadata'].update({"training_status":"selected_on_development_only",
                                  "training_seconds":time.perf_counter()-start})
    output=directory/'model.pt'
    torch.save(selected,output)
    result={"checkpoint_path":str(output.resolve()),"checkpoint_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
            "metadata":selected['metadata'],"history":history,"selected_epoch":best['epoch'],
            "calibration":best['calibration'],"candidates":candidates}
    (directory/'training-result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    notify({"phase":"complete","selected_epoch":best['epoch'],"checkpoint_path":str(output.resolve())})
    return result
