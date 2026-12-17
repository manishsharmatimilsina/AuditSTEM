"""Development-only cache combination and portable inference calibration.

Uses only the declared three development fields. Cached probability averaging
requests no extra measurements and performs no neural forward passes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .learning import _torch, create_probability_ensemble

DEV_IDS = (27, 28, 31)
SEEDS = (125, 126, 127)
FRACTIONS = (.2, .4, .5, 1.)


def apply_development_calibration(source_checkpoint, selected_settings, output_path,
                                  variant="rotation_tta", label=None, objective="max_f1"):
    """Attach frozen dev operating points without changing any model weight."""
    torch = _torch()
    source = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
    settings = json.loads(Path(selected_settings).read_text(encoding="utf-8"))
    selected = [item for item in settings["settings"] if item["variant"] == variant]
    if not selected:
        raise ValueError("No requested variant in development calibration.")
    points, thresholds, radii, summaries = {}, {}, {}, []
    for item in selected:
        row = item.get(objective)
        if row is None:
            raise ValueError(f"Development objective {objective} is unattainable at {item['fraction']}.")
        method, key = item["method"], str(float(item["fraction"]))
        points.setdefault(method, {})[key] = {"threshold": row["threshold"], "nms_radius": row["nms_radius"]}
        thresholds[key], radii[key] = row["threshold"], row["nms_radius"]
        summaries.append({"fraction": float(item["fraction"]), "method": method, **row})
    if "1.0" in thresholds:
        points.setdefault("full", {})["1.0"] = {"threshold": thresholds["1.0"], "nms_radius": radii["1.0"]}
    meta = source["metadata"]
    meta.update({"model_name": label or meta.get("model_name", "Calibrated direct detector"),
        "tta_rotations": [0, 1, 2, 3] if variant == "rotation_tta" else [0],
        "thresholds_by_fraction": thresholds, "nms_radius_by_fraction": radii,
        "operating_points": points, "threshold": thresholds.get("0.4", next(iter(thresholds.values()))),
        "nms_radius": radii.get("0.4", next(iter(radii.values()))),
        "threshold_selection": f"development_{objective}_budget_specific_threshold_and_NMS",
        "postprocessing_calibration": {"image_ids": list(DEV_IDS), "seeds": list(SEEDS),
            "scope": "development_only_not_independent_confirmation", "variant": variant,
            "objective": objective, "settings": summaries},
        "validation_summary": summaries, "validation_ids_used": list(DEV_IDS),
        "confirmation_ids_used": [], "test_ids_used": [],
        "uncalibrated_source_sha256": hashlib.sha256(Path(source_checkpoint).read_bytes()).hexdigest()})
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(source, path)
    primary = [row["f1"] for row in summaries if row["fraction"] in (.2, .4)]
    return {"checkpoint_path": str(path.resolve()),
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "selection_score_20_40": float(np.mean(primary)) if primary else None,
            "summaries": summaries}


def combine_development_caches(v2_cache, specialist_cache, output_dir):
    v2_cache, specialist_cache, output_dir = map(Path, (v2_cache, specialist_cache, output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    v2_checkpoint = v2_cache / "evaluated-model.pt"
    specialist_checkpoint = specialist_cache / "evaluated-model.pt"
    bundle = create_probability_ensemble([v2_checkpoint, specialist_checkpoint],
                 output_dir / "uncalibrated-model.pt", tta_rotations=(0,1,2,3),
                 metadata={"model_name": "Equal-weight normalized and sparse-specialist direct ensemble",
                           "validation_ids_used": list(DEV_IDS), "confirmation_ids_used": []})
    v2_manifest = json.loads((v2_cache / "manifest.json").read_text(encoding="utf-8"))
    specialist_manifest = json.loads((specialist_cache / "manifest.json").read_text(encoding="utf-8"))
    source_hashes = [v2_manifest["checkpoint_sha256"], specialist_manifest["checkpoint_sha256"]]
    for source, expected in zip((v2_checkpoint, specialist_checkpoint), source_hashes):
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Development cache checkpoint hash mismatch.")
    provenance = []
    for frame_id in DEV_IDS:
        for fraction in FRACTIONS:
            for seed in SEEDS:
                suffix = f"_fraction-{fraction:.2f}"
                v2_path = v2_cache / f"frame-{frame_id}_direct_seed-{seed}{suffix}.npz"
                if fraction == .4:
                    specialist_dir = specialist_cache
                    specialist_suffix = ""
                elif fraction == .5:
                    specialist_dir = specialist_cache / "half-budget"
                    specialist_suffix = ""
                else:
                    specialist_dir = specialist_cache / "additional-budgets"
                    specialist_suffix = suffix
                specialist_path = specialist_dir / f"frame-{frame_id}_direct_seed-{seed}{specialist_suffix}.npz"
                specialist_scope = json.loads((specialist_dir / "manifest.json").read_text(encoding="utf-8"))
                if specialist_scope["checkpoint_sha256"] != source_hashes[1]:
                    raise ValueError("Specialist budget cache was produced by different weights.")
                with np.load(v2_path, allow_pickle=False) as left, np.load(specialist_path, allow_pickle=False) as right:
                    for data in (left,right):
                        if int(data["frame_id"]) != frame_id or int(data["seed"]) != seed or not np.isclose(float(data["fraction"]), fraction):
                            raise ValueError("Cache field/seed/budget provenance mismatch.")
                    if left["scores"].shape != right["scores"].shape or not np.array_equal(left["mask"],right["mask"]):
                        raise ValueError("Ensemble branches received unequal observed pixels.")
                    score = (left["scores"].astype(np.float32) + right["scores"].astype(np.float32)) / np.float32(2)
                    mask = left["mask"].copy()
                target = cache_dir / v2_path.name
                np.savez_compressed(target,scores=score,mask=mask,frame_id=frame_id,seed=seed,fraction=fraction)
                provenance.append({"frame_id":frame_id,"seed":seed,"fraction":fraction,
                    "v2_cache":str(v2_path.resolve()),"specialist_cache":str(specialist_path.resolve()),
                    "v2_cache_sha256":hashlib.sha256(v2_path.read_bytes()).hexdigest(),
                    "specialist_cache_sha256":hashlib.sha256(specialist_path.read_bytes()).hexdigest(),
                    "combined_cache_sha256":hashlib.sha256(target.read_bytes()).hexdigest()})
    manifest = {"checkpoint_sha256":hashlib.sha256(Path(bundle).read_bytes()).hexdigest(),
        "source_checkpoint_sha256":source_hashes,"fractions":list(FRACTIONS),"methods":["direct"],
        "frame_ids":list(DEV_IDS),"seeds":list(SEEDS),"scope":"development_only_three_fields",
        "ensemble_weights":[.5,.5],"rotations_degrees":[0,90,180,270],
        "member_forward_count_per_full_field":8,"additional_model_forwards":0,
        "combination":"arithmetic mean of same-mask four-rotation averaged probability maps",
        "observations_equal_verified":True,"confirmation_images_read":[]}
    (cache_dir/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    (output_dir/"cache-provenance.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    return bundle,cache_dir,manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-cache",type=Path,required=True)
    parser.add_argument("--specialist-cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    bundle,cache,manifest=combine_development_caches(args.v2_cache,args.specialist_cache,args.output)
    from accuracy.tta_diagnostics import calibrate_cached
    output=args.output/"calibration";output.mkdir(exist_ok=True)
    calibration_args=SimpleNamespace(cached_scores=cache,output=output,methods=["direct"],
        fractions=list(FRACTIONS),radii=[6,8,10],label="Equal-weight direct ensemble: two models")
    grid=tuple(np.arange(.1,.85,.05))+tuple(np.arange(.85,.99501,.0025))+(.9975,.999)
    thresholds=sorted({round(float(value),8) for value in grid})
    manifest.update({"thresholds":thresholds,"matching_tolerance_pixels":4,
        "forward_count_per_tta":8,"new_measurements_from_tta":0,"nms_radii":[6,8,10]})
    calibrate_cached(calibration_args,manifest,thresholds)
    settings_path=output/"selected-settings.json"
    selected=apply_development_calibration(bundle,settings_path,args.output/"calibrated-model.pt",
        label="Two-model direct ensemble with four-rotation averaging")
    selected["cache_provenance_verified"]=True
    selected["confirmation_images_read"]=[]
    (args.output/"selected-candidate.json").write_text(json.dumps(selected,indent=2),encoding="utf-8")
    # Correct the generic plot caption: this ensemble uses four views per member.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import csv
    with (output/'aggregated.csv').open(newline='',encoding='utf-8') as handle:
        rows=list(csv.DictReader(handle))
    fig,axes=plt.subplots(1,4,figsize=(18,4.5),constrained_layout=True)
    for ax,fraction in zip(axes,FRACTIONS):
        for radius in (6,8,10):
            group=[r for r in rows if np.isclose(float(r['fraction']),fraction) and int(r['nms_radius'])==radius]
            group.sort(key=lambda r:float(r['threshold']))
            ax.plot([float(r['recall']) for r in group],[float(r['precision']) for r in group],label=f'NMS{radius}')
        ax.axhline(.9,color='gray',linewidth=.7)
        ax.set(title=f'{fraction:.0%} observed',xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1.01))
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Equal-weight direct ensemble: development fields27/28/31 only')
    fig.supxlabel('Eight member forwards: four orientations per model. Same observed pixels; no fresh confirmation accessed.',fontsize=9)
    fig.savefig(output/'precision-recall.png',dpi=160);plt.close(fig)
    print(json.dumps(selected,indent=2))


if __name__=="__main__":
    main()
