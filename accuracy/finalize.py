"""After confirmation: bundle the locked models for the app and draw the pitch chart."""
import hashlib, json, shutil, sys
from pathlib import Path
import torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/"var/accuracy/final-study"; B = ROOT/"bundled-models"
R = json.loads((OUT/"confirmation.json").read_text()); plan = R["plan"]; recon = plan["arms"][1]; adaptive = plan["arms"][2]
ops = {"direct": {}, "full": {}, "reconstruction": {}, "adaptive": {}}
for p in plan["operating_points"]:
    m = {"direct": "direct", recon: "reconstruction", adaptive: "adaptive"}[p["arm"]]
    ops[m][str(float(p["fraction"]))] = {"threshold": p["threshold"], "nms_radius": p["radius"]}
ops["full"]["1.0"] = ops["direct"]["1.0"]
def bundle(src, dst, **meta):
    c = torch.load(src, map_location="cpu", weights_only=True)
    c["metadata"].update({"operating_points": ops, "tta_rotations": [0,1,2,3], "threshold_selection": "development fields 27/28/31, locked before confirmation", "training_status": "locked_and_confirmed_on_18_reserved_images", **meta})
    torch.save(c, dst); return c["metadata"]
bundle(ROOT/"accuracy"/f"v2-{recon}"/"model.pt", B/"wse2-v2-reconstruction.pt", threshold=ops["reconstruction"]["0.4"]["threshold"])
meta = bundle(ROOT/"accuracy/v2-normalized/model.pt", B/"wse2-v2.pt", model_name="WSe2 sparse detector v2", threshold=ops["direct"]["0.4"]["threshold"],
              reconstruction_companion="wse2-v2-reconstruction.pt", supported_methods=["direct","reconstruction","adaptive","full"])
row = {(s["arm"], s["fraction"]): s for s in R["summary"]}; a = row[(adaptive, .4)]
if not (B/"pilot-metadata.json").exists(): shutil.copy(B/"metadata.json", B/"pilot-metadata.json")
(B/"metadata.json").write_text(json.dumps({"name": "WSe2 detector v2 - confirmed on 18 reserved images", "file": "wse2-v2.pt",
    "sha256": hashlib.sha256((B/"wse2-v2.pt").read_bytes()).hexdigest(),
    "companion_sha256": hashlib.sha256((B/"wse2-v2-reconstruction.pt").read_bytes()).hexdigest(),
    "metrics": {"precision": a["precision"], "recall": a["recall"], "f1": a["f1"], "mean_precision": a["precision"], "mean_recall": a["recall"], "mean_f1": a["f1"],
                "scope": "Adaptive sampling at 40% observed, 18 reserved images x 3 mask seeds, annotation-relative"},
    "config": {**meta, "recommended": True}}, indent=2))
fig, ax = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)
for arm, label, color, style in ((adaptive, "Adaptive sampling", "#087f8c", "o-"), ("direct", "Random pixels, direct detection", "#c2571a", "s-"), (recon, "Random pixels, reconstruct then detect", "#6b7280", "^--")):
    pts = sorted((s for s in R["summary"] if s["arm"] == arm and s["fraction"] < 1), key=lambda s: s["fraction"])
    x = [100*s["fraction"] for s in pts]; ax.fill_between(x, [s["f1_low"] for s in pts], [s["f1_high"] for s in pts], color=color, alpha=.13, lw=0)
    ax.plot(x, [s["f1"] for s in pts], style, color=color, label=label, lw=2, ms=6)
full = row[("direct", 1.)]["f1"]; ax.axhline(full, color="#111827", lw=1, ls=":"); ax.text(10, full-.012, f"All pixels: {full:.2f}", va="top", fontsize=10)
ax.set(xlabel="Pixels measured (%)", ylabel="Defect-finding accuracy (F1)", xlim=(8, 52), ylim=(0, 1.03), xticks=[10,20,30,40,50])
ax.spines[["top","right"]].set_visible(False); ax.grid(axis="y", alpha=.2); ax.legend(loc="lower right", frameon=False)
fig.suptitle("Accuracy versus pixels measured, 18 reserved WSe2 images", fontsize=13, x=.02, ha="left")
fig.savefig(ROOT/"pitch-chart.png", dpi=200); print("bundled; chart written")
