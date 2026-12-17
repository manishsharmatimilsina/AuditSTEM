"""FOLLOW-UP from saved final-test results (no new detection runs):
1. F1 kept relative to scanning every pixel with the same direct detector, with paired image bootstrap intervals.
2. Consistency across the three random sampling patterns."""
import json
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]/"results"; c = pd.read_csv(R/"cases.csv"); c["arm"] = c.arm.str.split(":").str[0].replace({"reconstruction-mask": "simple rebuild"}); K = ["true_positives", "false_positives", "false_negatives"]
ids = sorted(c.frame.unique()); D = np.random.default_rng(1282026).integers(0, len(ids), (5000, len(ids))); F = lambda a: 2*a[..., 0]/(2*a[..., 0]+a[..., 1]+a[..., 2])
C = {k: g.groupby("frame")[K].sum().loc[ids].to_numpy(float) for k, g in c.groupby(["arm", "fraction"])}; full = C["direct", 1.]; rows = []
for (a, f), x in C.items():
    if f == 1: continue
    kept = F(x[D].sum(1))/F(full[D].sum(1)); g = c[(c.arm == a) & (c.fraction == f)]; s = F(g.groupby("seed")[K].sum().to_numpy(float)); w = F(g[K].to_numpy(float)); sd = pd.Series(w, index=g.frame).groupby(level=0).std()
    rows.append({"method": a, "pixels": f, "f1": F(x.sum(0)), "share_of_full_scan": F(x.sum(0))/F(full.sum(0)), "low": np.quantile(kept, .025), "high": np.quantile(kept, .975), "pattern_min": s.min(), "pattern_max": s.max(), "typical_image_sd": sd.median(), "worst_image_sd": sd.max()})
t = pd.DataFrame(rows); t.to_csv(R/"follow-up/reliability.csv", index=False); print(t.round(3).to_string())
