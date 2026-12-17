"""Processing time per 1024 x 1024 image, one job at a time, on development image 28 (accuracy is not scored).
Adaptive times include the first look at the 20% preview. Run with nothing else busy:  python accuracy/measure_time.py"""
import json, platform, time
import numpy as np, torch
import study as S

values = S.read_image(S.DATA/"image/28.png").astype(np.float32)/255
policy = S.POLICIES["strongest-r10-e25"]; sparse = lambda m: np.where(m, values, 0).astype(np.float32)
def uniform(arm, f): m = S.generate_mask(values.shape, f, 125); S.extract_detections(S.scores_for(arm, sparse(m), m), .1, 8, 2000)
def adaptive(last):
    m = S.generate_mask(values.shape, .2, 125); rng = np.random.default_rng(125); s = S.scores_for("direct", sparse(m), m)
    for f in [x for x in S.ADAPTIVE if x <= last]: m = S.next_mask(s, m, round(m.size*f), policy, rng); s = S.scores_for("direct", sparse(m), m)
    S.extract_detections(s, .1, 8, 2000)
jobs = {"direct, 50%": lambda: uniform("direct", .5), "rebuild first, 50%": lambda: uniform("reconstruction-mask", .5),
        **{f"adaptive, {int(f*100)}%": (lambda f=f: adaptive(f)) for f in S.ADAPTIVE}}
jobs["direct, 50%"](); out = {}
for name, job in jobs.items():
    t = []
    for _ in range(5): a = time.perf_counter(); job(); t.append(time.perf_counter()-a)
    out[name] = {"median_seconds": float(np.median(t)), "min": min(t), "max": max(t)}; print(name, out[name], flush=True)
path = S.ROOT/"results/follow-up/timing.json"
path.write_text(json.dumps({"processor": platform.processor(), "torch_threads": torch.get_num_threads(), "repeats": 5, "seconds_per_image": out}, indent=2))
