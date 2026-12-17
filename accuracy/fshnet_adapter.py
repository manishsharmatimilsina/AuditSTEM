"""Run the challenge's reference reconstruction network (FSHNet, He et al., ICCV 2021) on our observed pixels.

Source: github.com/icthrm/Sparse-Sampling-Reconstruction, in var/external/fshnet. Only its network classes are used.
Its input is four sparse frames of one field (3/64 = 4.7% of pixels each). We split one set of observed pixels into
four disjoint frames, so a 20% budget gives 5% per frame and no extra measurements. Values are standardised with the
observed pixels only. The network returns a 512 x 512 image, enlarged here to 1024 x 1024.
"""
import functools
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]; SRC = ROOT/"var/external/fshnet"

@functools.lru_cache(1)
def network():
    import torch.nn as nn, torch.nn.functional as F
    from torch.nn import init
    text = (SRC/"STEM-Prior-Init.py").read_text(encoding="utf-8")
    code = text[text.index("class ResidualModule"):text.index("class Extract")]
    ns = dict(torch=torch, nn=nn, F=F, init=init, layer_num=5, block_size=8, model_flag=True); exec(compile(code, "fshnet", "exec"), ns)
    net = ns["EncoderDecoder"]()
    state = torch.load(SRC/"model/STEM_Z_Prior_Init_Block_8_lr_0.0001_interpolate_True_loG/net_params_200.pkl", map_location="cpu", weights_only=True)
    net.load_state_dict({k.split("recon.", 1)[1]: v for k, v in state.items() if "recon." in k}); return net.eval()

def prior_input(frames):
    """Their fft_filter_prior_input + averaging, vectorised (low-pass radius 150, magnitude, standardise)."""
    total = frames.sum(0); f = np.fft.fftshift(np.fft.fft2(total)); h, w = total.shape; y, x = np.ogrid[:h, :w]
    img = np.abs(np.fft.ifft2(np.fft.ifftshift(f*((y-h//2)**2+(x-w//2)**2 <= 150**2))))
    return (total+(img-img.mean())/img.std())/2

def reconstruct(observed, mask, seed=0):
    v = observed[mask]; mean, std = float(v.mean()), float(v.std()); z = np.where(mask, (observed-mean)/std, 0)
    idx = np.random.default_rng(seed).permutation(np.flatnonzero(mask)); frames = np.zeros((4, mask.size))
    for k, part in enumerate(np.array_split(idx, 4)): frames[k, part] = z.flat[part]
    frames = frames.reshape(4, *mask.shape)
    with torch.inference_mode():
        out = network()(torch.from_numpy(frames).float()[None], torch.from_numpy(prior_input(frames)).float()[None, None])[1][0, 0].numpy()
    return cv2.resize(out, mask.shape[::-1], interpolation=cv2.INTER_CUBIC)*std+mean
