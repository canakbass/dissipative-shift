"""A few ImageNet validation images under the matched fog pairs, for a figure only (oct27/PLAN.md).

No model, no result: writes the clean images, the drift and diffusion members at each matched v, and the
drift member mapped back by L_t^{-1}(x - c_t), as float16 arrays in one npz. Same fog code and
preprocessing as imnet_fog.py.
"""
import math
import os

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2 as T

FOG = {"drift": dict(a=1.0, sigma=0.05), "diffuse": dict(a=0.05, sigma=0.2)}
A = 1.0
V_SHOW = [0.005, 0.021, 0.042, 0.089]
CLASSES = [1, 207, 409, 817]          # goldfish, golden retriever, analog clock, sports car (fixed, not chosen by result)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(os.path.dirname(__file__), "smoke_out")
SMOKE = os.environ.get("SMOKE") == "1"


def fog_t_for_v(fam, v):
    a, s = FOG[fam]["a"], FOG[fam]["sigma"]
    return math.log(1 + 2 * a * v / s ** 2) / (2 * a)


def find_root():
    for d, subdirs, _ in os.walk("/kaggle/input"):
        if len([s for s in subdirs if s.isdigit()]) >= 1000:
            return d
    raise FileNotFoundError("no folder with 1000 class subfolders under /kaggle/input")


def load():
    if SMOKE:
        return torch.rand(len(CLASSES), 3, 224, 224)
    root = find_root()
    tf = T.Compose([T.Resize(256, antialias=True), T.CenterCrop(224), T.PILToTensor()])
    imgs = []
    for c in CLASSES:
        d = os.path.join(root, f"{c:05d}")
        f = sorted(os.listdir(d))[0]
        with Image.open(os.path.join(d, f)) as im:
            imgs.append(tf(im.convert("RGB")).float() / 255.0)
    return torch.stack(imgs)


def main():
    os.makedirs(OUT, exist_ok=True)
    x0 = load()
    gen = torch.Generator().manual_seed(0)
    out = {"clean": x0.numpy().astype(np.float16), "classes": np.array(CLASSES), "v": np.array(V_SHOW)}
    for v in V_SHOW:
        noise = torch.randn(x0.shape, generator=gen)       # one draw shared by both members, for the picture
        for fam in ("drift", "diffuse"):
            a, s = FOG[fam]["a"], FOG[fam]["sigma"]
            t = fog_t_for_v(fam, v)
            beta = math.exp(-a * t)
            std = math.sqrt(s ** 2 / (2 * a) * (1 - beta ** 2))
            x = A + (x0 - A) * beta + std * noise
            out[f"{fam}_v{v}"] = x.numpy().astype(np.float16)
            out[f"{fam}_v{v}_inv"] = (A + (x - A) / beta).numpy().astype(np.float16)
    np.savez_compressed(os.path.join(OUT, "imnet_examples.npz"), **out)
    print("wrote", sorted(out), flush=True)


if __name__ == "__main__":
    main()
