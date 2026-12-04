"""Many pretrained ImageNet models on information-matched corruptions (dec4/RULES.md). Inference only.

Every model sees the same 10,000 ImageNet validation images (10 per class, seed 0, as in the paper) and the
same corruption draws:
  clean
  fogf_{drift,diffuse}_v*        the paper's matched fog pairs: float32, unclipped, white haze point A = 1
  fog8_{drift,diffuse}_v*        the same pairs with a grey haze point A = 0.5, clipped to [0,1] and stored in 8 bits
  fog8_{drift,diffuse}_inv_v*    the stored 8-bit image mapped back by the known map (a fixed classifier of stored data)
  contrast_s*                    ImageNet-C contrast, official function and JPEG quality, severities 1 to 5
  contrast_inv_s*                the stored image with the known contrast change undone around its own mean
Output per model: one row per condition (jsonl) and the packed per-image correctness (npz).
The parent prepares the images; one worker per GPU evaluates its share of the models.
"""
import glob
import io
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MODELS = []                                 # set by dec4/build_kernels.py
TIMM = "timm==1.0.31"
SMOKE = os.environ.get("SMOKE") == "1"      # local CPU smoke test: random weights, fake images
FOG = {"drift": dict(a=1.0, sigma=0.05), "diffuse": dict(a=0.05, sigma=0.2)}
V_GRID = [0.0025, 0.005, 0.01, 0.021, 0.042, 0.089]
CONTRAST = [0.4, 0.3, 0.2, 0.1, 0.05]       # ImageNet-C, severities 1 to 5
PER_CLASS, BATCH = 10, 200
TIME_LIMIT = 10.5 * 3600
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_out")
TMP = "/kaggle/tmp" if os.path.isdir("/kaggle/working") else os.path.join(OUT, "tmp")
T0 = float(os.environ.get("BENCH_T0", time.time()))


# ---------------------------------------------------------------- images (parent)
def find_root():
    for d, subdirs, _ in os.walk("/kaggle/input"):
        if len([s for s in subdirs if s.isdigit()]) >= 1000:
            return d
    raise FileNotFoundError("no folder with 1000 class subfolders under /kaggle/input")


def prepare():
    from PIL import Image
    from torchvision.transforms import v2 as T
    os.makedirs(TMP, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    if SMOKE:
        imgs = np.random.default_rng(0).integers(0, 256, (8, 224, 224, 3), dtype=np.uint8)
        labels = np.arange(8)
    else:
        root = find_root()
        rng, files, labels = np.random.default_rng(0), [], []
        for c in sorted(s for s in os.listdir(root) if s.isdigit()):
            fs = sorted(glob.glob(os.path.join(root, c, "*")))
            files += [fs[i] for i in sorted(rng.choice(len(fs), PER_CLASS, replace=False))]
            labels += [int(c)] * PER_CLASS
        tf = T.Compose([T.Resize(256, antialias=True), T.CenterCrop(224)])

        def one(f):
            with Image.open(f) as im:
                return np.asarray(tf(im.convert("RGB")))
        with ThreadPoolExecutor(8) as ex:
            imgs = np.stack(list(ex.map(one, files)))
        labels = np.array(labels)
        perm = np.random.default_rng(0).permutation(len(imgs))     # mixes the classes within a batch
        imgs, labels = imgs[perm], labels[perm]
    np.save(f"{TMP}/clean.npy", imgs)
    np.save(f"{TMP}/labels.npy", labels)

    def contrast(i, c):                      # ImageNet-C's function on the 224 crop, stored as JPEG quality 85
        x = imgs[i] / 255.0
        m = x.mean((0, 1), keepdims=True)
        buf = io.BytesIO()
        Image.fromarray(np.uint8(np.clip((x - m) * c + m, 0, 1) * 255)).save(buf, "JPEG", quality=85, optimize=True)
        return np.asarray(Image.open(buf).convert("RGB"))
    for s, c in enumerate(CONTRAST, 1):
        with ThreadPoolExecutor(8) as ex:
            np.save(f"{TMP}/contrast_s{s}.npy", np.stack(list(ex.map(lambda i: contrast(i, c), range(len(imgs))))))
    print(f"images ready: {imgs.shape} ({time.time()-T0:.0f}s)", flush=True)


# ---------------------------------------------------------------- one worker per GPU
def conditions():
    """(name, kind, arguments) in a fixed order."""
    yield "clean", "stored", dict(file="clean")
    for v in V_GRID:
        for fam in FOG:
            yield f"fogf_{fam}_v{v}", "fog", dict(fam=fam, v=v, A=1.0, stored=False)
    for v in V_GRID:
        for fam in FOG:
            yield f"fog8_{fam}_v{v}", "fog", dict(fam=fam, v=v, A=0.5, stored=True)
    for s in range(1, 6):
        yield f"contrast_s{s}", "stored", dict(file=f"contrast_s{s}", c=CONTRAST[s - 1])


def worker(rank, n):
    import timm
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = torch.from_numpy(np.load(f"{TMP}/labels.npy"))
    clean = np.load(f"{TMP}/clean.npy", mmap_mode="r")

    def batches(kind, a, ci):
        """Yields (name suffix, batch in [0, 1]) for every batch; suffix '' is the raw input, '_inv' the restored one."""
        gen = torch.Generator(device=dev).manual_seed(1000 + ci)   # the same draw for every model
        src = clean if kind == "fog" else np.load(f"{TMP}/{a['file']}.npy", mmap_mode="r")
        for i in range(0, len(src), BATCH):
            x = torch.from_numpy(np.array(src[i:i + BATCH])).to(dev).permute(0, 3, 1, 2).float() / 255
            if kind == "stored":
                yield "", x
                if "c" in a:
                    m = x.mean((2, 3), keepdim=True)
                    yield "_inv", ((x - m) / a["c"] + m).clamp(0, 1)
                continue
            p = FOG[a["fam"]]
            t = math.log(1 + 2 * p["a"] * a["v"] / p["sigma"] ** 2) / (2 * p["a"])
            beta = math.exp(-p["a"] * t)
            sd = math.sqrt(p["sigma"] ** 2 / (2 * p["a"]) * (1 - beta ** 2))
            y = a["A"] + (x - a["A"]) * beta + sd * torch.randn(x.shape, generator=gen, device=dev)
            if a["stored"]:
                y = (y.clamp(0, 1) * 255).round() / 255
            yield "", y
            if a["stored"]:
                yield "_inv", a["A"] + (y - a["A"]) / beta

    for mi, name in list(enumerate(MODELS))[rank::n]:
        path = f"{OUT}/{name}"
        if os.path.exists(path + ".jsonl"):
            continue
        if time.time() - T0 > TIME_LIMIT:
            print(f"[{rank}] time limit, {name} skipped", flush=True)
            continue
        t1 = time.time()
        try:
            model = timm.create_model(name, pretrained=not SMOKE).to(dev).eval()
            cfg = timm.data.resolve_model_data_config(model)
            mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
            std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
            kinds = [type(m).__name__.lower() for m in model.modules()]
            norms = dict(bn=sum("batchnorm" in k or "batchnormact" in k for k in kinds), ln=sum("layernorm" in k for k in kinds),
                         gn=sum("groupnorm" in k for k in kinds))
            rows, bits, nonfinite = [], {}, 0
            with torch.no_grad():
                for ci, (cond, kind, a) in enumerate(conditions()):
                    ok = {}
                    for k, (suffix, x) in enumerate(batches(kind, a, ci)):
                        z = (x - mean) / std
                        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                            out = model(z)
                        if not torch.isfinite(out).all():          # half precision overflowed: repeat in float32
                            out, nonfinite = model(z), nonfinite + 1
                        ok.setdefault(suffix, []).append(out.argmax(1).cpu())
                    for suffix, o in ok.items():
                        c = (torch.cat(o) == labels[:len(torch.cat(o))]).numpy()
                        key = cond if not suffix else cond.replace("_v", "_inv_v").replace("_s", "_inv_s")
                        bits[key] = np.packbits(c)
                        rows.append(dict(model=name, cond=key, n=int(len(c)), err=float(1 - c.mean()), **norms))
            with open(path + ".jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            np.savez_compressed(path + "_correct.npz", **bits)
            print(f"[{rank}] {name}: clean {rows[0]['err']:.4f} {norms} nonfinite {nonfinite} ({time.time()-t1:.0f}s, total {time.time()-T0:.0f}s)", flush=True)
            del model
        except Exception as e:                                        # one model's failure must not stop the others
            print(f"[{rank}] {name} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def main():
    if not SMOKE:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", TIMM], check=True)
    import torch
    prepare()
    n = max(torch.cuda.device_count(), 1)
    procs = []
    for r in range(n):
        env = dict(os.environ, BENCH_WORKER=f"{r},{n}", BENCH_T0=str(T0))
        if torch.cuda.is_available():
            env["CUDA_VISIBLE_DEVICES"] = str(r)
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__)], env=env))
    codes = [p.wait() for p in procs]
    print(f"done ({time.time()-T0:.0f}s), worker exit codes {codes}", flush=True)
    if not glob.glob(f"{OUT}/*.jsonl"):
        sys.exit("no model finished")


if __name__ == "__main__":
    if os.environ.get("BENCH_WORKER"):
        worker(*map(int, os.environ["BENCH_WORKER"].split(",")))
    else:
        main()
