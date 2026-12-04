"""Model set of dec4/RULES.md, chosen by rule from timm's published result list (snapshot in this
directory), before any run. python dec4/select_models.py  (writes dec4/models.json)

Rule: evaluated at 224 pixels, trained on ImageNet-1k only, not distilled or adversarially trained.
Groups: "transformer" and "convnet" take, per family, the model closest to 25M parameters, among those
with 15M to 60M; "resnet50" takes every training recipe of the plain ResNet-50."""
import collections
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
num = lambda s: float(s.replace(",", ""))
BAD = ("in22k", "in21k", "in12k", "jft", "swsl", "ssl", "ig1b", "laion", "openai", "dist", "ns_", "cc12m", "yfcc",
       "lvd", "mae", "m38m", "mim", "swag", "dino", "clip", "sam_", "ap_", "adv", "beit", "inception_next", "convit")
TRANSFORMER = r"^(vit_(tiny|small|base)_patch\d+_224|deit3?_|swin_|swinv2_|xcit_|pit_|cait_|volo_|twins_|pvt_v2|tnt_|nest_|crossvit_|gcvit_|davit_|mvitv2_)"
CONVNET = (r"^(resnet|resnext|wide_resnet|regnet[xyvz]|densenet|dla|vgg\d+_bn|mobilenetv[123]|tf_efficientnet|efficientnet|"
           r"repvgg|hrnet|res2net|seresnet|seresnext|ecaresnet|inception|mnasnet|ghostnet|xception|rexnet|cspresnet|"
           r"cspdarknet|selecsls|gernet|legacy_se|hardcorenas|fbnet|mixnet|resnest|skresnet|hgnet|darknet)")
FAMILY = re.compile(r"^(tf_efficientnetv2|tf_efficientnet|swinv2|swin|deit3|deit|regnet[xyvz]|mobilenetv\d|legacy_se|[a-z]+\d*?(?=[_\d])|[a-z0-9]+)")


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "timm_results_imagenet_2026-12-04.csv")))
            if r["img_size"] == "224" and "." in r["model"] and r["model"].endswith("in1k")
            and not any(b in r["model"] for b in BAD)]
    out = []
    for group, rx in (("transformer", TRANSFORMER), ("convnet", CONVNET)):
        fam = collections.defaultdict(list)
        for r in rows:
            arch = r["model"].split(".")[0]
            if re.match(rx, arch) and not arch == "resnet50" and 15 <= num(r["param_count"]) <= 60:
                fam[FAMILY.match(arch).group(1)].append(r)
        for k, v in sorted(fam.items()):
            b = min(v, key=lambda r: (abs(num(r["param_count"]) - 25), r["model"]))
            out.append(dict(model=b["model"], group=group, family=k, params=num(b["param_count"]), top1=num(b["top1"])))
    for r in rows:
        if r["model"].startswith("resnet50."):
            out.append(dict(model=r["model"], group="resnet50", family="resnet50", params=num(r["param_count"]), top1=num(r["top1"])))
    json.dump(out, open(os.path.join(HERE, "models.json"), "w"), indent=1)
    print(len(out), dict(collections.Counter(m["group"] for m in out)))


if __name__ == "__main__":
    main()
