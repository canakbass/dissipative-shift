"""Writes every kernel directory in oct27/ from the master scripts and plan.json (the oct21 scheme).
A directory that already has an output/ folder has run and is left as run.
    python oct27/build_kernels.py
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "oct27")
RUNNER = "kaggle_oct27_runner/runner.py"
EXAMPLES = "kaggle_imnet_fog/imnet_examples.py"
JOBS = {"blur-full": "blur_joint_full", "blur-oracle-det": "blur_oracle_full_det",
        "blur-oracle-heat": "blur_oracle_full_heat", "blur-ps15": "blur_joint_ps15"}


def build(account, name):
    d = os.path.join(HERE, name)
    if os.path.isdir(os.path.join(d, "output")):
        return f"{account:<11} {name:<22} (has run, left as run)"
    if name == "imnet-examples":
        master, datasets, desc = EXAMPLES, ["sautkin/imagenet1kvalid"], "figure only"
        src = open(os.path.join(ROOT, master)).read()
    else:
        m = re.fullmatch(r"(.+)-s(\d+)", name)
        job, seed = JOBS[m.group(1)], int(m.group(2))
        master, datasets = RUNNER, []
        src = open(os.path.join(ROOT, master)).read()
        for old, new in (('SEED = int(os.environ.get("RUN_SEED", "2"))', f'SEED = int(os.environ.get("RUN_SEED", "{seed}"))'),
                         ('JOB = "adam_main"', f'JOB = "{job}"')):
            assert src.count(old) == 1, old
            src = src.replace(old, new)
        desc = f"seed={seed} job={job}"
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        if f.endswith(".py"):
            os.remove(os.path.join(d, f))
    code_file = os.path.basename(master)
    open(os.path.join(d, code_file), "w").write(src)
    meta = dict(id=f"{account}/{name}", title=name, code_file=code_file, language="python",
                kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=datasets, competition_sources=[], kernel_sources=[])
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=2)
    return f"{account:<11} {name:<22} {code_file:<16} {desc}"


def main():
    plan = json.load(open(os.path.join(HERE, "plan.json")))
    for key, queue in plan.items():
        for name in queue:
            print(build(key.split(":")[0], name))


if __name__ == "__main__":
    main()
