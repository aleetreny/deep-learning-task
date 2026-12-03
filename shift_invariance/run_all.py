"""Runs the whole experiment grid, resumable (skips runs whose JSON exists), 3 workers on one GPU.

E1 (Zhang's clean testbed): circular padding + circular shifts,
    {delta1 (baseline MaxPool), rect2, tri3, bin5} BlurPool + APS (Chaman & Dokmanic 2021)
    x {no augmentation, shift augmentation} x seeds {0, 1, 2}.
E2 (realistic setting): zero padding + zero-filled translations in [-4, 4]^2,
    {delta1, bin5, APS} x no augmentation x seeds {0, 1, 2}.
"""
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
EPOCHS = 30
RES = os.path.join(HERE, "results"); LOG = os.path.join(RES, "logs")
os.makedirs(LOG, exist_ok=True)

runs = []
for seed in (0, 1, 2):
    for aug in (0, 1):
        for filt, kind in [("delta1", "blur"), ("rect2", "blur"), ("tri3", "blur"), ("bin5", "blur"), ("delta1", "aps")]:
            runs.append((filt, kind, "circular", aug, seed))
    for filt, kind in [("delta1", "blur"), ("bin5", "blur"), ("delta1", "aps")]:
        runs.append((filt, kind, "zeros", 0, seed))


def go(r):
    filt, kind, pad, aug, seed = r
    name = f"{kind}-{filt}_{pad}_aug{aug}_s{seed}"
    if os.path.exists(os.path.join(RES, name + ".json")):
        return name + " (cached)"
    with open(os.path.join(LOG, name + ".log"), "w") as f:
        rc = subprocess.call([PY, os.path.join(HERE, "train.py"), "--filt", filt, "--kind", kind, "--pad", pad,
                              "--aug", str(aug), "--seed", str(seed), "--epochs", str(EPOCHS)],
                             stdout=f, stderr=subprocess.STDOUT)
    return f"{name} rc={rc}"


with ThreadPoolExecutor(int(os.environ.get("WORKERS", "3"))) as ex:
    for msg in ex.map(go, runs):
        print(msg, flush=True)
print("DONE", len(runs), "runs")
