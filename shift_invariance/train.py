"""Train one VGG13-bn variant on CIFAR-10 and evaluate shift invariance.

python shift_invariance/train.py --filt bin5 --kind blur --pad circular --aug 0 --seed 0 --epochs 40

Writes results/<tag>.json (scalar metrics) and results/<tag>.npz (per-image shift grid).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import VGG13, device, load_cifar, shift, tag

p = argparse.ArgumentParser()
p.add_argument("--filt", default="delta1")
p.add_argument("--kind", default="blur", choices=["blur", "aps"])
p.add_argument("--pad", default="circular", choices=["circular", "zeros"])
p.add_argument("--aug", type=int, default=0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=0.05)
p.add_argument("--wd", type=float, default=5e-4)
p.add_argument("--grid_n", type=int, default=1000)
p.add_argument("--bench", action="store_true", help="time 50 steps on random data and exit")
args = p.parse_args()

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
name = tag(args.filt, args.kind, args.pad, args.aug, args.seed)
dev = device()
torch.manual_seed(args.seed); np.random.seed(args.seed)

model = VGG13(args.filt, args.kind, args.pad).to(dev)

# shift ranges: circular -> every offset in [0, 32); zeros -> translations in [-4, 4] (crop-style)
S_LO, S_HI = (0, 32) if args.pad == "circular" else (-4, 5)


def rand_shifts(n, g):
    return (torch.randint(S_LO, S_HI, (n,), generator=g), torch.randint(S_LO, S_HI, (n,), generator=g))


if args.bench:
    x = torch.randn(args.bs, 3, 32, 32, device=dev); y = torch.randint(0, 10, (args.bs,), device=dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    for i in range(60):
        if i == 10:
            torch.mps.synchronize() if dev.type == "mps" else None; t0 = time.time()
        loss = F.cross_entropy(model(x), y); opt.zero_grad(); loss.backward(); opt.step()
    torch.mps.synchronize() if dev.type == "mps" else None
    dt = (time.time() - t0) / 50
    model.eval()
    with torch.no_grad():
        xb = torch.randn(1000, 3, 32, 32, device=dev)
        model(xb); torch.mps.synchronize() if dev.type == "mps" else None; t0 = time.time()
        for _ in range(5): model(xb)
        torch.mps.synchronize() if dev.type == "mps" else None
    print(f"{name}: {dt*1000:.1f} ms/step -> {dt*391:.1f} s/epoch; eval {5000/(time.time()-t0):.0f} img/s")
    raise SystemExit

xtr, ytr, xte, yte = load_cifar(dev)
opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.wd)
steps_per_epoch = math.ceil(len(xtr) / args.bs)
total = args.epochs * steps_per_epoch
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / steps_per_epoch) * 0.5 * (1 + math.cos(math.pi * s / total)))
g_train = torch.Generator().manual_seed(1000 + args.seed)

t0 = time.time()
for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(len(xtr), generator=g_train).to(dev)
    tot_loss = 0.0
    for i in range(steps_per_epoch):
        idx = perm[i * args.bs:(i + 1) * args.bs]
        xb, yb = xtr[idx], ytr[idx]
        if args.aug:   # shift augmentation only (no flips), same shift family as the test
            dy, dx = rand_shifts(len(idx), g_train)
            xb = shift(xb, dy.to(dev), dx.to(dev), args.pad)
        loss = F.cross_entropy(model(xb), yb)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        tot_loss += loss.item()
    if ep % 5 == 4 or ep == args.epochs - 1:
        print(f"{name} ep {ep+1}/{args.epochs} loss {tot_loss/steps_per_epoch:.3f} ({time.time()-t0:.0f}s)", flush=True)
train_time = time.time() - t0


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def logits(x, dy=None, dx=None, bs=1000):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs]
        if dy is not None:
            xb = shift(xb, dy[i:i + bs].to(dev), dx[i:i + bs].to(dev), args.pad)
        out.append(model(xb).float().cpu())
    return torch.cat(out)


yte_c = yte.cpu()
res = dict(vars(args), tag=name, train_time_s=round(train_time, 1),
           n_params=sum(p.numel() for p in model.parameters()))
res["acc_none"] = (logits(xte).argmax(1) == yte_c).float().mean().item()

# Zhang's consistency: 5 random shift pairs per test image (fixed eval seed, same for every model)
g_eval = torch.Generator().manual_seed(1234)
agree, acc_rand = [], []
for _ in range(5):
    a = rand_shifts(len(xte), g_eval); b = rand_shifts(len(xte), g_eval)
    pa = logits(xte, *a).argmax(1); pb = logits(xte, *b).argmax(1)
    agree.append((pa == pb).float()); acc_rand.append((pa == yte_c).float())
res["consistency"] = torch.stack(agree).mean().item()
res["acc_rand"] = torch.stack(acc_rand).mean().item()

# full shift grid on a fixed subset (same images for every model)
sub = torch.randperm(len(xte), generator=torch.Generator().manual_seed(42))[:args.grid_n].to(dev)
xs, ys = xte[sub], yte_c[sub.cpu()]
offs = list(range(S_LO, S_HI))
base = logits(xs)
pred = np.zeros((len(offs), len(offs), len(xs)), np.uint8)
maxdev = np.zeros((len(offs), len(offs)), np.float32)
for i, a in enumerate(offs):
    for j, b in enumerate(offs):
        n = len(xs)
        lg = logits(xs, torch.full((n,), a), torch.full((n,), b))
        pred[i, j] = lg.argmax(1).numpy()
        maxdev[i, j] = (lg - base).abs().max().item()
correct = pred == ys.numpy()[None, None]
p0 = pred[offs.index(0), offs.index(0)]
res["grid_offsets"] = [S_LO, S_HI]
res["grid_frac_invariant_images"] = float((pred == p0[None, None]).all((0, 1)).mean())
res["grid_worst_case_acc"] = float(correct.all((0, 1)).mean())
res["grid_mean_acc"] = float(correct.mean())
one = [pred[offs.index(1), offs.index(0)], pred[offs.index(0), offs.index(1)]]
res["flip_rate_1px"] = float(np.mean([(o != p0).mean() for o in one]))
res["logit_scale"] = float(base.abs().max())
np.savez_compressed(os.path.join(OUT, name + ".npz"), pred=pred, maxdev=maxdev,
                    labels=ys.numpy(), subset=sub.cpu().numpy(), offsets=np.array(offs))
torch.save(model.state_dict(), os.path.join(OUT, name + ".pt"))
with open(os.path.join(OUT, name + ".json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                  if k in ("tag", "acc_none", "acc_rand", "consistency", "grid_frac_invariant_images",
                           "grid_worst_case_acc", "flip_rate_1px", "train_time_s")}), flush=True)
