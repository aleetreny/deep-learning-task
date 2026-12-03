"""Sanity tests. Every one must pass before any training result is trusted.

Run: python shift_invariance/tests.py   (CPU, float64 where exactness matters)
"""
import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import FILTERS, Down, VGG13, shift

torch.manual_seed(0)
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


# T1 filters are normalised and symmetric
for f, taps in FILTERS.items():
    d = Down(1, f)
    check(f"T1 filter {f} sums to 1", abs(d.k.sum().item() - 1) < 1e-6)

# T2 Delta-1 MaxBlurPool == MaxPool2d(2,2) (interior identical; circular padding is never read on even input)
x = torch.randn(4, 8, 16, 16, dtype=torch.float64)
d = Down(8, "delta1").double()
check("T2 delta1 == MaxPool2d(2,2)", torch.equal(d(x), F.max_pool2d(x, 2, 2)))

# T3 shift() matches torch.roll for circular mode, and zero mode zeroes the wrapped band
dy = torch.tensor([0, 1, 5, 31]); dx = torch.tensor([3, 0, 30, 31])
xs = shift(x[:, :3], dy, dx)
ref = torch.stack([torch.roll(x[i, :3], (int(dy[i]), int(dx[i])), (1, 2)) for i in range(4)])
check("T3 circular shift == torch.roll", torch.equal(xs, ref))
z = shift(x[:, :3], torch.tensor([2, 0, 0, 0]), torch.tensor([0, 0, 0, 0]), "zeros")
check("T3 zero shift zeroes rows 0-1", z[0, :, :2].abs().sum() == 0 and torch.equal(z[0, :, 2:], x[0, :3, :-2]))

# T4 circular conv is exactly shift-equivariant (layers before first downsampling)
conv = nn.Conv2d(3, 5, 3, padding=1, padding_mode="circular").double()
img = torch.randn(2, 3, 32, 32, dtype=torch.float64)
s = (torch.tensor([3, 3]), torch.tensor([7, 7]))
check("T4 conv(shift x) == shift(conv x)", torch.allclose(conv(shift(img, *s)), shift(conv(img), *s), atol=1e-12))


# T5 periodic-N invariance. Net with L=2 stride-2 layers + global average pooling (GAP).
#    Delta-1: exact only for shifts in 4Z^2 (= 2^L).
#    Any filter with H(pi)=0 (even taps sum == odd taps sum: rect2, tri3, bin5, bin7) makes the
#    LAST downsampling + GAP an exact average, so exactness extends to 2Z^2, and odd shifts stay broken.
class Small(nn.Module):
    def __init__(self, filt, kind):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, padding_mode="circular"), nn.ReLU(),
                               Down(8, filt, kind),
                               nn.Conv2d(8, 8, 3, padding=1, padding_mode="circular"), nn.ReLU(),
                               Down(8, filt, kind))
    def forward(self, x):
        return self.f(x).mean((2, 3))


img = torch.randn(3, 3, 32, 32, dtype=torch.float64)
for filt in ["delta1", "rect2", "tri3", "bin5", "bin7"]:
    taps = torch.tensor(FILTERS[filt])
    period = 4 if abs(taps[0::2].sum() - taps[1::2].sum()) > 0 else 2
    net = Small(filt, "blur").double().eval()
    base = net(img)
    devs = {}
    for a, b in itertools.product(range(8), range(8)):
        o = net(shift(img, torch.full((3,), a), torch.full((3,), b)))
        devs[(a, b)] = ((o - base).abs().max() / base.abs().max()).item()
    on = max(v for (a, b), v in devs.items() if a % period == 0 and b % period == 0)
    off = min(v for (a, b), v in devs.items() if not (a % period == 0 and b % period == 0))
    check(f"T5 {filt}: exact on {period}Z^2 shifts, broken off it", on < 1e-12 and off > 1e-6,
          f"(max dev on-lattice {on:.1e}, min dev off-lattice {off:.1e})")

# T6 APS: exact invariance to EVERY circular shift (small net + GAP and full VGG13 at init)
for filt in ["delta1", "tri3"]:
    net = Small(filt, "aps").double().eval()
    base = net(img)
    worst = max(((net(shift(img, torch.full((3,), a), torch.full((3,), b))) - base).abs().max()).item()
                for a, b in itertools.product(range(32), range(32)))
    check(f"T6 APS-{filt} small net invariant to all 1024 shifts", worst < 1e-10, f"(max abs dev {worst:.1e})")

vgg = VGG13("delta1", "aps").double().eval()
img2 = torch.randn(2, 3, 32, 32, dtype=torch.float64)
base = vgg(img2)
worst = 0.0
for a, b in itertools.product(range(0, 32, 3), range(0, 32, 5)):
    worst = max(worst, (vgg(shift(img2, torch.full((2,), a), torch.full((2,), b))) - base).abs().max().item())
check("T6 APS VGG13 (init) invariant on a 11x7 shift sample", worst < 1e-10, f"(max abs dev {worst:.1e})")

# T7 full VGG13: the last downsampling maps 2x2 -> 1x1 and reads the whole (circular) map, so it is a
#    global max (delta1) or a global mean of dense maxes (blur). Hence both are exactly periodic-16,
#    and neither is invariant to 1-px or 8-px shifts.
for filt in ["delta1", "bin5"]:
    vgg = VGG13(filt, "blur").double().eval()
    base = vgg(img2)
    d = lambda a, b: (vgg(shift(img2, torch.tensor([a, a]), torch.tensor([b, b]))) - base).abs().max().item()
    check(f"T7 VGG13 {filt}: exact for (16,0),(0,16),(16,16)", max(d(16, 0), d(0, 16), d(16, 16)) < 1e-12)
    check(f"T7 VGG13 {filt}: broken for (1,0),(0,1),(8,0)", min(d(1, 0), d(0, 1), d(8, 0)) > 1e-6)

# T8 known limitation (reviewer counterexample): APS is only invariant when the winning polyphase
#    component is unique. With exact ties, first-index argmax can pick a different physical phase.
d = Down(2, "delta1", "aps").double()
xt = torch.zeros(1, 2, 2, 4, dtype=torch.float64)
xt[0, 0] = torch.tensor([1., 1., 0., 0.]); xt[0, 1] = torch.tensor([0., 1., 1., 0.])
g0 = d(xt).mean((2, 3)); g1 = d(torch.roll(xt, 1, 3)).mean((2, 3))
check("T8 APS tie counterexample reproduces (documented limitation, expected to differ)",
      not torch.allclose(g0, g1), f"(GAP before {g0.tolist()}, after roll {g1.tolist()})")

print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")
raise SystemExit(0 if ok else 1)
