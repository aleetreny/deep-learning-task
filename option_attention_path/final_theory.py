"""Float64 checks of transport, softmax concentration and optimizer dynamics."""
import json
import math

import torch
from torch.nn import functional as F

from experiment import Attention, BATCH, WIDTH, generator, sample
from extensions import DeepAttention
from final_experiment import OUT, REFERENCE, Run, TEST, model_for
from verify_gradients import attention_check, lstm_check

DTYPE = torch.float64


def first_steps():
    rows = []
    for seed in TEST:
        for n in (32, 128):
            torch.manual_seed(seed)
            base = Attention("none").double()
            values, marks, targets, indices = sample(generator(800_000 + seed), BATCH, n, 4)
            x = base.encode(values, marks).detach().requires_grad_()
            logits, weights = base.from_embeddings(x)
            losses = F.cross_entropy(logits, targets, reduction="none")
            g, = torch.autograd.grad(losses.sum(), x)
            picked = g[torch.arange(BATCH), indices.flatten()]
            signal = picked.mean(0).norm().item()
            variability = (picked - picked.mean(0)).square().sum(dim=1).mean().sqrt().item()
            for arm, factor in (("base", 1.0), ("modified", (n + 1) / 33 if n == 128 else 33 / 129)):
                variant = {"base": "base", "modified": "marker" if n == 128 else "marker_down"}[arm]
                for opt, opt_type in (("adam", torch.optim.Adam), ("sgd", torch.optim.SGD)):
                    cfg = Run(variant, opt, n, 4, seed, REFERENCE[opt])
                    torch.manual_seed(seed)
                    model = model_for(cfg).double()
                    optimizer = opt_type(model.parameters(), lr=cfg.lr)
                    torch.testing.assert_close(model(values, marks), logits)
                    F.cross_entropy(model(values, marks), targets).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    m = model.embed.marker
                    loss_grad = m.grad.detach().clone()
                    others = [p.grad.clone() for p in model.parameters() if p is not m]
                    old = m.detach().clone()
                    m.grad.mul_(factor)
                    assert all(torch.equal(p.grad, prev) for p, prev in
                               zip((p for p in model.parameters() if p is not m), others))
                    optimizer.step()
                    expected = -cfg.lr * loss_grad * factor
                    if opt == "adam":
                        expected = expected / ((loss_grad * factor).abs() + optimizer.defaults["eps"])
                    torch.testing.assert_close(m.detach() - old, expected, atol=1e-14, rtol=1e-11)
                    rows.append(dict(seed=seed, n=n, opt=opt, arm=arm, factor=factor,
                                     grad=loss_grad.norm().item(), key_grad=model.key.weight.grad.norm().item(),
                                     update=(m.detach()-old).norm().item(), signal_noise=signal / variability,
                                     weight=weights[torch.arange(BATCH), :, indices.flatten()].mean().item()))
    return rows


def scalar_control():
    rows = []
    for n in (16, 32, 64, 128, 256, 512):
        m = n - 1
        for name, optimizer in (("sgd", torch.optim.SGD), ("adam", torch.optim.Adam)):
            s = torch.zeros((), dtype=DTYPE, requires_grad=True)
            opt = optimizer([s], lr=0.25)
            for t in range(10_000):
                p = (s - math.log(m)).sigmoid()
                if p.item() >= 0.5:
                    break
                opt.zero_grad(set_to_none=True)
                ((1 - p).square() / 2).backward()
                torch.testing.assert_close(s.grad, -p.detach() * (1 - p.detach()).square(),
                                           atol=1e-15, rtol=1e-13)
                opt.step()
            else:
                raise RuntimeError("Scalar margin did not cross threshold")
            if name == "sgd":
                assert (m - 1) / 0.25 <= t <= (m - 1) * 8 * math.exp(0.25) / 0.25 + 1
            rows.append(dict(n=n, optimizer=name, steps=t))
    return rows


def critical_check():
    rows = []
    for n in (32, 128, 512, 2048, 8192):
        for gamma in (0.5, 1.0, 1.5):
            m = n - 1
            beta = gamma * math.log(m)
            delta = torch.tensor(1.0, dtype=DTYPE, requires_grad=True)
            logits = torch.cat((delta[None], torch.zeros(m, dtype=DTYPE)))
            mass = (beta * logits).softmax(0)[0]
            grad, = torch.autograd.grad(mass, delta)
            formula = 1 / (1 + m ** (1 - gamma))
            assert math.isclose(mass.item(), formula, rel_tol=1e-12)
            assert math.isclose(grad.item(), beta * formula * (1 - formula), rel_tol=1e-12, abs_tol=1e-11)
            rows.append(dict(n=n, gamma=gamma, mass=mass.item(), gradient=grad.item()))
    return rows


def depth_check():
    rows = []
    for causal in (False, True):
        for n in (32, 128):
            for d in (4, 24):
                torch.manual_seed(707)
                model = DeepAttention(causal).double()
                values, marks, targets, ix = sample(generator(709), 1, n, d)
                x = model.encode(values, marks).detach().requires_grad_()
                middle = model.first(x)
                terminal, _ = Attention.from_embeddings(model, middle)
                loss = F.cross_entropy(terminal, targets)
                adjoint, = torch.autograd.grad(loss, middle, retain_graph=True)
                full, = torch.autograd.grad(loss, x, retain_graph=True)
                source = ix.item()
                parts = []
                for positions in ([source], [n], [j for j in range(n) if j != source]):
                    cotangent = torch.zeros_like(adjoint)
                    cotangent[:, positions] = adjoint[:, positions]
                    result, = torch.autograd.grad(middle, x, cotangent, retain_graph=True)
                    parts.append(result[0, source])
                torch.testing.assert_close(sum(parts), full[0, source], atol=1e-14, rtol=1e-12)
                rows.append(dict(causal=causal, n=n, d=d, total=full[0, source].norm().item(),
                                 via_source=parts[0].norm().item(), via_query=parts[1].norm().item(),
                                 via_others=parts[2].norm().item()))

    return rows


def controls():
    torch.manual_seed(707)
    model = Attention("none").double()
    rows = []
    for d in (4, 24):
        short = sample(generator(713), 12, 32, d)
        long = sample(generator(713), 12, 128, d)
        assert torch.equal(short[0], long[0][:, -32:])
        assert torch.equal(short[1], long[1][:, -32:])
        assert torch.equal(short[2], long[2])
        original = model(short[0], short[1])
        shuffled = torch.randperm(32, generator=generator(716))
        torch.testing.assert_close(original, model(short[0][:, shuffled], short[1][:, shuffled]),
                                   atol=1e-14, rtol=1e-12)
        x = model.encode(long[0], long[1]).detach().requires_grad_()
        q = model.query(model.norm(x[:, -1:])).reshape(-1, 1, 2, WIDTH//2).transpose(1, 2)
        k = model.key(model.norm(x)).reshape(-1, 129, 2, WIDTH//2).transpose(1, 2)
        v = model.value(model.norm(x)).reshape(-1, 129, 2, WIDTH//2).transpose(1, 2)
        logits = q @ k.transpose(-1, -2) / math.sqrt(WIDTH//2)
        logits[..., :96] = -torch.inf
        h = x[:, -1] + model.out((logits.softmax(-1) @ v).reshape(-1, WIDTH))
        masked = model.readout(h + model.ff(h))
        torch.testing.assert_close(original, masked, atol=1e-14, rtol=1e-12)
        g, = torch.autograd.grad(masked.square().sum(), x)
        assert torch.count_nonzero(g[:, :96]) == 0
        rows.append(dict(d=d, max_error=(original - masked).abs().max().item()))
    return rows


def score_controls():
    rows = []
    for d in (4, 24):
        n = 128
        data = sample(generator(715), 16, n, d)
        beta = math.log(n + 1) / math.log(33)
        outputs, gradients = {}, {}
        for arm in ("base", "logn", "sharpen_only", "score_backward"):
            torch.manual_seed(717)
            model = model_for(Run(arm, "sgd", n, d, 717, 0.4)).double()
            outputs[arm] = model(*data[:2])
            variables = (model.query.weight, model.key.weight, model.value.weight,
                         model.readout.weight)
            gradients[arm] = torch.autograd.grad(F.cross_entropy(outputs[arm], data[2]), variables)
        for changed, reference, factor in (("score_backward", "base", beta),
                                           ("sharpen_only", "logn", 1 / beta)):
            torch.testing.assert_close(outputs[changed], outputs[reference], atol=0, rtol=0)
            for i, (actual, original) in enumerate(zip(gradients[changed], gradients[reference])):
                torch.testing.assert_close(actual, original * (factor if i < 2 else 1),
                                           atol=1e-14, rtol=1e-12)
            rows.append(dict(d=d, arm=changed, factor=factor))
    return rows


def calculate():
    torch.set_num_threads(1)
    return dict(attention=attention_check(), lstm=lstm_check(), critical=critical_check(),
                scalar=scalar_control(), deep=depth_check(), init=first_steps(), masked=controls(), score=score_controls())


if __name__ == "__main__":
    (OUT / "theory.json").write_text(json.dumps(calculate(), indent=2, allow_nan=False) + "\n")
