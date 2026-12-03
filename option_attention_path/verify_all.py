"""Rebuild numerical claims from raw runs and fail on mismatches in reports."""
import argparse
import json
import math
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import mean

import numpy as np

import final_experiment as final

from analyze import load as load_pilot, summarize as summarize_pilot
from experiment import THRESHOLD, make_runs
from extensions import configs
from final_experiment import (DISTANCES, EVERY, OPTIMIZERS, OUT, RATES, TEST, TUNE,
                              Run, cells, fixed_runs, mechanism_runs, reverse_runs, tune_runs)
from final_theory import calculate

ROOT = Path(__file__).parent
START = "<!-- INICIO CIFRAS VERIFICADAS -->"
STOP = "<!-- FIN CIFRAS VERIFICADAS -->"
PILOT = ROOT / "results"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def events(curve, threshold):
    t = next((q[0] for p, q in zip(curve, curve[1:]) if min(p[1], q[1]) >= threshold), None)
    return (curve[-1][0], False) if t is None else (t, True)


def load_runs(phase, runs):
    paths = {r.name: r for r in runs}
    folder = OUT / phase
    found = {p.stem: p for p in folder.glob("*.json")}
    require(paths.keys() == found.keys(), f"{phase}: missing {sorted(paths.keys()-found.keys())[:6]}, "
            f"unexpected {sorted(found.keys()-paths.keys())[:6]}")
    rows = {}
    for name, run in paths.items():
        raw = json.loads(found[name].read_text())
        require(raw["config"] == asdict(run), f"{phase}/{name}: configuration mismatch")
        extension = phase.startswith("extensions/")
        if extension:
            curve = [(x["step"], x["val_accuracy"], x["val_loss"]) for x in raw["curve"]]
            summary = raw["summary"]
            require(all(summary[k] == v for k, v in asdict(run).items()), f"{name}: summary config")
            accuracy = [summary[f"test_{k}"] for k in ("matched", "new_distance", "no_marker")]
            require(summary["val_accuracy"] == curve[-1][1], f"{name}: final validation accuracy")
            observed = summary["observed_step"], summary["event"]
            policy = run.model, run.optimizer
        else:
            curve = raw["curve"]
            require(("test" in raw) == (phase != "tune"), f"{name}: split mismatch")
            accuracy = raw["test"][:1] if phase != "tune" else []
            loss = raw["test"][1] if phase != "tune" else 0
            require(math.isfinite(loss) and loss >= 0, f"{name}: invalid test loss")
            observed = raw["time"], raw["event"]
            policy = run.arm, run.opt
        delta = run.every if extension else EVERY
        require([x[0] for x in curve] == list(range(0, run.steps+1, delta)),
                f"{name}: unexpected check schedule")
        require(all(0 <= x[1] <= 1 and math.isfinite(x[2]) and x[2] >= 0 for x in curve),
                f"{name}: invalid validation metrics")
        require(all(0 <= x <= 1 for x in accuracy), f"{name}: invalid test accuracy")
        require(events(curve, THRESHOLD) == observed, f"{name}: threshold event mismatch")
        key = (*policy, run.n, run.d, run.seed, run.lr)
        rows[key] = dict(curve=curve, time=observed[0], event=observed[1], accuracy=accuracy,
                         t80=events(curve, 0.80)[0], t95=events(curve, 0.95)[0])
    return rows


def rates_from_tune(tune):
    rates = {}
    for cell in cells():
        def score(lr):
            rows = [tune[(*cell, s, lr)] for s in TUNE]
            return (sum(r["time"] for r in rows), sum(r["curve"][-1][2] for r in rows), lr)
        rates[cell] = min(RATES[cell[1]], key=score)
    disk = json.loads((OUT / "selected_rates.json").read_text())
    require({"|".join(map(str, k)): v for k, v in rates.items()} == disk, "Selected rates mismatch")
    return rates


def by_seed(rows):
    cases = {}
    for (*cell, seed, _), row in rows.items():
        cases.setdefault(tuple(cell), {})[seed] = row
    for case, runs in cases.items():
        require(tuple(sorted(runs)) == TEST, f"{case}: missing held-out seed")
    return cases


def stats(diffs):
    rng = np.random.default_rng(10167)
    values = np.array(diffs)
    dist = values[rng.integers(len(values), size=(20_000, len(values)))].mean(axis=1)
    return dict(mean=float(values.mean()), lo=float(np.quantile(dist, 0.025)),
                hi=float(np.quantile(dist, 0.975)), median=float(np.median(values)), diff=diffs)


def paired(cases, pairs):
    return stats([mean(cases[a][seed]["time"] - cases[b][seed]["time"] for a, b in pairs)
                  for seed in TEST])


def length(cases, arm, opt, ds):
    return paired(cases, [((arm, opt, 128, d), (arm, opt, 32, d)) for d in ds])


def distance(cases, arm, opt, ns):
    return paired(cases, [((arm, opt, n, 24), (arm, opt, n, 4)) for n in ns])


def summarize(cases):
    stats_by_cell = {}
    for cell, seed_rows in cases.items():
        rows = list(seed_rows.values())
        stats_by_cell["|".join(map(str, cell))] = dict(
            time=mean(x["time"] for x in rows), events=sum(x["event"] for x in rows),
            accuracy=[mean(x["accuracy"][i] for x in rows) for i in range(len(rows[0]["accuracy"]))],
            t80=mean(x["t80"] for x in rows), t95=mean(x["t95"] for x in rows),
            seed_times=[seed_rows[s]["time"] for s in TEST])
    return stats_by_cell


def calculate_summary():
    require(set(TEST).isdisjoint(TUNE), "Selection seeds overlap held-out seeds")
    tune = load_runs("tune", tune_runs())
    rates = rates_from_tune(tune)
    runs = [Run(*cell, s, lr) for cell, lr in rates.items() for s in TEST]
    test = load_runs("test", runs)
    fixed = load_runs("fixed", fixed_runs())
    reverse = load_runs("reverse", reverse_runs())
    mechanisms = load_runs("mechanisms", mechanism_runs())
    grid = load_runs("extensions/grid", configs("grid"))
    position = load_runs("extensions/position", configs("position"))
    t, f, g, p = map(by_seed, (test, fixed | reverse | mechanisms, grid, position))
    data = dict(
        counts=dict(pilot=16, tune=len(tune), test=len(test), fixed=len(fixed),
                    reverse=len(reverse), mechanisms=len(mechanisms), grid=len(grid), position=len(position), seeds=len(TEST),
                    tuning_seeds=len(TUNE)),
        rates=json.loads((OUT / "selected_rates.json").read_text()),
        cells=dict(test=summarize(t), fixed=summarize(f), grid=summarize(g), position=summarize(p)),
        contrasts={}
    )
    for opt in OPTIMIZERS:
        results = data["contrasts"][opt] = {}
        for arm in ("base", "lstm", "chrono"):
            results[f"{arm}_length"] = length(t, arm, opt, DISTANCES)
            results[f"{arm}_distance"] = distance(t, arm, opt, (32, 128))
        for arm in ("base", "lstm", "chrono"):
            for q in ("t80", "t95"):
                results[f"{arm}_length_{q}"] = stats([
                    mean(t[arm, opt, 128, d][s][q] - t[arm, opt, 32, d][s][q] for d in DISTANCES)
                    for s in TEST])
                results[f"{arm}_distance_{q}"] = stats([
                    mean(t[arm, opt, n, 24][s][q] - t[arm, opt, n, 4][s][q] for n in (32, 128))
                    for s in TEST])
        results["fixed_length"] = length(f, "base", opt, DISTANCES)
        results["grid_length"] = length(g, "none", opt, (4, 12, 24))
        results["grid_distance"] = distance(g, "none", opt, (32, 64, 128))
        for model in ("absolute", "sinusoidal", "rope", "alibi", "causal2", "global2"):
            results[f"{model}_length"] = length(p, model, opt, DISTANCES)
            results[f"{model}_distance"] = distance(p, model, opt, (32, 128))
        for arm, n in (("marker", 128), ("marker_down", 32), ("logn", 128)):
            results[f"fixed_{arm}"] = paired(f, [((arm, opt, n, d), ("base", opt, n, d)) for d in DISTANCES])
        results["test_logn"] = paired(t, [(("logn", opt, 128, d), ("base", opt, 128, d)) for d in DISTANCES])
        for arm in ("sharpen_only", "score_backward"):
            results[f"fixed_{arm}"] = paired(f, [((arm, opt, 128, d), ("base", opt, 128, d))
                                                 for d in DISTANCES])
        recall_base = ("recall", opt, 128, 0)
        recall_log = ("recall_log", opt, 128, 0)
        recall_fixed = dict(t)
        if recall_log in f:
            recall_fixed[recall_log] = f[recall_log]
        results["recall_match_lr"] = paired(recall_fixed, [(recall_log, recall_base)])
        results["chrono_match_lr"] = paired(f, [(("chrono", opt, n, 24), ("lstm", opt, n, 24))
                                                 for n in (32, 128)])
        for d in DISTANCES:
            results[f"base_length_d{d}"] = length(t, "base", opt, (d,))
        results["recall_length"] = length(t, "recall", opt, (0,))
        results["recall_logn"] = paired(t, [(("recall_log", opt, 128, 0), ("recall", opt, 128, 0))])
        results["chrono_long"] = paired(t, [(("chrono", opt, n, 24), ("lstm", opt, n, 24)) for n in (32, 128)])
        results["fixed_optimizer_gap"] = stats([
            mean(f["base", "sgd", 128, d][s]["time"] - f["base", "sgd", 32, d][s]["time"]
                 - f["base", "adam", 128, d][s]["time"] + f["base", "adam", 32, d][s]["time"]
                 for d in DISTANCES) for s in TEST])
    pilot = load_pilot("pilot", make_runs("pilot", ROOT / "design.json"))
    original = load_pilot("main", make_runs("main", ROOT / "design.json"))
    check = load_pilot("sensitivity")
    check_rate = load_pilot("rate_sensitivity")
    require(len(check) == 80 and len(check_rate) == 20, "Incomplete pilot controls")
    data["counts"].update(pilot=len(pilot), original=len(original), sensitivity=len(check),
                          rate_sensitivity=len(check_rate))
    check_cells = summarize_pilot(original + check)
    data["pilot_gradient"] = {
        f"{r['model']}|{r['n']}|{r['d']}": float(r["init_gradient"])
        for r in check_cells if r["optimizer"] == "adam" and r["model"] in ("lstm", "forget2")
    }
    return data


def fmt(x, decimals=1):
    return f"{x:.{decimals}f}".replace(".", ",").replace("-", "−")


def contrast(stats):
    lo = math.floor(round(10 * stats["lo"], 10)) / 10
    hi = math.ceil(round(10 * stats["hi"], 10)) / 10
    return f"{fmt(stats['mean'])} [{fmt(lo)}, {fmt(hi)}]"


def source_counts():
    checked = []
    for name, key in (("openalex", "cited_by_count"), ("scholar", "citation_count")):
        pilot = json.loads((PILOT / "sources" / f"{name}.json").read_text())
        verified = json.loads((OUT / f"{name}_verified.json").read_text())
        require(pilot[key] == verified[key], f"Citation snapshot disagrees with same-day recheck: {name}")
        checked.append(verified[key])
    return checked


def replay():
    rates = json.loads((OUT / "selected_rates.json").read_text())
    cells = [("base", "sgd", 128, 24), ("chrono", "adam", 128, 24), ("recall", "sgd", 128, 0)]
    runs = [Run(*cell, TEST[0], rates["|".join(map(str, cell))]) for cell in cells]
    expected = [(OUT / "test" / f"{run.name}.json").read_bytes() for run in runs]
    old_output = final.OUT
    try:
        with TemporaryDirectory(dir=OUT) as target:
            final.OUT = Path(target)
            (final.OUT / "test").mkdir()
            for run, before in zip(runs, expected):
                final.execute(run, "test")
                after = final.result_path(run, "test").read_bytes()
                require(before == after, f"Training replay differs for {run.name}")
    finally:
        final.OUT = old_output
    print(f"OK · {len(runs)} reentrenamientos idénticos a los JSON guardados en CPU")


def report_metrics(data, theory):
    counts = data["counts"]
    cs = data["contrasts"]
    cells = data["cells"]
    cite = [f"{n:,}".replace(",", ".") for n in source_counts()]
    lines = [f"Dos índices consultados el 3 de diciembre de 2026 registran {cite[0]} citas "
             f"en OpenAlex y {cite[1]} en Google Scholar. Los recuentos corresponden al artículo "
             "completo y a coberturas distintas. Semantic Scholar limitó las consultas y se omite su "
             "cifra. [OpenAlex](results/final/openalex_verified.json) · [Google Scholar](results/final/scholar_verified.json).",
             "",
             f"El piloto incluye {counts['pilot']} corridas de ajuste, {counts['original']} de la malla, "
             f"{counts['sensitivity']} de sensibilidad de arquitectura y {counts['rate_sensitivity']} de tasa. "
             f"La ampliación incluye {counts['tune']} corridas de ajuste, {counts['test']} con tasa elegida, "
             f"{counts['fixed'] + counts['reverse']} con tasa de referencia, {counts['grid']} de malla fresca "
             f"y {counts['position']} de posición y profundidad, además de {counts['mechanisms']} de mecanismos. Se usaron {counts['tuning_seeds']} semillas "
             f"de ajuste por tasa y {counts['seeds']} de evaluación por celda.", "",
             "### Tiempo hasta dos confirmaciones del 90 %", "",
             "| Comparación (pasos restringidos) | Adam, Δ [IC] | SGD, Δ [IC] |",
             "|---|---:|---:|"]
    rows = [("Atención, añadir distractores con ajuste por celda", "base_length"),
            ("Atención, efecto de longitud a d=4 con ajuste por celda", "base_length_d4"),
            ("Atención, efecto de longitud a d=24 con ajuste por celda", "base_length_d24"),
            ("Atención, aumentar distancia con ajuste por celda", "base_distance"),
            ("Atención, añadir distractores con tasa fija", "fixed_length"),
            ("Atención, añadir distractores en la malla fresca", "grid_length"),
            ("Atención, aumentar distancia en la malla fresca", "grid_distance"),
            ("LSTM estándar, añadir distractores", "lstm_length"),
            ("LSTM estándar, aumentar distancia", "lstm_distance"),
            ("Chrono menos estándar a distancia larga", "chrono_long"),
            ("Chrono menos estándar a distancia larga, tasa fija", "chrono_match_lr"),
            ("Escala log menos base, largo y tasa fija", "fixed_logn"),
            ("Escala log solo hacia delante, tasa fija", "fixed_sharpen_only"),
            ("Escala log solo en la derivada del logit, tasa fija", "fixed_score_backward"),
            ("Escala log menos base, largo y tasas ajustadas", "test_logn"),
            ("Amplificar gradiente de marca en largo", "fixed_marker"),
            ("Atenuar gradiente de marca en corto", "fixed_marker_down"),
            ("Recuperación asociativa, añadir distractores", "recall_length"),
            ("Recuperación asociativa, escala log en largo", "recall_logn"),
            ("Recuperación asociativa, escala log en largo con tasa común", "recall_match_lr")]
    lines.extend(f"| {label} | {contrast(cs['adam'][k])} | {contrast(cs['sgd'][k])} |" for label, k in rows)
    lines.extend(("", "IC percentiles del 95 % por remuestreo de semillas emparejadas. Las comparaciones "
                  "promedian distancias o longitudes dentro de cada semilla cuando corresponda. En la "
                  "tarea con marca el horizonte es 1.000 pasos y en recuperación asociativa es 1.400.", "",
                  "| Tasa ajustada | Adam, eventos / total | SGD, eventos / total |",
                  "|---|---:|---:|"))
    groups = [
        ("Atención base", "base", (32, 128), DISTANCES),
        ("LSTM estándar, distancia corta", "lstm", (32, 128), (4,)),
        ("LSTM estándar, distancia larga", "lstm", (32, 128), (24,)),
        ("Chrono, distancia larga", "chrono", (32, 128), (24,)),
        ("Recuperación base, corto", "recall", (32,), (0,)),
        ("Recuperación base, largo", "recall", (128,), (0,)),
        ("Recuperación con escala log, largo", "recall_log", (128,), (0,))]
    for label, arm, ns, ds in groups:
        summaries = [[cells["test"][f"{arm}|{opt}|{n}|{d}"] for n, d in product(ns, ds)]
                     for opt in OPTIMIZERS]
        counts_by_opt = [f"{sum(c['events'] for c in group)}/{len(group) * len(TEST)}"
                         for group in summaries]
        lines.append(f"| {label} | {' | '.join(counts_by_opt)} |")
    delay = cs["sgd"]["fixed_length"]
    rescue = cs["sgd"]["fixed_marker"]
    fractions = [-r / v for v, r in zip(delay["diff"], rescue["diff"])]
    gap = -rescue["mean"] / delay["mean"]
    lines.extend(("", f"Con SGD a tasa fija, el rescate medio de la marca equivale al "
                  f"**{fmt(100 * gap)} %** del contraste de longitud. Los cocientes por semilla "
                  f"van de {fmt(100 * min(fractions))} % a {fmt(100 * max(fractions))} %."))
    lines.extend(("", "La mediana emparejada del contraste de longitud ajustado con Adam es "
                  f"{fmt(cs['adam']['base_length']['median'])} pasos. Los intervalos y las medias "
                  "por distancia conservan la corrida censurada.", "",
                  "| Sensibilidad al umbral, tasa ajustada | Adam, Δ a 80 % / 95 % | SGD, Δ a 80 % / 95 % |",
                  "|---|---:|---:|"))
    for label, key in (("Atención, longitud", "base_length"), ("LSTM estándar, distancia", "lstm_distance")):
        values = [" / ".join(fmt(cs[opt][f"{key}_{q}"]["mean"]) for q in ("t80", "t95"))
                  for opt in OPTIMIZERS]
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines.extend(("", "### Posición y profundidad con tasa fija", "",
        "| Variante | Δ distancia a n=128, SGD [IC] | Δ longitud, Adam / SGD | "
        "Prueba en distancia nueva / sin marca, Adam |", "|---|---:|---:|---:|"))
    for key, label in (("none", "Sin posición"), ("absolute", "Absoluta"), ("sinusoidal", "Sinusoidal"),
                       ("rope", "RoPE"), ("alibi", "ALiBi"), ("causal2", "Dos capas causales"),
                       ("global2", "Dos capas globales")):
        source = "grid" if key == "none" else "position"
        a, b = (cells[source][f"{key}|sgd|128|{d}"]["seed_times"] for d in (24, 4))
        cut = contrast(stats([x-y for x, y in zip(a, b)]))
        length_key = "grid_length" if key == "none" else f"{key}_length"
        long_delta = " / ".join(fmt(cs[opt][length_key]["mean"]) for opt in OPTIMIZERS)
        holdout = [cells[source][f"{key}|adam|{n}|{d}"]["accuracy"] for n,d in
                   product((32, 128), DISTANCES)]
        transfer = " / ".join(fmt(100 * mean(h[i] for h in holdout)) + " %" for i in (1, 2))
        lines.append(f"| {label} | {cut} | {long_delta} | {transfer} |")
    lines.extend(("", "### Escala del gradiente y de la actualización", ""))
    def ratio(key, opt, arm1, arm0, n1=128, n0=32):
        means = [mean(r[key] for r in theory["init"] if (r["n"], r["opt"], r["arm"]) == (n,opt,arm))
                 for n,arm in ((n1,arm1),(n0,arm0))]
        return means[0] / means[1]
    lines.extend((
        "A distancia corta, el cociente largo/corto de normas medias es "
        f"**{fmt(ratio('grad', 'sgd', 'base', 'base'),3)}** para el gradiente de la marca, "
        f"{fmt(ratio('key_grad', 'sgd', 'base', 'base'),3)} para el gradiente de la proyección K compartida, "
        f"{fmt(ratio('update', 'sgd', 'base', 'base'),3)} para la actualización de marca con SGD y "
        f"{fmt(ratio('update', 'adam', 'base', 'base'),3)} con Adam. "
        "La razón largo/corto del diagnóstico señal/dispersión por ejemplo de la marca es "
        f"{fmt(ratio('signal_noise', 'sgd', 'base', 'base'),3)}. "
        "La amplificación aplicada a la marca en el contexto largo multiplica la norma de su primera "
        f"actualización por {fmt(ratio('update', 'sgd', 'modified', 'base', 128,128),3)} con SGD "
        f"y por {fmt(ratio('update', 'adam', 'modified', 'base', 128,128),3)} con Adam.",
        "",
        f"En el LSTM del piloto el cociente de normas a n=32 entre d=24 y d=4 fue "
        f"{fmt(data['pilot_gradient']['lstm|32|24'] / data['pilot_gradient']['lstm|32|4'],6)}. "
        "El control que altera solo el sesgo de olvido multiplicó la norma inicial a distancia larga "
        f"por {fmt(data['pilot_gradient']['forget2|32|24'] / data['pilot_gradient']['lstm|32|24'])}.",
        "",
        "Pasos del control determinista con un único margen entrenable y objetivo de masa 1/2.", "",
        "| N | SGD | Adam |", "|---:|---:|---:|"))
    scalar = {(r["n"], r["optimizer"]): r["steps"] for r in theory["scalar"]}
    for n in sorted({n for n, _ in scalar}):
        lines.append(f"| {n} | {scalar[n, 'sgd']} | {scalar[n, 'adam']} |")
    return "\n".join(lines)


def executive_metrics(data):
    s = data["contrasts"]
    return "\n".join([
        f"- **Más distractores, mismo salto.** Con tasas ajustadas por condición, el retraso "
        f"en pasos fue {contrast(s['adam']['base_length'])} con Adam y "
        f"{contrast(s['sgd']['base_length'])} con SGD.",
        f"- **Intervención sobre el gradiente de la marca.** Con tasa fija y sin tocar la pasada "
        f"hacia delante, el cambio en contexto largo fue {contrast(s['adam']['fixed_marker'])} "
        f"con Adam y {contrast(s['sgd']['fixed_marker'])} con SGD. El cambio con SGD recuperó "
        f"el {fmt(-100*s['sgd']['fixed_marker']['mean']/s['sgd']['fixed_length']['mean'])} % del retraso "
        "a tasa fija.",
        f"- **Recuperación asociativa.** El coste de añadir claves distractoras fue "
        f"{contrast(s['adam']['recall_length'])} con Adam y "
        f"{contrast(s['sgd']['recall_length'])} con SGD.",
        "",
        "Entre corchetes, IC percentiles del 95 % para diferencias emparejadas en pasos restringidos."
    ])


def section(path, content, write):
    raw = path.read_text()
    require(raw.count(START) == raw.count(STOP) == 1, f"{path.name}: each marker must appear once")
    opening, rest = raw.split(START)
    disk, closing = rest.split(STOP)
    expected = "\n\n" + content + "\n\n"
    if write:
        path.write_text(opening + START + expected + STOP + closing)
    else:
        require(disk == expected, f"{path.name}: numerical section differs from recomputation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate summary and report numerical blocks.")
    parser.add_argument("--replay", action="store_true", help="Repeat three CPU trainings.")
    args = parser.parse_args()
    summary = calculate_summary()
    theory = json.loads((OUT / "theory.json").read_text())
    actual = calculate()
    for name in theory.keys() | actual.keys():
        require(name in theory and name in actual and len(theory[name]) == len(actual[name]),
                f"Theory replay: coverage differs for {name}")
        for a, b in zip(theory[name], actual[name]):
            require(a.keys() == b.keys(), f"Theory replay: schema differs for {name}")
            for key, value in a.items():
                matches = math.isclose(value, b[key], rel_tol=1e-9, abs_tol=1e-13) if isinstance(value, float) else value == b[key]
                require(matches, f"Theory replay: {name}/{key}: {value} != {b[key]}")
    if args.write:
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    else:
        require(summary == json.loads((OUT / "summary.json").read_text()), "Summary differs")
    for name, body in (("REPORT_FINAL.md", report_metrics(summary, theory)),
                       ("EXECUTIVE_SUMMARY.md", executive_metrics(summary))):
        section(ROOT / name, body, args.write)
    c = summary["counts"]
    print(f"OK · pilot {c['pilot']} + {c['original']} + {c['sensitivity']} + {c['rate_sensitivity']}, "
          f"final {c['tune']} + {c['test']} + {c['fixed']} + {c['reverse']} + {c['mechanisms']} + {c['grid']} + {c['position']} corridas")
    print(f"OK · {len(summary['rates'])} tasas reconstruidas, semillas separadas, "
          "curvas y censura verificadas")
    print(f"OK · {sum(map(len, theory.values()))} controles float64 reproducidos, "
          "dos extractos de citas y cifras de ambos informes comprobados")
    if args.replay:
        replay()


if __name__ == "__main__":
    main()
