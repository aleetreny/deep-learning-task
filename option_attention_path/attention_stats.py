#Statistics and figures for the attention path-length study
#Loads saved runs, compares conditions by paired bootstrap, and plots the results
#Run from this directory: python attention_stats.py

#imports
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
threshold = 0.90
budget = 1000
seeds = [4201, 4202, 4203, 4204, 4205, 4206, 4207, 4208, 4209, 4210]
fixedDir = ROOT / 'results' / 'final' / 'fixed'
mechanismsDir = ROOT / 'results' / 'final' / 'mechanisms'
theoryPath = ROOT / 'results' / 'final' / 'theory.json'
gradientsPath = ROOT.parent / 'transformer' / 'results' / 'gradients.csv'
figDir = ROOT / 'results'
steps = list(range(0, 1001, 25))


#Returns the step when first reaches the threshold for two checks in a row
def stepsToThreshold(curve):
    for i in range(len(curve) - 1):
        thisAccuracy = curve[i][1]
        nextAccuracy = curve[i + 1][1]
        if thisAccuracy >= threshold and nextAccuracy >= threshold:
            return curve[i + 1][0], True
    # Threshold not reached so return budget
    return budget, False


#Loads every run as config plus the steps to threshold
def loadRuns(folder):
    runs = []
    for path in sorted(Path(folder).glob('*.json')):
        data = json.loads(path.read_text())

        #Adding the learning time onto the run's config
        time, event = stepsToThreshold(data['curve'])
        run = data['config']
        run['time'] = time
        run['event'] = event
        runs.append(run)
    return runs


#Returns the time of the one run matching a condition and seed
def timeFor(runs, seed, condition):
    for run in runs:
        if run['seed'] == seed and all(run[k] == v for k, v in condition.items()):
            return run['time']
    raise KeyError(f'no single run for seed {seed} and {condition}')


#Finds the paired difference between two conditions with a 95% bootstrap interval over seeds
def pairedContrast(runs, conditionA, conditionB):
    #Finding the difference for each seed
    diffs = []
    for seed in seeds:
        diffs.append(timeFor(runs, seed, conditionA) - timeFor(runs, seed, conditionB))
    diffs = np.array(diffs)

    #Bootstrapping seed differences and taking the mean each time
    rng = np.random.default_rng(0)
    means = []
    for _ in range(20000):
        sample = rng.choice(diffs, size=len(diffs), replace=True)
        means.append(sample.mean())
    low, high = np.quantile(means, [0.025, 0.975])
    return dict(delta=diffs.mean(), low=low, high=high)


#Returns the fraction of seeds still below the threshold at each step
def survival(folder, condition):
    #Collecting the accuracy curve of every run under this condition
    curves = []
    for path in sorted(Path(folder).glob('*.json')):
        data = json.loads(path.read_text())
        if all(data['config'][k] == v for k, v in condition.items()):
            curves.append([point[1] for point in data['curve']])

    #Finding the fraction of curves still below the threshold
    fraction = []
    for i in range(len(steps)):
        belowCount = 0
        for curve in curves:
            if max(curve[:i + 1]) < threshold:
                belowCount += 1
        fraction.append(belowCount / len(curves))
    return fraction

#Plots the fraction of unsolved seeds against step for short and long contexts
def figureLearning():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for i, optimizer in enumerate(('adam', 'sgd')):
        axes[i].plot(steps, survival(fixedDir, dict(arm='base', opt=optimizer, n=32, d=4)), color='C0', label='n=32')
        axes[i].plot(steps, survival(fixedDir, dict(arm='base', opt=optimizer, n=128, d=4)), color='C3', label='n=128')
        axes[i].set_title(optimizer)
        axes[i].set_xlabel('step')
        axes[i].legend()
    axes[0].set_ylabel('fraction of seeds unsolved')
    fig.tight_layout()
    fig.savefig(figDir / 'fig_learning.pdf')


#Plots the paired contrast and its 95% interval for each
def figureContrasts(runs):
    labels = ['distractors, Adam', 'distractors, SGD', 'marker boost, SGD']
    contrasts = [
        pairedContrast(runs, dict(arm='base', opt='adam', n=128, d=4), dict(arm='base', opt='adam', n=32, d=4)),
        pairedContrast(runs, dict(arm='base', opt='sgd', n=128, d=4), dict(arm='base', opt='sgd', n=32, d=4)),
        pairedContrast(runs, dict(arm='marker', opt='sgd', n=128, d=4), dict(arm='base', opt='sgd', n=128, d=4)),
    ]

    fig, axis = plt.subplots(figsize=(6, 3.5))
    #One bar per contrast, with the interval as the error bar
    for i in range(len(contrasts)):
        c = contrasts[i]
        axis.barh(i, c['delta'], xerr=[[c['delta'] - c['low']], [c['high'] - c['delta']]], color='C0')
    axis.set_yticks(range(len(labels)))
    axis.set_yticklabels(labels)
    axis.axvline(0, color='black', linewidth=0.8)
    axis.set_xlabel('change in steps to threshold')
    fig.tight_layout()
    fig.savefig(figDir / 'fig_contrasts.pdf')


#Plotting the scalar figures
def figureScalar():
    scalar = json.loads(theoryPath.read_text())['scalar']
    fig, axis = plt.subplots(figsize=(5, 3.5))
    for optimizer, colour in (('sgd', 'C3'), ('adam', 'C0')):
        #Collecting the number of keys and the steps for this optimiser
        keys = []
        times = []
        for row in scalar:
            if row['optimizer'] == optimizer:
                keys.append(row['n'])
                times.append(row['steps'])
        axis.plot(keys, times, marker='o', color=colour, label=optimizer)
    axis.set_xlabel('number of keys')
    axis.set_ylabel('steps to half the mass on the target')
    axis.legend()
    fig.tight_layout()
    fig.savefig(figDir / 'fig_scalar.pdf')


#Returns the mean long to short ratio of a gradient column over the seeds
def gradientRatio(rows, optimizer, column):
    ratios = []
    for seed in seeds:
        #Finding the short and long base rows for this seed and optimiser
        short = None
        long = None
        for row in rows:
            if row['seed'] == seed and row['opt'] == optimizer and row['arm'] == 'base':
                if row['n'] == 32:
                    short = row
                if row['n'] == 128:
                    long = row
        ratios.append(long[column] / short[column])
    return np.mean(ratios)


#Plots the long to short ratio of each first step quantity against the dilution line
def figureGradients(rows):
    columns = ['weight', 'grad', 'key_grad', 'update']
    labels = ['attention', 'marker grad', 'key grad', 'update']
    dilution = 33 / 129

    fig, axis = plt.subplots(figsize=(6, 3.5))
    #One pair of bars per quantity, Adam and SGD side by side
    positions = np.arange(len(columns))
    adam = [gradientRatio(rows, 'adam', c) for c in columns]
    sgd = [gradientRatio(rows, 'sgd', c) for c in columns]
    axis.bar(positions - 0.2, adam, width=0.4, color='C0', label='adam')
    axis.bar(positions + 0.2, sgd, width=0.4, color='C3', label='sgd')
    axis.axhline(dilution, color='black', linestyle='dotted', linewidth=0.8)
    axis.axhline(1, color='gray', linestyle='dashed', linewidth=0.8)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)
    axis.set_ylabel('long / short')
    axis.legend()
    fig.tight_layout()
    fig.savefig(figDir / 'fig_gradients.pdf')


#Loads the gradient rows as numbers
def loadGradients(path):
    rows = []
    with Path(path).open() as handle:
        for row in csv.DictReader(handle):
            rows.append(dict(seed=int(row['seed']), n=int(row['n']), opt=row['opt'], arm=row['arm'],
                weight=float(row['weight']), grad=float(row['grad']), key_grad=float(row['key_grad']),
                update=float(row['update'])))
    return rows


if __name__ == '__main__':
    #The base attention runs are in fixed, the chrono and boost runs are in mechanisms
    runs = loadRuns(fixedDir) + loadRuns(mechanismsDir)

    #Adding distractors and increasing distance, for each optimiser
    for optimizer in ('adam', 'sgd'):
        print(f'Optimiser: {optimizer}')
        #Varying d and fixing n
        for d in (4, 24):
            c = pairedContrast(runs, dict(arm='base', opt=optimizer, n=128, d=d), dict(arm='base', opt=optimizer, n=32, d=d))
            print(f'd={d}: {c["delta"]:.1f} [{c["low"]:.1f}, {c["high"]:.1f}]')
        #Varying n and fixing d
        for n in (32, 128):
            c = pairedContrast(runs, dict(arm='base', opt=optimizer, n=n, d=24), dict(arm='base', opt=optimizer, n=n, d=4))
            print(f'n={n}: {c["delta"]:.1f} [{c["low"]:.1f}, {c["high"]:.1f}]')

    #Chrono initialisation against the standard LSTM at the long distance, for each optimiser
    for optimizer in ('adam', 'sgd'):
        c = pairedContrast(runs, dict(arm='chrono', opt=optimizer, n=32, d=24), dict(arm='lstm', opt=optimizer, n=32, d=24))
        print(f'chrono minus LSTM, d=24 ({optimizer}): {c["delta"]:.1f} [{c["low"]:.1f}, {c["high"]:.1f}]')

    #Boosting the marker gradient against the distractor delay, for each optimiser
    for optimizer in ('adam', 'sgd'):
        boost = pairedContrast(runs, dict(arm='marker', opt=optimizer, n=128, d=4), dict(arm='base', opt=optimizer, n=128, d=4))
        delay = pairedContrast(runs, dict(arm='base', opt=optimizer, n=128, d=4), dict(arm='base', opt=optimizer, n=32, d=4))
        print(f'marker boost, long context ({optimizer}): {boost["delta"]:.1f} [{boost["low"]:.1f}, {boost["high"]:.1f}]')
        print(f'rescued fraction ({optimizer}): {100 * -boost["delta"] / delay["delta"]:.1f}%')

    #The long to short ratio of each first step quantity, against the dilution line
    gradients = loadGradients(gradientsPath)
    for optimizer in ('adam', 'sgd'):
        for column in ('weight', 'grad', 'key_grad', 'update'):
            print(f'{optimizer} {column}: {gradientRatio(gradients, optimizer, column):.3f}')

    #Plotting the figures
    figureLearning()
    figureContrasts(runs)
    figureScalar()
    figureGradients(gradients)
