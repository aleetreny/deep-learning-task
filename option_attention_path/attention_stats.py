#Statistics and figures for the attention path-length study
#Loads saved runs, compares conditions by paired bootstrap, and plots the results

#imports
import os
import json
import numpy as np
import matplotlib.pyplot as plt

threshold = 0.90
budget = 1000
seeds = [4201, 4202, 4203, 4204, 4205, 4206, 4207, 4208, 4209, 4210]
fixedDir = 'option_attention_path/results/final/fixed'
mechanismsDir = 'option_attention_path/results/final/mechanisms'
theoryPath = 'option_attention_path/results/final/theory.json'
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
    for name in sorted(os.listdir(folder)):
        data = json.loads(open(f'{folder}/{name}').read())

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
    for name in sorted(os.listdir(folder)):
        data = json.loads(open(f'{folder}/{name}').read())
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
    fig.savefig('fig_learning.pdf')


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
    fig.savefig('fig_contrasts.pdf')


#Plotting the scalar figures
def figureScalar():
    scalar = json.loads(open(theoryPath).read())['scalar']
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
    fig.savefig('fig_scalar.pdf')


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

    #Plotting the figures
    figureLearning()
    figureContrasts(runs)
    figureScalar()
