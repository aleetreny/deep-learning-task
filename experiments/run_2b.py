#MiraBest 2B: trains all six models on the 5 folds over three seeds and tests on the Uncertain set
#Uses the existing training and evaluation code, saves checkpoints for Member 4 and CSVs for Member 5

#imports
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_option2_final as r2f
from run_option2_final import (VanillaLeNetCtrl, DNSteerableLeNetFinal, to_raw_01, to_norm_tensor,
                               precompute_d16_orbits_pil, train_with_curves, evaluate_per_galaxy)
from run_p1_controls import DNSteerableLeNetExtended
from splits import makeSplits, imageMd5s, writeSplitsCsv, addSeedMd5
from audit_dataset import loadSubsets

#The six models with the same constructor arguments as the original 2B runs (all trained with lr 1e-3)
modelSpecs = {
    'Vanilla_Ctrl_O2_Blur': (VanillaLeNetCtrl, dict(imsize=150)),
    'D4_Flatten': (DNSteerableLeNetFinal, dict(N=4, imsize=150, head_type='flatten')),
    'D4_GAP': (DNSteerableLeNetFinal, dict(N=4, imsize=150, head_type='gap')),
    'D4_Global6Stat': (DNSteerableLeNetFinal, dict(N=4, imsize=150, head_type='global6stat')),
    'D4_OrbitPerm_K6': (DNSteerableLeNetExtended, dict(N=4, imsize=150, head_type='orbitperm', n_rings=6)),
    'D4_Radial_K6': (DNSteerableLeNetFinal, dict(N=4, imsize=150, head_type='radial', n_rings=6)),
}
lr = 1e-3


#Returns the requested device, falling back to the cpu if it is missing or does not work
def pickDevice(name='auto'):
    for dev in (['cuda', 'mps'] if name == 'auto' else [name]):
        if dev == 'cpu':
            break
        available = torch.cuda.is_available() if dev == 'cuda' else torch.backends.mps.is_available()
        if not available:
            continue
        #Checking the device actually runs something, old gpu drivers can fail here
        try:
            torch.ones(2, device=dev).sum().item()
            return torch.device(dev)
        except Exception as e:
            print(f'{dev} found but not usable ({e})')
    return torch.device('cpu')


#Returns the checkpoint path for one trained model
def checkpointPath(outDir, model, fold, seed):
    return os.path.join(outDir, 'checkpoints', f'{model}_fold{fold}_seed{seed}.pt')


#Returns (model in eval mode, checkpoint dict) rebuilt from a run_2b checkpoint
def loadCheckpoint(path, device='cpu'):
    ckpt = torch.load(path, map_location='cpu')
    cls, kwargs = modelSpecs[ckpt['model']]
    model = cls(**kwargs)
    #e2cnn only has its expanded filter buffers in eval mode, so eval has to come before loading
    model.eval()
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device).eval(), ckpt


#Returns the rows of a CSV as a list of dicts, or an empty list if it is not there yet
def loadRows(path):
    return pd.read_csv(path).to_dict('records') if os.path.exists(path) else []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', choices=list(modelSpecs), default=list(modelSpecs))
    parser.add_argument('--folds', nargs='+', type=int, choices=range(5), default=list(range(5)))
    parser.add_argument('--seed-offsets', nargs='+', type=int, default=[0, 1000, 2000])
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
    parser.add_argument('--out-dir', default='results/2b')
    parser.add_argument('--data-dir', default='data/mirabest')
    parser.add_argument('--no-checkpoints', action='store_true')
    args = parser.parse_args()
    #The shared training code reads the device from run_option2_final
    r2f.DEVICE = pickDevice(args.device)
    print(f'Using {r2f.DEVICE}')
    os.makedirs(os.path.join(args.out_dir, 'checkpoints'), exist_ok=True)

    #Loading the Confident and Uncertain galaxies and hashing every image
    subsets = loadSubsets(args.data_dir)
    confImgs, confLbls, _ = subsets['confident']
    uncImgs, uncLbls, _ = subsets['uncertain']
    confIds = np.arange(len(confImgs), dtype=np.int64)
    uncIds = np.arange(len(uncImgs), dtype=np.int64)
    confMd5 = imageMd5s(confImgs)
    uncMd5 = imageMd5s(uncImgs)

    #Precomputing the normalised images and the 32 resampled views once (about 3.5 GB of memory)
    t0 = time.time()
    conf01 = to_raw_01(confImgs)
    confNorm = to_norm_tensor(conf01, pad_to_151=False)
    confViews = precompute_d16_orbits_pil(confImgs, pad_to_151=False)
    uncNorm = to_norm_tensor(to_raw_01(uncImgs), pad_to_151=False)
    uncViews = precompute_d16_orbits_pil(uncImgs, pad_to_151=False)
    print(f'Precomputed the resampled views in {time.time() - t0:.0f}s')

    #Making the shared folds and saving them for Member 4
    splits = makeSplits(confLbls)
    writeSplitsCsv(os.path.join(args.out_dir, 'splits.csv'), splits, confLbls, confMd5)

    #Loading anything already written so a stopped run carries on where it left off
    names = ['predictions_2b', 'predictions_uncertain', 'best_epochs', 'curves']
    paths = {n: os.path.join(args.out_dir, f'{n}.csv') for n in names}
    tables = {n: loadRows(paths[n]) for n in names}
    done = set.intersection(*[set((r['model'], r['fold'], r['seed']) for r in tables[n]) for n in names])

    for offset in args.seed_offsets:
        for fold, trIdx, vaIdx, teIdx in splits:
            if fold not in args.folds:
                continue
            seed = offset + fold * 10 + 1
            for name in args.models:
                ckptFile = checkpointPath(args.out_dir, name, fold, seed)
                if (name, fold, seed) in done and (args.no_checkpoints or os.path.exists(ckptFile)):
                    print(f'Skipping {name} fold {fold} seed {seed}, already done')
                    continue
                t0 = time.time()

                #Training end to end with the 2B settings, keeping the epoch with the lowest validation loss
                torch.manual_seed(seed)
                cls, kwargs = modelSpecs[name]
                model = cls(**kwargs).to(r2f.DEVICE)
                model, bestEp, bestLoss, curves = train_with_curves(
                    model, conf01[trIdx], confLbls[trIdx], confNorm[vaIdx], confLbls[vaIdx],
                    epochs=args.epochs, lr=lr, seed=seed, pad_to_151=False)
                if not args.no_checkpoints:
                    model.eval()
                    torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                                    model=name, fold=fold, seed=seed, seed_offset=offset, epochs=args.epochs, lr=lr,
                                    best_epoch=bestEp, best_val_loss=bestLoss, train_ids=trIdx.tolist(),
                                    val_ids=vaIdx.tolist(), test_ids=teIdx.tolist()), ckptFile)

                #Testing on the held-out fold and on the 389 Uncertain galaxies (canonical, 8 D4 views, 32 resampled views)
                testRecs, summary = evaluate_per_galaxy(model, confIds[teIdx], fold, name, 'end_to_end',
                                                        confNorm[teIdx], confViews[teIdx], confLbls[teIdx])
                uncRecs, _ = evaluate_per_galaxy(model, uncIds, fold, name, 'end_to_end', uncNorm, uncViews, uncLbls)
                addSeedMd5(testRecs, seed, confMd5)
                addSeedMd5(uncRecs, seed, uncMd5)
                for r in testRecs + uncRecs:
                    r['seed_offset'] = offset
                for c in curves:
                    c.update(fold=fold, model=name, seed=seed, seed_offset=offset)
                best = [dict(fold=fold, model=name, best_epoch=bestEp, best_val_loss=bestLoss, seed=seed, seed_offset=offset)]

                #Replacing any rows left from an earlier attempt at this run, then rewriting the CSVs
                for n, newRows in zip(names, [testRecs, uncRecs, best, curves]):
                    tables[n] = [r for r in tables[n] if (r['model'], r['fold'], r['seed']) != (name, fold, seed)] + newRows
                    pd.DataFrame(tables[n]).to_csv(paths[n], index=False)
                print(f"{name} fold {fold} seed {seed}: test acc {summary['acc']:.3f}, "
                      f'best epoch {bestEp}, {time.time() - t0:.0f}s')

    #Printing the test accuracy of each model for each seed offset
    df = pd.DataFrame(tables['predictions_2b'])
    if len(df):
        print(df.groupby(['model', 'seed_offset'])['correct'].mean().unstack().round(4).to_string())


if __name__ == '__main__':
    main()
