#MiraBest dataset audit: counts, duplicate images and fold checks, no training
#Writes splits.csv and dataset_audit.json, exits with 1 if a check fails

#imports
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from MiraBest import MBFRConfident, MBFRUncertain
from splits import makeSplits, imageMd5s, writeSplitsCsv

committedDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'final_option2')


#Returns (images, labels, size of train batch) per subset, built the same way as in run_option2_final.py
def loadSubsets(dataDir, download=False):
    subsets = {}
    for name, cls in [('confident', MBFRConfident), ('uncertain', MBFRUncertain)]:
        tr = cls(dataDir, train=True, download=download)
        te = cls(dataDir, train=False, download=download)
        imgs = np.concatenate([tr.data[:, :, :, 0], te.data[:, :, :, 0]], axis=0)
        lbls = np.concatenate([np.array(tr.targets, dtype=np.int64), np.array(te.targets, dtype=np.int64)], axis=0)
        subsets[name] = (imgs, lbls, len(tr.data))
    return subsets


#Returns the number of FRI (0) and FRII (1) labels
def classCounts(lbls):
    return dict(FRI=int((lbls == 0).sum()), FRII=int((lbls == 1).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data/mirabest')
    parser.add_argument('--out-dir', default='results')
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    #Loading both subsets and hashing every image
    subsets = loadSubsets(args.data_dir, args.download)
    md5s = {name: imageMd5s(s[0]) for name, s in subsets.items()}
    checks = {}
    report = {}

    #Counting images, classes and duplicate hashes within each subset
    for name, (imgs, lbls, nTrain) in subsets.items():
        groups = {}
        for i, h in enumerate(md5s[name]):
            groups.setdefault(h, []).append(i)
        dups = [ids for ids in groups.values() if len(ids) > 1]
        report[name] = dict(n=len(imgs), n_train_batch=nTrain, n_test_batch=len(imgs) - nTrain,
                            classes=classCounts(lbls), duplicate_groups=dups)
        print(f'{name}: {len(imgs)} images ({nTrain} train batch, {len(imgs) - nTrain} test batch), '
              f'{classCounts(lbls)}, shape {imgs.shape[1:]} {imgs.dtype}, duplicate groups {dups}')
        checks[f'no duplicate images in {name}'] = len(dups) == 0
        checks[f'{name} images are 150x150 uint8'] = imgs.shape[1:] == (150, 150) and imgs.dtype == np.uint8
        checks[f'{name} labels are 0 or 1'] = set(np.unique(lbls).tolist()) <= {0, 1}
    checks['833 Confident galaxies'] = report['confident']['n'] == 833
    checks['389 Uncertain galaxies'] = report['uncertain']['n'] == 389

    #Checking no image is in both subsets and counting the unique hashes
    overlap = sorted(set(md5s['confident']) & set(md5s['uncertain']))
    nUnique = len(set(md5s['confident']) | set(md5s['uncertain']))
    report['confident_uncertain_overlap'] = overlap
    report['n_unique_md5'] = nUnique
    print(f'Confident/Uncertain overlap: {len(overlap)} images, unique hashes in total: {nUnique}')
    checks['no overlap between Confident and Uncertain'] = len(overlap) == 0
    checks['1222 unique hashes in total'] = nUnique == 1222

    #Making the 5 folds and checking roles, class balance and test-fold coverage
    lbls = subsets['confident'][1]
    splits = makeSplits(lbls)
    writeSplitsCsv(os.path.join(args.out_dir, 'splits.csv'), splits, lbls, md5s['confident'])
    testCount = np.zeros(len(lbls), dtype=int)
    disjoint = True
    balanced = True
    report['folds'] = []
    print('Per fold counts as n (FRI/FRII):')
    for fold, trIdx, vaIdx, teIdx in splits:
        testCount[teIdx] += 1
        allIdx = np.concatenate([trIdx, vaIdx, teIdx])
        disjoint &= len(set(allIdx.tolist())) == len(allIdx) == len(lbls)
        row = dict(fold=fold)
        for role, idx in [('train', trIdx), ('val', vaIdx), ('test', teIdx)]:
            row[role] = classCounts(lbls[idx])
            balanced &= abs(lbls[idx].mean() - lbls.mean()) < 0.02
        report['folds'].append(row)
        print(f'  fold {fold}: ' + ', '.join(f"{role} {len(idx)} ({row[role]['FRI']}/{row[role]['FRII']})"
                                            for role, idx in [('train', trIdx), ('val', vaIdx), ('test', teIdx)]))
    checks['train, val and test are disjoint and cover all 833 in every fold'] = disjoint
    checks['FRII fraction within 2 points of the overall fraction in every fold and role'] = balanced
    checks['each galaxy is in exactly one test fold'] = (testCount == 1).all()

    #Checking the committed 2B and Uncertain CSVs used the same folds and labels
    foldOf = np.zeros(len(lbls), dtype=int)
    for fold, _, _, teIdx in splits:
        foldOf[teIdx] = fold
    ref = pd.read_csv(os.path.join(committedDir, 'final_2b_galaxy_predictions.csv'), usecols=['galaxy_id', 'fold', 'label']).drop_duplicates()
    ids = ref['galaxy_id'].values
    checks['folds and labels match the committed 2B CSV'] = (len(ref) == len(lbls) and (foldOf[ids] == ref['fold'].values).all()
                                                             and (lbls[ids] == ref['label'].values).all())
    uncLbls = subsets['uncertain'][1]
    refU = pd.read_csv(os.path.join(committedDir, 'final_uncertain_galaxy_predictions.csv'), usecols=['galaxy_id', 'label']).drop_duplicates()
    checks['labels match the committed Uncertain CSV'] = (len(refU) == len(uncLbls)
                                                          and (uncLbls[refU['galaxy_id'].values] == refU['label'].values).all())

    #Printing and saving the results
    checks = {k: bool(v) for k, v in checks.items()}
    print('Checks:')
    for k, v in checks.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    report['checks'] = checks
    with open(os.path.join(args.out_dir, 'dataset_audit.json'), 'w') as f:
        json.dump(report, f, indent=2)
    print(f'Wrote splits.csv and dataset_audit.json to {args.out_dir}')
    return 0 if all(checks.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
