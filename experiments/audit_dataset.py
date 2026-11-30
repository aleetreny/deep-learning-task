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
    #--download only on the first run, to fetch the data into data/mirabest
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    outDir = 'results'
    os.makedirs(outDir, exist_ok=True)

    #Loading both subsets and hashing every image
    subsets = loadSubsets('data/mirabest', args.download)
    md5s = {name: imageMd5s(s[0]) for name, s in subsets.items()}
    checks = {}
    report = {}

    #Checking for duplicate images within each subset, this would leak galaxies across folds
    for name, (imgs, lbls, nTrain) in subsets.items():
        groups = {}
        for i, h in enumerate(md5s[name]):
            groups.setdefault(h, []).append(i)
        dups = [ids for ids in groups.values() if len(ids) > 1]
        report[name] = dict(n=len(imgs), classes=classCounts(lbls), duplicate_groups=dups)
        print(f'{name}: {len(imgs)} images, {classCounts(lbls)}, duplicate groups {dups}')
        checks[f'no duplicate images in {name}'] = len(dups) == 0

    #Checking no galaxy is in both subsets, so the Uncertain set is a clean held-out test
    overlap = sorted(set(md5s['confident']) & set(md5s['uncertain']))
    report['confident_uncertain_overlap'] = overlap
    print(f'Confident/Uncertain overlap: {len(overlap)} images')
    checks['no overlap between Confident and Uncertain'] = len(overlap) == 0

    #Making the 5 folds and checking every galaxy is tested exactly once
    lbls = subsets['confident'][1]
    splits = makeSplits(lbls)
    writeSplitsCsv(os.path.join(outDir, 'splits.csv'), splits, lbls, md5s['confident'])
    testCount = np.zeros(len(lbls), dtype=int)
    disjoint = True
    for fold, trIdx, vaIdx, teIdx in splits:
        testCount[teIdx] += 1
        allIdx = np.concatenate([trIdx, vaIdx, teIdx])
        #train, val and test must not share any galaxy and must cover all 833
        disjoint &= len(set(allIdx.tolist())) == len(allIdx) == len(lbls)
    checks['train, val and test are disjoint in every fold'] = disjoint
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
    with open(os.path.join(outDir, 'dataset_audit.json'), 'w') as f:
        json.dump(report, f, indent=2)
    print(f'Wrote splits.csv and dataset_audit.json to {outDir}')
    return 0 if all(checks.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
