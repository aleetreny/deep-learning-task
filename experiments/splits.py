#MiraBest splits: the shared 5 folds and image hashes
#Same seeds as the split in run_option2_final.py so the folds match the committed results

#imports
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


#Returns (fold, trainIdx, valIdx, testIdx) for each of the 5 folds, indexing the 833 Confident galaxies
def makeSplits(labels):
    labels = np.asarray(labels)
    #Sklearn only uses X for its length, so a dummy array gives the same folds as the images
    X = np.zeros((len(labels), 1))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = []
    for fold, (trValIdx, testIdx) in enumerate(skf.split(X, labels)):
        #Taking 18% of the training folds as the validation set
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=100 + fold)
        subTr, subVa = next(sss.split(X[trValIdx], labels[trValIdx]))
        splits.append((fold, trValIdx[subTr], trValIdx[subVa], testIdx))
    return splits


#Returns the md5 hash of each raw uint8 image
def imageMd5s(imgs):
    return [hashlib.md5(im.tobytes()).hexdigest() for im in imgs]


#Writes one row per galaxy per fold with its role (train, val or test)
def writeSplitsCsv(path, splits, labels, md5s):
    rows = []
    for fold, trIdx, vaIdx, teIdx in splits:
        role = np.empty(len(labels), dtype=object)
        role[trIdx] = 'train'
        role[vaIdx] = 'val'
        role[teIdx] = 'test'
        for i in range(len(labels)):
            rows.append(dict(galaxy_id=i, md5=md5s[i], label=int(labels[i]), fold=fold, role=role[i]))
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


#Adds seed and md5 as the last two columns of each per-galaxy record
def addSeedMd5(records, seed, md5s):
    for r in records:
        r['seed'] = int(seed)
        r['md5'] = md5s[r['galaxy_id']]
    return records
