#Compare runs: checks a new predictions CSV against the group's committed results
#Matches galaxies on model, trunk_source, fold and galaxy_id

#imports
import os
import sys
import argparse
import pandas as pd

committedDir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'final_option2')
key = ['model', 'trunk_source', 'fold', 'galaxy_id']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('new')
    parser.add_argument('--ref', nargs='+', default=[os.path.join(committedDir, 'final_2b_galaxy_predictions.csv'),
                                                     os.path.join(committedDir, 'p1_2b_orbitperm_predictions.csv')])
    #Seed offset 0 is the one the committed 2B results used
    parser.add_argument('--seed-offset', type=int, default=0)
    args = parser.parse_args()

    #Loading both runs and keeping one seed offset if asked
    new = pd.read_csv(args.new)
    ref = pd.concat([pd.read_csv(p) for p in args.ref], ignore_index=True)
    if args.seed_offset is not None:
        if 'seed_offset' in new.columns:
            new = new[new['seed_offset'] == args.seed_offset]
        if 'seed_offset' in ref.columns:
            ref = ref[ref['seed_offset'] == args.seed_offset]
    if new.duplicated(key).any() or ref.duplicated(key).any():
        sys.exit('Some galaxies appear more than once per model and fold, pick one seed with --seed-offset')

    #Matching the galaxies and comparing each model
    both = new.merge(ref, on=key, suffixes=('New', 'Ref'))
    if len(both) == 0:
        sys.exit('No matching rows between the two runs')
    rows = []
    for (model, trunk), g in both.groupby(['model', 'trunk_source'], sort=False):
        rows.append(dict(model=model, trunk_source=trunk, n=len(g),
                         acc_new=100 * g['correctNew'].mean(), acc_ref=100 * g['correctRef'].mean(),
                         d4_flips_new=int(g['d4_flippedNew'].sum()), d4_flips_ref=int(g['d4_flippedRef'].sum()),
                         d16_flips_new=int(g['d16_flippedNew'].sum()), d16_flips_ref=int(g['d16_flippedRef'].sum()),
                         same_pred_pct=100 * (g['can_predNew'] == g['can_predRef']).mean(),
                         mean_abs_margin_diff=(g['can_marginNew'] - g['can_marginRef']).abs().mean()))

    #Printing the comparison table
    pd.set_option('display.width', 200)
    print(f'Matched {len(both)} rows (new has {len(new)}, reference has {len(ref)})')
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f'{v:.2f}'))


if __name__ == '__main__':
    main()
