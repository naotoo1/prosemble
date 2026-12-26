"""Compare two files of ``run.py``: the last release and the new version.

Prints a Markdown report. The exit code is 1 when a model is gone, stops
with an error in the new version, or is worse and not listed in the file
of ``--accepted``. That file has one line per model and dataset, followed by
the reason: ``SLNG iris the reason``.

Both versions use the same seeds and the same splits, so the scores are
compared pair by pair. A model is called worse (or better) on a dataset when
the mean difference is more than ``--margin`` and more than twice its
standard error. This marks what a person should look at; it is not a
significance test over all the comparisons.
"""

import argparse
import json
import sys

import numpy as np


def read(path):
    with open(path) as lines:
        return {(row['model'], row['dataset']): row for row in map(json.loads, lines)}


def read_accepted(path):
    with open(path) as lines:
        rows = [line.split(None, 2) for line in lines
                if line.strip() and not line.startswith('#')]
    for row in rows:
        if len(row) != 3:
            raise ValueError(f'{path}: a line needs a model, a dataset and a reason: {row}')
    return {(model, dataset): reason.strip() for model, dataset, reason in rows}


def compare(old, new, margin=0.03, accepted=None):
    """Sort the results into ``{group: [row, ...]}``."""
    accepted = accepted or {}
    groups = {name: [] for name in (
        'gone', 'new error', 'worse', 'worse, accepted', 'better', 'error in both', 'error fixed',
        'new model', 'same')}
    for key in sorted(old.keys() | new.keys()):
        if key not in new:
            groups['gone'].append((*key, ''))
        elif key not in old:
            # a new model has nothing to compare with, but it has to run
            error = new[key]['error']
            groups['new error' if error else 'new model'].append((*key, error or ''))
        elif new[key]['error']:
            groups['error in both' if old[key]['error'] else 'new error'].append(
                (*key, new[key]['error']))
        elif old[key]['error']:
            groups['error fixed'].append((*key, old[key]['error']))
        else:
            before, after = np.array(old[key]['scores']), np.array(new[key]['scores'])
            if len(before) != len(after):
                raise ValueError(f'{key}: the two runs have different numbers of seeds')
            difference = after - before
            mean = difference.mean()
            error = (difference.std(ddof=1) / np.sqrt(len(difference))
                     if len(difference) > 1 else 0.0)
            clear = abs(mean) > margin and abs(mean) > 2 * error
            group = 'same' if not clear else 'worse' if mean < 0 else 'better'
            text = f'{before.mean():.3f} -> {after.mean():.3f} ({mean:+.3f} ± {error:.3f})'
            if group == 'worse' and key in accepted:
                group, text = 'worse, accepted', f'{text}: {accepted[key]}'
            groups[group].append((*key, text))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('old')
    parser.add_argument('new')
    parser.add_argument('--margin', type=float, default=0.03)
    parser.add_argument('--accepted', help='file with the accepted changes')
    args = parser.parse_args()
    groups = compare(read(args.old), read(args.new), args.margin,
                     read_accepted(args.accepted) if args.accepted else None)
    print('| Result | Model and dataset pairs |\n|---|---|')
    for name, rows in groups.items():
        print(f'| {name} | {len(rows)} |')
    for name, rows in groups.items():
        if rows and name not in ('same', 'new model'):
            print(f'\n**{name}**\n\n| Model | Dataset | |\n|---|---|---|')
            for row in rows:
                print('| ' + ' | '.join(row) + ' |')
    if any(groups[name] for name in ('gone', 'new error', 'error in both', 'worse')):
        sys.exit(1)


if __name__ == '__main__':
    main()
