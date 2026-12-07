"""Compute classification metrics and paired comparisons on frozen IDs."""
import argparse
import math
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from common import CLASSES, CONFIG, dataset, read_csv, read_json, select_targets, write_json


def prediction(row, classes):
    if row and row['stato'] == 'valido' and row['classe_predetta'] in classes:
        return row['classe_predetta']
    return 'FAIL'


def metrics(targets, predictions, classes):
    matrix = {c: {k: 0 for k in classes + ['FAIL']} for c in classes}
    for row in targets:
        matrix[row['classe']][prediction(predictions.get(row['id']), classes)] += 1
    per_class = {}
    for c in classes:
        tp = matrix[c][c]
        support = sum(matrix[c].values())
        predicted = sum(matrix[k][c] for k in classes)
        precision = tp / predicted if predicted else 0
        recall = tp / support if support else 0
        f1 = 2 * tp / (support + predicted) if support + predicted else 0
        per_class[c] = dict(support=support, precision=precision, recall=recall, f1=f1)
    n = len(targets)
    correct = sum(matrix[c][c] for c in classes)
    valid = n - sum(matrix[c]['FAIL'] for c in classes)
    attempted = sum(r['id'] in predictions for r in targets)
    return dict(n=n, attempted=attempted, complete=attempted == n, valid=valid, correct=correct,
                accuracy=correct / n if n else None,
                macro_f1=mean(r['f1'] for r in per_class.values()),
                balanced_accuracy=mean(r['recall'] for r in per_class.values()),
                per_class=per_class, confusion_matrix=matrix)


def mcnemar(targets, a, b, classes):
    counts = Counter((prediction(a[r['id']], classes) == r['classe'],
                      prediction(b[r['id']], classes) == r['classe']) for r in targets)
    gain, loss = counts[False, True], counts[True, False]
    n = gain + loss
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n) if n else 1.
    return dict(n=len(targets), corrected=gain, new_errors=loss, p_exact=p,
                delta_pp=100 * (gain-loss) / len(targets))


def read_run(folder):
    manifest = read_json(folder / 'manifest.json')
    e = manifest['experiment']
    registered = {x['key']: x for x in read_json(CONFIG / 'experiments.json')}
    if registered.get(e['key']) != e:
        raise ValueError('Experiment not registered')
    rows = read_csv(folder / 'predictions.csv')
    predictions = {r['attachment_id']: r for r in rows}
    ids = set(manifest['ids'])
    if len(predictions) != len(rows) or not set(predictions) <= ids:
        raise ValueError('Duplicate or unplanned predictions')
    targets = [r for r in select_targets(e) if r['id'] in ids]
    if len(targets) != len(ids):
        raise ValueError('Invalid target IDs')
    for r in targets:
        if r['id'] in predictions and predictions[r['id']]['classe_vera'] != r['classe']:
            raise ValueError('Ground truth mismatch')
    return e, targets, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Run directory containing manifest.json and predictions.csv')
    parser.add_argument('--compare', type=Path, help='Previous run (baseline)')
    parser.add_argument('--scope', choices=['full', 'outside-pilot', 'balanced', 'common-htr'], default='outside-pilot')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    e, rows, b = read_run(args.run)
    classes = CLASSES[e['classes']]
    data = dataset()
    if args.scope in ('outside-pilot', 'common-htr'):
        rows = [r for r in rows if r['id'] not in data['pilot_ids']]
    if args.scope == 'common-htr':
        rows = [r for r in rows if r['htr_sha'] is not None]
    if args.scope == 'balanced':
        if e['classes'] != 2:
            raise ValueError('Balanced subset is binary only')
        rows = [r for r in rows if r['id'] in data['binary_ids']]
    report = {'experiment': e['key'], 'scope': args.scope}
    if args.compare:
        old, old_rows, a = read_run(args.compare)
        if old['classes'] != e['classes']:
            raise ValueError('Different classification tasks')
        common = {r['id'] for r in old_rows}
        rows = [r for r in rows if r['id'] in common]
        if not rows or any(r['id'] not in a or r['id'] not in b for r in rows):
            raise ValueError('Paired comparison requires a nonempty completed common subset')
        report.update(baseline=old['key'], baseline_metrics=metrics(rows, a, classes),
                      comparison=mcnemar(rows, a, b, classes))
    if not rows:
        raise ValueError('Empty evaluation subset')
    report['metrics'] = metrics(rows, b, classes)
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
