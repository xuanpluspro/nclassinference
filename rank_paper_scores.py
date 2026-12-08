"""Rank BiMSeg's per-image advantage over the lowest-scoring baselines."""
import argparse
import csv
import math
from pathlib import Path


def scores(path):
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['sample']
            if key in result:
                raise ValueError(f'Duplicate sample {key}: {path}')
            fg = int(row['foreground_pixels'])
            value = float(row['miou_foreground']) if row['miou_foreground'] else None
            if fg and (value is None or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f'Invalid score for {key}: {path}')
            result[key] = (fg, value)
    if not result:
        raise ValueError(f'Empty scores: {path}')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bimseg', required=True, type=Path)
    p.add_argument('--baselines', nargs='+', required=True, metavar='NAME=CSV')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--top', type=int, default=8)
    p.add_argument('--worst', type=int, default=3)
    p.add_argument('--min-gap', type=float, default=.10)
    a = p.parse_args()
    if a.top < 1 or a.worst < 1 or not 0 <= a.min_gap <= 1:
        p.error('Invalid top, worst or min-gap')
    ours = scores(a.bimseg)
    baselines = {}
    for item in a.baselines:
        name, sep, path = item.partition('=')
        if not sep or not name or name in baselines or name == 'BiMSeg':
            p.error('Expected unique NAME=CSV items')
        model = scores(Path(path))
        if model.keys() != ours.keys() or any(model[k][0] != ours[k][0] for k in ours):
            raise ValueError(f'{name}: sample IDs or GT foreground counts differ')
        baselines[name] = model
    rows = []
    for key, (fg, value) in ours.items():
        if not fg:
            continue
        per_model = {name: model[key][1] for name, model in baselines.items()}
        worst = sorted(per_model, key=lambda name: (per_model[name], name))[:a.worst]
        gap = value - sum(per_model[name] for name in worst) / len(worst)
        rows.append((key, gap, value, worst, per_model))
    rows.sort(key=lambda row: (-row[1], -row[2], row[0]))
    selected = [row for row in rows if row[1] > 0 and row[1] >= a.min_gap][:a.top]
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output/'ranking.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample', 'gap_vs_worst_mean', 'BiMSeg', 'lowest_models', *baselines])
        for key, gap, value, worst, model in rows:
            writer.writerow([key, gap, value, ';'.join(worst), *model.values()])
    (a.output/'selected.txt').write_text(''.join(row[0]+'\n' for row in selected), encoding='utf-8')
    for i, name in enumerate(baselines, 1):
        (a.output/f'model_{i:02d}_selected.txt').write_text(
            ''.join(row[0]+'\n' for row in selected if name in row[3]), encoding='utf-8')
        print(f'model_{i:02d}_selected.txt -> {name}')
    print(f'Selected {len(selected)} / {len(rows)} images')


if __name__ == '__main__':
    main()
