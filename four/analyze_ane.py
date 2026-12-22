"""Derive per-trial means, then report medians across rounds."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
groups = defaultdict(dict)
for name, depth, batch in [('base', 1, 1), ('deep4', 4, 1), ('deep8', 8, 1),
                           ('batch4', 1, 4), ('batch8', 1, 8), ('shared1', 1, 1), ('shared8', 1, 8),
                           ('repeat-shared8', 1, 8), ('repeat-batch8', 1, 8),
                           ('repeat-base', 1, 1)]:
    with (root / (name + '.csv')).open() as stream:
        for raw in csv.DictReader(stream):
            d = {k: float(v) for k, v in raw.items()}
            mask, callers, pause, trial = (int(d[k]) for k in ('mask','callers','pause_us','round'))
            key = (name, depth, batch, mask, callers, pause)
            n, sec = d['ane'], d['seconds']
            if trial in groups[key] or min(n, sec, d['ane_j'], d['ane_B']) <= 0:
                raise ValueError(raw)
            peers = sum(d[k] for k in ('cpu', 'amx', 'gpu'))
            if any(bool(d[k]) != bool(mask & (1 << i))
                   for i, k in enumerate(('cpu', 'amx', 'gpu', 'ane'))):
                raise ValueError(raw)
            wall, cpu, gap = (d[k]/n/1000 for k in ('wall_ns','thread_ns','gap_ns'))
            total = (peers+n*batch)/sec if depth == 1 else ""
            groups[key][trial] = (n/sec, n*batch*depth/sec, wall, cpu, wall-cpu, gap,
                                  d['ane_j']*1000/n, d['ane_B']/1e6/n, d['dcs_B']/1e9/sec,
                                  peers/sec, total)

if len(groups) != 48:
    raise ValueError("Expected 48 cases")
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow('model,depth,batch,mask,callers,pause_us,calls_s,products_s,wall_us,thread_us,off_thread_us,gap_us,ane_mJ_call,ane_MB_call,dcs_GB_s,other_products_s,combined_products_s,min_products_s,max_products_s'.split(','))
for key, trials in sorted(groups.items()):
    if set(trials) != {0, 1, 2}:
        raise ValueError(key)
    rates = [t[1] for t in trials.values()]
    medians = [statistics.median(col) for col in zip(*trials.values())]
    writer.writerow([*key, *(round(x, 3) if x != "" else "" for x in medians + [min(rates), max(rates)])])
