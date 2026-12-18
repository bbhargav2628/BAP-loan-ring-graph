#!/usr/bin/env python3
"""PS-02 One Person, Many Phones: BASELINE entry from the starter kit.

It only shows the input and output format. It links applications that share a device, SIM or payout account and
flags any group of three or more, which misses every ring that disguises itself. Replace it with your own detector.

    python run.py --input applications.csv --output scores.csv
"""
import argparse
import csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    with open(a.input, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))

    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first_seen = {}
    for i, r in enumerate(rows):
        for field in ('device_id', 'sim_hash', 'payout_account_hash'):
            key = (field, r[field])
            if key in first_seen:
                parent[find(i)] = find(first_seen[key])
            else:
                first_seen[key] = i

    groups = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)

    with open(a.output, 'w', newline='', encoding='utf-8') as out:
        w = csv.writer(out)
        w.writerow(['application_id', 'fraud_score', 'ring_id'])
        for i, r in enumerate(rows):
            g = groups[find(i)]
            size = len(g)
            ring = 'G%05d' % min(g) if size >= 3 else ''
            w.writerow([r['application_id'], '%.4f' % min(1.0, (size - 1) / 10), ring])


if __name__ == '__main__':
    main()
