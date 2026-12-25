"""
Model izleme için girdi referansı üretir: eğitim hastalarında her değişkenin ondalık dilimleri ve ölçülme sıklığı.

Yalnızca EĞİTİM hastaları kullanılır. Ardından yöntem doğrulama hastalarında sınanır:
  - yanlış uyarı: aynı veriden rastgele 100 hastalık örneklerde "belirgin kayma" ne sıklıkta çıkıyor?
  - duyarlılık: yalnızca hastane A'dan üretilen referansa göre hastane B'de kayma görülüyor mu?

  py -3.10 scripts/girdi_referansi.py      → models/v5/input_reference.json
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import numpy as np
import pandas as pd

from features import CLINICAL_COLUMNS, clean
from monitoring import MIN_PATIENTS, MIN_VALUES, PSI_HIGH, bin_shares, psi
from train_v3 import split_patients

OUT = os.path.join(ROOT, 'models', 'v5', 'input_reference.json')


def build(df):
    ref = {}
    for c in CLINICAL_COLUMNS:
        v = df[c].dropna().to_numpy(float)
        if len(v) < 1000:
            continue
        edges = np.unique(np.quantile(v, np.arange(0.1, 1.0, 0.1)))
        ref[c] = {'edges': [round(float(e), 4) for e in edges], 'median': round(float(np.median(v)), 3),
                  'measured_share': round(len(v) / len(df), 4)}
        ref[c]['shares'] = [round(float(s), 5) for s in bin_shares(v, np.array(ref[c]['edges']))]
    return ref


def drifts(ref, df):
    out = {}
    for c, r in ref.items():
        rows = df[['Patient_ID', c]].dropna()
        if len(rows) >= MIN_VALUES and rows['Patient_ID'].nunique() >= MIN_PATIENTS:
            out[c] = psi(r['shares'], bin_shares(rows[c].to_numpy(float), r['edges']))
    return out


def main():
    df = clean(pd.read_csv(os.path.join(ROOT, 'data', 'train.csv')))
    parts = split_patients(df)
    train, val = (df[df['Patient_ID'].isin(parts[k])] for k in ('train', 'val'))
    ref = build(train)

    rng = np.random.default_rng(0)
    ids = val['Patient_ID'].unique()
    found = [d for _ in range(30) for d in drifts(ref, val[val['Patient_ID'].isin(rng.choice(ids, 100, replace=False))]).values()]
    false_alerts = float(np.mean([d >= PSI_HIGH for d in found]))
    other = drifts(build(train[train['Patient_ID'] < 100000]), val[val['Patient_ID'] >= 100000])
    shifted = {c: round(d, 2) for c, d in sorted(other.items(), key=lambda x: -x[1]) if d >= PSI_HIGH}

    out = {'source': 'PhysioNet 2019, eğitim hastaları', 'patients': int(train['Patient_ID'].nunique()), 'hours': int(len(train)),
           'validation': {'false_alert_rate_100_patients': round(false_alerts, 4), 'hospital_A_vs_B_shifted': shifted},
           'variables': ref}
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f'{len(ref)} değişken → {OUT}')
    print(f'Yanlış uyarı (100 hastalık 30 örnek, {len(found)} karşılaştırma): %{false_alerts * 100:.1f}')
    print(f'Hastane A referansı ↔ hastane B, belirgin kayma: {shifted}')


if __name__ == '__main__':
    main()
