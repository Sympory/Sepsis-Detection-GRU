"""
Model izleme: dağılım kayması ve gerçek başarı
==============================================

Hastaneler arası test, modelin başka bir hastanede zayıfladığını gösterdi (ROC-AUC ~0,78). Canlı kullanımda bunu
erken görmek için iki şey izlenir:

1. Dağılım kayması — girilen değerler eğitim verisine benziyor mu? Her değişken için PSI (Population Stability Index):
       PSI = Σ (canlı oran − eğitim oranı) · ln(canlı oran / eğitim oranı)
   < 0,10 benzer · 0,10–0,25 orta kayma · ≥ 0,25 belirgin kayma. Az veride PSI rastgele yükselir; bu yüzden en az
   MIN_VALUES ölçüm ve MIN_PATIENTS hasta yoksa değerlendirme yapılmaz.
2. Gerçek başarı — taburcuda işaretlenen sonuçlara göre kaç sepsis hastası başlangıçtan önce uyarı aldı, sepsis olmayan
   kaç hasta yanlış alarm aldı. Yeterli hasta birikene kadar yalnızca sayılar gösterilir.

Sonuçlar toplamdır; hasta veya personel bilgisi içermez. Referans: models/v5/input_reference.json
(scripts/girdi_referansi.py yalnızca eğitim hastalarından üretir).
"""

import json
import os
from datetime import datetime, timedelta

import numpy as np

from config import MODEL_PATH

REFERENCE_PATH = os.path.join(os.path.dirname(MODEL_PATH), 'input_reference.json')
MIN_VALUES = 200
MIN_PATIENTS = 20
MIN_OUTCOMES = 20           # başarı oranı için her grupta (sepsis / sepsis değil) gereken hasta
PSI_MODERATE, PSI_HIGH = 0.10, 0.25
# Test hastalarında, uygulamanın kendi karar kuralıyla ("Yüksek" ve üstü) ölçülen oranlar: hasta_bazli_test.json
EXPECTED = {'sensitivity': 0.63, 'false_alarm': 0.13}


def load_reference(path=None):
    path = path or REFERENCE_PATH
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def bin_shares(values, edges):
    """`edges` iç sınırlardır; ilk ve son aralık açık uçludur."""
    counts = np.bincount(np.searchsorted(edges, values, side='right'), minlength=len(edges) + 1)
    return counts / max(len(values), 1)


def psi(expected, actual, eps=1e-3):
    e, a = np.clip(expected, eps, None), np.clip(actual, eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def _status(value):
    return 'high' if value >= PSI_HIGH else 'moderate' if value >= PSI_MODERATE else 'ok'


def drift(conn, days=30, reference=None, now=None):
    reference = reference or load_reference()
    if not reference:
        return {'available': False}
    since = ((now or datetime.now()) - timedelta(days=days)).strftime('%Y-%m-%d %H:%M:%S')
    hours = conn.execute('SELECT COUNT(*) FROM observations WHERE entered_at >= ?', (since,)).fetchone()[0]
    values, patients = {}, {}
    for variable, value, pid in conn.execute(
            '''SELECT m.variable, m.value, o.patient_id FROM measurements m JOIN observations o ON o.id = m.observation_id
               WHERE o.entered_at >= ?''', (since,)):
        values.setdefault(variable, []).append(value)
        patients.setdefault(variable, set()).add(pid)
    rows = []
    for name, ref in reference['variables'].items():
        v = values.get(name, [])
        row = {'variable': name, 'n': len(v), 'measured_share': len(v) / hours if hours else None,
               'expected_share': ref['measured_share'], 'expected_median': ref['median'],
               'median': float(np.median(v)) if v else None, 'psi': None, 'status': 'insufficient'}
        if len(v) >= MIN_VALUES and len(patients[name]) >= MIN_PATIENTS:
            row['psi'] = round(psi(ref['shares'], bin_shares(np.asarray(v, float), ref['edges'])), 3)
            row['status'] = _status(row['psi'])
        rows.append(row)
    order = {'high': 0, 'moderate': 1, 'ok': 2, 'insufficient': 3}
    rows.sort(key=lambda r: (order[r['status']], -(r['psi'] or 0), -r['n']))
    return {'available': True, 'days': days, 'hours': hours, 'variables': [r for r in rows if r['n']],
            'min_values': MIN_VALUES, 'min_patients': MIN_PATIENTS,
            'alerts': sum(r['status'] == 'high' for r in rows), 'evaluated': sum(r['psi'] is not None for r in rows)}


def outcome_performance(conn):
    """
    Sonucu işaretlenmiş taburcu hastalar. Sepsis hastası "yakalandı" sayılır: başlangıç saatinden ÖNCEKİ bir kayıtta alarm
    açıldıysa. Başlangıcı bilinmeyenler, başlangıçtan önce hiç kaydı olmayanlar ve sonucu belirsizler hesaba katılmaz.
    """
    rows = conn.execute(
        '''SELECT oc.sepsis,
                  EXISTS (SELECT 1 FROM alarms a JOIN observations o ON o.id = a.observation_id
                          WHERE a.patient_id = p.id AND (oc.sepsis = 'no' OR o.hour < oc.onset_hour)) AS alerted
           FROM outcomes oc JOIN patients p ON p.id = oc.patient_id
           WHERE p.status = 'discharged'
             AND ((oc.sepsis = 'no' AND EXISTS (SELECT 1 FROM observations o WHERE o.patient_id = p.id))
                  OR (oc.sepsis = 'yes' AND EXISTS (SELECT 1 FROM observations o
                                                    WHERE o.patient_id = p.id AND o.hour < oc.onset_hour)))''').fetchall()

    def group(label):
        flags = [bool(r['alerted']) for r in rows if r['sepsis'] == label]
        return {'patients': len(flags), 'alerted': sum(flags),
                'rate': sum(flags) / len(flags) if len(flags) >= MIN_OUTCOMES else None}
    return {'sepsis': group('yes'), 'no_sepsis': group('no'), 'min_patients': MIN_OUTCOMES, 'expected': EXPECTED}
