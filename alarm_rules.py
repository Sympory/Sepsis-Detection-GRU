"""
Alarm eskalasyonu ve yanıt süresi
=================================

Eskalasyon: açık alarm ESCALATION_MINUTES (varsayılan 30) içinde onaylanmazsa bir kez "eskale" işaretlenir,
denetim kaydına yazılır ve bütün doktorlara yeniden bildirilir. Ayrı bir zamanlayıcı yoktur: denetim, canlı bildirim
bağlantıları (2 saniyede bir) ve alarm istekleri sırasında yapılır. Hiç kimse bağlı değilken işaret ilk istekte konur.

Yanıt süresi: alarmın açılmasından doktorun onayına kadar geçen süre. Taburcu sırasında kendiliğinden kapanan
alarmlar klinik yanıt sayılmaz.
"""

from datetime import datetime, timedelta
from statistics import mean, median

import db
from config import ESCALATION_MINUTES

TS = '%Y-%m-%d %H:%M:%S'
DISCHARGE_NOTE = 'Hasta taburcu edildi'   # taburcu işleminin kapattığı alarmların notu


def escalate_overdue(conn, now=None):
    """Süresi dolan açık alarmları işaretler; eskale edilen alarm numaralarını döndürür (commit eder)."""
    now = now or datetime.now()
    limit = (now - timedelta(minutes=ESCALATION_MINUTES)).strftime(TS)
    due = conn.execute('''SELECT id, patient_id, risk_level, created_at FROM alarms
                          WHERE status = 'open' AND escalated_at IS NULL AND created_at <= ?''', (limit,)).fetchall()
    done = []
    for a in due:
        # Koşul UPDATE'te yinelenir: iki bağlantı aynı anda denese de alarm bir kez eskale olur
        changed = conn.execute("UPDATE alarms SET escalated_at = ? WHERE id = ? AND status = 'open' AND escalated_at IS NULL",
                               (now.strftime(TS), a['id'])).rowcount
        if changed:
            db.audit(conn, None, 'alarm.escalated', resource_type='alarm', resource_id=a['id'], patient_id=a['patient_id'],
                     details={'risk_level': a['risk_level'], 'opened_at': a['created_at'], 'limit_minutes': ESCALATION_MINUTES})
            done.append(a['id'])
    if due:
        conn.commit()
    return done


def _summary(minutes):
    if not minutes:
        return {'median': None, 'mean': None, 'within_limit': None}
    return {'median': round(median(minutes), 1), 'mean': round(mean(minutes), 1),
            'within_limit': sum(m <= ESCALATION_MINUTES for m in minutes) / len(minutes)}


def response_stats(conn, days=30, now=None):
    """Son `days` günde açılan alarmların toplamları. Hasta veya personel bilgisi içermez (KVKK)."""
    since = ((now or datetime.now()) - timedelta(days=days)).strftime(TS)
    groups = {}
    for a in conn.execute('SELECT risk_level, status, created_at, acknowledged_at, escalated_at, note FROM alarms '
                          'WHERE created_at >= ?', (since,)):
        for key in ('Toplam', a['risk_level']):
            r = groups.setdefault(key, {'raised': 0, 'open': 0, 'acknowledged': 0, 'closed_by_discharge': 0,
                                        'escalated': 0, 'minutes': []})
            r['raised'] += 1
            r['escalated'] += a['escalated_at'] is not None
            if a['status'] == 'open':
                r['open'] += 1
            elif a['note'] == DISCHARGE_NOTE:
                r['closed_by_discharge'] += 1
            else:
                r['acknowledged'] += 1
                seconds = (datetime.strptime(a['acknowledged_at'], TS) - datetime.strptime(a['created_at'], TS)).total_seconds()
                r['minutes'].append(max(seconds, 0) / 60)
    out = {k: {**{f: v for f, v in r.items() if f != 'minutes'}, **_summary(r['minutes'])} for k, r in groups.items()}
    total = out.pop('Toplam', None)
    return {'days': days, 'limit_minutes': ESCALATION_MINUTES, 'total': total,
            'by_risk': [{'risk_level': k, **out[k]} for k in sorted(out)]}
