"""Alarm uçları: listeleme ve doktor onayı."""

from flask import Blueprint, g, request

import alarm_rules
import db
from security import require
from web import audit, fail, ok

bp = Blueprint('alarms', __name__)


@bp.route('/api/alarms')
@require('alarms.view')
def list_alarms():
    status = request.args.get('status', 'open')
    if status not in ('open', 'acknowledged', 'all'):
        return fail('Geçersiz durum filtresi')
    alarm_rules.escalate_overdue(g.db)
    return ok({'alarms': db.list_alarms(g.db, status)})


@bp.route('/api/alarms/<int:alarm_id>/acknowledge', methods=['POST'])
@require('alarms.acknowledge')
def acknowledge_alarm(alarm_id):
    alarm_rules.escalate_overdue(g.db)      # geç onaylanan alarm, kimse bağlı değilken de eskale sayılsın
    alarm = g.db.execute('SELECT * FROM alarms WHERE id = ?', (alarm_id,)).fetchone()
    if not alarm:
        return fail('Alarm bulunamadı', 404)
    if alarm['status'] != 'open':
        return fail('Alarm zaten onaylanmış')
    note = ((request.get_json(silent=True) or {}).get('note') or '').strip()
    if len(note) < 3:
        return fail('Klinik not zorunlu (ör. "Laktat ve kültür istendi")')
    g.db.execute("UPDATE alarms SET status = 'acknowledged', acknowledged_by = ?, acknowledged_at = ?, note = ? WHERE id = ?",
                 (g.user['id'], db.now(), note[:1000], alarm_id))
    audit('alarm.acknowledge', resource_type='alarm', resource_id=alarm_id, patient_id=alarm['patient_id'],
          details={'note': note[:1000], 'risk_level': alarm['risk_level']})
    g.db.commit()
    return ok({'message': 'Alarm onaylandı'})
