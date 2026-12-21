"""
Vardiya devri
=============

Vardiya saatleri yönetici panelinden ayarlanır (varsayılan 08–16, 16–24, 00–08). Devir özeti bir vardiyada
hangi hastaya kimin ne zaman değer girdiğini, riskin nasıl değiştiğini, açık alarmları ve doktor notlarını verir.

Girişler `observations` tablosundan değil **denetim kaydından** okunur: bir saat sonradan düzeltilirse tablo yalnızca
son hâli ve son giren kişiyi tutar; denetim kaydında ise her giriş kendi zamanı ve kişisiyle, değiştirilemez durur.
"""

import json
import re
from datetime import datetime, timedelta

from flask import Blueprint, g, request

import db
import security
from security import require
from web import audit, fail, ok

bp = Blueprint('shifts', __name__)

MAX_SHIFTS = 6
TIME_RE = re.compile(r'([01]\d|2[0-3]):[0-5]\d')
TS = '%Y-%m-%d %H:%M:%S'


# ----------------------------------------------------------------------------
# Tanımlar
# ----------------------------------------------------------------------------

def list_shifts(conn):
    return [dict(r) for r in conn.execute('SELECT id, name, start_time, end_time FROM shifts ORDER BY position, id')]


def validate_shifts(items):
    """Dönüş: (temizlenmiş liste, hata). Vardiyalar 24 saati boşluksuz ve çakışmasız kaplamalıdır."""
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_SHIFTS:
        return None, f'1 ile {MAX_SHIFTS} arasında vardiya tanımlanmalı'
    clean = []
    for item in items:
        if not isinstance(item, dict):
            return None, 'Geçersiz vardiya tanımı'
        name = str(item.get('name') or '').strip()
        start, end = str(item.get('start_time') or ''), str(item.get('end_time') or '')
        if not 1 <= len(name) <= 40:
            return None, 'Vardiya adı 1–40 karakter olmalı'
        if not TIME_RE.fullmatch(start) or not TIME_RE.fullmatch(end):
            return None, f'"{name}" için saatler SS:DD biçiminde olmalı (ör. 08:00; gece yarısı 00:00)'
        clean.append({'name': name, 'start_time': start, 'end_time': end})
    if len({c['name'].casefold() for c in clean}) != len(clean):
        return None, 'Vardiya adları birbirinden farklı olmalı'
    clean.sort(key=lambda c: c['start_time'])
    for i, cur in enumerate(clean):
        following = clean[(i + 1) % len(clean)]
        if cur['end_time'] != following['start_time'] or (len(clean) > 1 and cur['start_time'] == cur['end_time']):
            return None, (f'Vardiyalar günü boşluksuz ve çakışmasız kaplamalı: "{cur["name"]}" {cur["end_time"]} saatinde bitiyor, '
                          f'"{following["name"]}" {following["start_time"]} saatinde başlıyor')
    return clean, None


def replace_shifts(conn, items):
    conn.execute('DELETE FROM shifts')
    conn.executemany('INSERT INTO shifts (name, start_time, end_time, position) VALUES (?, ?, ?, ?)',
                     [(s['name'], s['start_time'], s['end_time'], i) for i, s in enumerate(items)])


# ----------------------------------------------------------------------------
# Zaman aralığı
# ----------------------------------------------------------------------------

def window(shift, day):
    """Vardiyanın `day` günü başlayan aralığı; bitişi başlangıcından küçük/eşitse ertesi güne taşar."""
    start = datetime.combine(day, datetime.strptime(shift['start_time'], '%H:%M').time())
    end = datetime.combine(day, datetime.strptime(shift['end_time'], '%H:%M').time())
    return start, end if end > start else end + timedelta(days=1)


def current_shift(shifts, now):
    """Şu anki vardiya ve başladığı gün (gece vardiyası dün başlamış olabilir)."""
    for day in (now.date(), now.date() - timedelta(days=1)):
        for s in shifts:
            start, end = window(s, day)
            if start <= now < end:
                return s, day
    return None, None


# ----------------------------------------------------------------------------
# Devir özeti
# ----------------------------------------------------------------------------

def _entry(row):
    d = json.loads(row['details'] or '{}')
    return {'at': row['timestamp'], 'by': row['full_name'] or row['username'], 'role': row['role'],
            'hour': d.get('hour'), 'corrected': row['action'] == 'observation.update',
            'measured': len(d.get('values') or {}), 'risk_level': d.get('risk_level'), 'score': d.get('score')}


ENTRY_SQL = '''SELECT l.timestamp, l.action, l.username, l.role, l.details, l.patient_id, u.full_name
               FROM audit_logs l LEFT JOIN users u ON u.id = l.user_id
               WHERE l.action IN ('observation.create', 'observation.update')'''


def _minutes(a, b):
    return round((datetime.strptime(b, TS) - datetime.strptime(a, TS)).total_seconds() / 60)


def handover(conn, start, end, now):
    """[start, end) aralığının özeti. Süren vardiyada durum şu ana, bitmiş vardiyada vardiya sonuna göredir."""
    a, b = start.strftime(TS), end.strftime(TS)
    until = min(now, end).strftime(TS)
    patients = {p['id']: {'id': p['id'], 'patient_id': p['patient_id'], 'name': p['name'], 'age': p['age'],
                          'discharged': bool(p['discharged_at'] and p['discharged_at'] < b),
                          'entries': [], 'alarms': [], 'score_before': None, 'score_now': None, 'risk_level': None}
                for p in conn.execute('''SELECT id, patient_id, name, age, discharged_at FROM patients
                                         WHERE created_at < ? AND (discharged_at IS NULL OR discharged_at >= ?)''', (b, a))}

    staff = {}
    for row in conn.execute(ENTRY_SQL + ' AND l.timestamp >= ? AND l.timestamp < ? ORDER BY l.id', (a, b)):
        entry = _entry(row)
        person = staff.setdefault(row['username'], {'name': entry['by'], 'role': security.ROLE_LABELS.get(row['role']), 'entries': 0})
        person['entries'] += 1
        if row['patient_id'] in patients:
            patients[row['patient_id']]['entries'].append(entry)

    for pid, p in patients.items():
        before = conn.execute(ENTRY_SQL + ' AND l.patient_id = ? AND l.timestamp < ? ORDER BY l.id DESC LIMIT 1', (pid, a)).fetchone()
        last = p['entries'][-1] if p['entries'] else (_entry(before) if before else None)
        if before:
            p['score_before'] = _entry(before)['score']
        if last:
            p['score_now'], p['risk_level'] = last['score'], last['risk_level']

    # Vardiyayla kesişen alarmlar: vardiyada açılmış, onaylanmış ya da vardiya boyunca açık kalmış
    for al in conn.execute('''SELECT al.*, u.full_name AS acknowledged_by_name FROM alarms al
                              LEFT JOIN users u ON u.id = al.acknowledged_by
                              WHERE al.created_at < ? AND (al.acknowledged_at IS NULL OR al.acknowledged_at >= ?)
                              ORDER BY al.created_at''', (b, a)):
        if al['patient_id'] not in patients:
            continue
        acked = al['acknowledged_at'] is not None and al['acknowledged_at'] <= until
        patients[al['patient_id']]['alarms'].append({
            'id': al['id'], 'risk_level': al['risk_level'], 'created_at': al['created_at'], 'open': not acked,
            'acknowledged_at': al['acknowledged_at'] if acked else None,
            'acknowledged_by': al['acknowledged_by_name'] if acked else None,
            'note': al['note'] if acked else None,
            'response_minutes': _minutes(al['created_at'], al['acknowledged_at']) if acked else None})

    rows = sorted(patients.values(), key=lambda p: (not any(x['open'] for x in p['alarms']), -(p['score_now'] or 0), p['name']))
    return {
        'patients': rows,
        'staff': sorted(staff.values(), key=lambda s: -s['entries']),
        'summary': {
            'patients': len(rows),
            'without_entry': sum(not p['entries'] and not p['discharged'] for p in rows),
            'entries': sum(s['entries'] for s in staff.values()),
            'open_alarms': sum(x['open'] for p in rows for x in p['alarms']),
        },
    }


# ----------------------------------------------------------------------------
# Uç noktalar
# ----------------------------------------------------------------------------

@bp.route('/api/shifts')
@require('patients.view')
def get_shifts():
    shifts = list_shifts(g.db)
    cur, day = current_shift(shifts, datetime.now())
    return ok({'shifts': shifts, 'current': {'id': cur['id'], 'date': day.isoformat()} if cur else None})


@bp.route('/api/shifts', methods=['PUT'])
@require('shifts.manage')
def put_shifts():
    data = request.get_json(silent=True)
    clean, error = validate_shifts(data.get('shifts') if isinstance(data, dict) else None)
    if error:
        return fail(error)
    old = [{k: s[k] for k in ('name', 'start_time', 'end_time')} for s in list_shifts(g.db)]
    replace_shifts(g.db, clean)
    audit('shift.update', resource_type='shift', details={'old': old, 'new': clean})
    g.db.commit()
    return ok({'shifts': list_shifts(g.db), 'message': 'Vardiya saatleri kaydedildi'})


@bp.route('/api/shifts/handover')
@require('shifts.view')
def get_handover():
    """Parametre verilmezse şu anki vardiya; ?date=YYYY-AA-GG&shift=<id> ile geçmiş vardiya."""
    now = datetime.now()
    shifts = list_shifts(g.db)
    if 'date' in request.args or 'shift' in request.args:
        shift = next((s for s in shifts if str(s['id']) == request.args.get('shift')), None)
        if not shift:
            return fail('Vardiya bulunamadı', 404)
        try:
            day = datetime.strptime(request.args.get('date', ''), '%Y-%m-%d').date()
            start, end = window(shift, day)
        except (ValueError, OverflowError):
            return fail('Tarih YYYY-AA-GG biçiminde olmalı')
    else:
        shift, day = current_shift(shifts, now)
        if not shift:
            return fail('Tanımlı vardiya yok', 404)
        start, end = window(shift, day)
    if start > now:
        return fail('Bu vardiya henüz başlamadı')
    return ok({'shift': {**shift, 'date': day.isoformat(), 'start_at': start.strftime(TS), 'end_at': end.strftime(TS),
                         'is_current': start <= now < end},
               'generated_at': db.now(), **handover(g.db, start, end, now)})
