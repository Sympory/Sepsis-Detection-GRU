"""Vardiya tanımları, gece yarısını geçen aralıklar ve vardiya devri özeti."""

import sqlite3
from datetime import date, datetime

import pytest

DEFAULT = [('Gündüz', '08:00', '16:00'), ('Akşam', '16:00', '00:00'), ('Gece', '00:00', '08:00')]
DAY = date(2026, 12, 14)
NOW = datetime(2026, 12, 20, 12)


def items(*rows):
    return [{'name': n, 'start_time': a, 'end_time': b} for n, a, b in rows]


@pytest.fixture()
def conn(fresh_db):
    c = fresh_db.connect()
    yield c
    c.close()


def shift_named(conn, name):
    import shifts
    return next(s for s in shifts.list_shifts(conn) if s['name'] == name)


def user_id(conn, username):
    return conn.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone()[0]


def add_patient(conn, code, created='2026-12-13 09:00:00', discharged=None):
    return conn.execute('INSERT INTO patients (patient_id, name, created_at, discharged_at, status) VALUES (?, ?, ?, ?, ?)',
                        (code, f'Hasta {code}', created, discharged, 'discharged' if discharged else 'active')).lastrowid


def add_entry(conn, patient, at, username, hour, score, risk='Orta', action='observation.create'):
    import json
    role = conn.execute('SELECT role FROM users WHERE username = ?', (username,)).fetchone()[0]
    conn.execute('''INSERT INTO audit_logs (timestamp, user_id, username, role, action, patient_id, details)
                    VALUES (?, ?, ?, ?, ?, ?, ?)''',
                 (at, user_id(conn, username), username, role, action, patient,
                  json.dumps({'hour': hour, 'values': {'HR': 90, 'Temp': 37}, 'risk_level': risk, 'score': score})))


def report(conn, name, day=DAY, now=NOW):
    import shifts
    start, end = shifts.window(shift_named(conn, name), day)
    r = shifts.handover(conn, start, end, now)
    return r, {p['patient_id']: p for p in r['patients']}


# ---------- tanımlar ----------

def test_defaults_created_once(fresh_db, conn):
    import shifts
    assert sorted((s['name'], s['start_time'], s['end_time']) for s in shifts.list_shifts(conn)) == sorted(DEFAULT)
    shifts.replace_shifts(conn, items(('Tek', '08:00', '08:00')))
    conn.commit()
    fresh_db.init_database()
    assert [s['name'] for s in shifts.list_shifts(conn)] == ['Tek'], 'Yeniden başlatma yöneticinin ayarını ezmemeli'


def test_schema_v3_database_gets_shifts(fresh_db):
    c = sqlite3.connect(fresh_db.DB_PATH)
    c.execute('DROP TABLE shifts')
    c.execute('PRAGMA user_version = 3')
    c.commit()
    c.close()
    fresh_db.init_database()
    c = fresh_db.connect()
    assert c.execute('SELECT COUNT(*) FROM shifts').fetchone()[0] == 3
    assert c.execute('PRAGMA user_version').fetchone()[0] == fresh_db.SCHEMA_VERSION
    assert c.execute('SELECT COUNT(*) FROM users').fetchone()[0] == 3, 'Var olan veriler korunmalı'
    c.close()


@pytest.mark.parametrize('rows, valid', [
    (DEFAULT, True),
    ([('A', '20:00', '08:00'), ('B', '08:00', '20:00')], True),
    ([('Tek', '08:00', '08:00')], True),
    ([('A', '08:00', '16:00'), ('B', '16:00', '07:00')], False),                          # boşluk
    ([('A', '08:00', '17:00'), ('B', '16:00', '08:00')], False),                          # çakışma
    ([('A', '08:00', '16:00'), ('a', '16:00', '08:00')], False),                          # aynı ad
    ([('A', '08:00', '08:00'), ('B', '08:00', '08:00')], False),                          # ikisi de 24 saat
    ([('A', '8:00', '16:00'), ('B', '16:00', '8:00')], False),
    ([('A', '08:00', '24:00'), ('B', '24:00', '08:00')], False),
    ([('', '08:00', '08:00')], False),
    ([], False),
])
def test_validation(rows, valid):
    import shifts
    clean, error = shifts.validate_shifts(items(*rows))
    assert (error is None) is valid and (clean is not None) is valid


@pytest.mark.parametrize('bad', [None, 'x', [None], [1], [{'name': None}]])
def test_malformed_input_is_rejected(clients, bad):
    assert clients['admin'].put('/api/shifts', json={'shifts': bad}).status_code == 400
    assert clients['admin'].put('/api/shifts', json=bad).status_code == 400


# ---------- zaman aralığı ----------

def test_window_crosses_midnight(conn):
    import shifts
    assert shifts.window(shift_named(conn, 'Akşam'), DAY) == (datetime(2026, 12, 14, 16), datetime(2026, 12, 15, 0))
    long_night = {'start_time': '20:00', 'end_time': '08:00'}
    assert shifts.window(long_night, DAY) == (datetime(2026, 12, 14, 20), datetime(2026, 12, 15, 8))


@pytest.mark.parametrize('now, name, day', [
    (datetime(2026, 12, 15, 0, 0), 'Gece', date(2026, 12, 15)),
    (datetime(2026, 12, 15, 7, 59), 'Gece', date(2026, 12, 15)),
    (datetime(2026, 12, 15, 8, 0), 'Gündüz', date(2026, 12, 15)),
    (datetime(2026, 12, 15, 23, 59), 'Akşam', date(2026, 12, 15)),
])
def test_current_shift_boundaries(conn, now, name, day):
    import shifts
    s, d = shifts.current_shift(shifts.list_shifts(conn), now)
    assert (s['name'], d) == (name, day)


def test_current_shift_started_yesterday():
    import shifts
    two = items(('Gündüz', '08:00', '20:00'), ('Gece', '20:00', '08:00'))
    s, d = shifts.current_shift(two, datetime(2026, 12, 15, 3))
    assert (s['name'], d) == ('Gece', date(2026, 12, 14))


# ---------- özet ----------

def test_entries_belong_to_their_shift_and_person(conn):
    p = add_patient(conn, 'P1')
    add_entry(conn, p, '2026-12-14 07:59:59', 'hemsire', 1, 0.10)
    add_entry(conn, p, '2026-12-14 08:00:00', 'hemsire', 2, 0.20)
    add_entry(conn, p, '2026-12-14 15:59:59', 'doktor', 3, 0.40, 'Yüksek')
    add_entry(conn, p, '2026-12-14 16:00:00', 'hemsire', 4, 0.90)
    r, by = report(conn, 'Gündüz')
    assert [e['hour'] for e in by['P1']['entries']] == [2, 3]
    assert (by['P1']['score_before'], by['P1']['score_now'], by['P1']['risk_level']) == (0.10, 0.40, 'Yüksek')
    assert {s['role']: s['entries'] for s in r['staff']} == {'Hemşire': 1, 'Doktor': 1}


def test_correction_keeps_original_author(conn):
    """Saat sonraki vardiyada düzeltilse de ilk giren kişi kendi vardiyasında görünür."""
    p = add_patient(conn, 'P1')
    add_entry(conn, p, '2026-12-14 10:00:00', 'hemsire', 5, 0.2)
    add_entry(conn, p, '2026-12-14 18:00:00', 'doktor', 5, 0.3, action='observation.update')
    _, day = report(conn, 'Gündüz')
    _, evening = report(conn, 'Akşam')
    assert [(e['role'], e['corrected']) for e in day['P1']['entries']] == [('nurse', False)]
    assert [(e['role'], e['corrected']) for e in evening['P1']['entries']] == [('doctor', True)]


def test_patients_without_entry_and_outside_stay(conn):
    add_patient(conn, 'BOS')
    add_patient(conn, 'SONRA', created='2026-12-14 16:00:00')
    add_patient(conn, 'ONCE', discharged='2026-12-14 07:00:00')
    add_patient(conn, 'CIKTI', discharged='2026-12-14 10:00:00')
    r, by = report(conn, 'Gündüz')
    assert set(by) == {'BOS', 'CIKTI'}
    assert by['CIKTI']['discharged'] and r['summary']['without_entry'] == 1, 'Taburcu olan hasta eksik sayılmamalı'


def test_alarm_state_is_as_of_shift_end(conn):
    p = add_patient(conn, 'P1')
    add_patient(conn, 'P0')
    conn.execute('''INSERT INTO alarms (patient_id, risk_level, status, created_at, acknowledged_by, acknowledged_at, note)
                    VALUES (?, 'Yüksek', 'acknowledged', '2026-12-14 15:30:00', ?, '2026-12-14 16:10:00', 'Kültür alındı')''',
                 (p, user_id(conn, 'doktor')))
    r, day = report(conn, 'Gündüz')
    assert day['P1']['alarms'][0]['open'] and day['P1']['alarms'][0]['note'] is None
    assert r['summary']['open_alarms'] == 1 and r['patients'][0]['patient_id'] == 'P1'
    _, evening = report(conn, 'Akşam')
    a = evening['P1']['alarms'][0]
    assert not a['open'] and a['note'] == 'Kültür alındı' and a['response_minutes'] == 40
    _, night = report(conn, 'Gece', date(2026, 12, 15))
    assert night['P1']['alarms'] == []


# ---------- API ----------

def test_permissions(clients):
    for role, handover, manage in (('nurse', 200, 403), ('doctor', 200, 403), ('admin', 403, 200)):
        assert clients[role].get('/api/shifts').status_code == 200
        assert clients[role].get('/api/shifts/handover').status_code == handover
        assert clients[role].put('/api/shifts', json={'shifts': items(*DEFAULT)}).status_code == manage


def test_update_is_audited(clients):
    r = clients['admin'].put('/api/shifts', json={'shifts': items(('Gündüz', '08:00', '20:00'), ('Gece', '20:00', '08:00'))})
    assert [s['name'] for s in r.get_json()['shifts']] == ['Gündüz', 'Gece']
    log = clients['admin'].get('/api/audit-logs?action=shift.update').get_json()['logs'][0]
    assert len(log['details']['old']) == 3 and len(log['details']['new']) == 2


def test_handover_query_errors(clients):
    nurse = clients['nurse']
    sid = nurse.get('/api/shifts').get_json()['shifts'][0]['id']
    get = lambda q: nurse.get('/api/shifts/handover?' + q).status_code
    assert get(f'date=2026-12-01&shift={sid}') == 200
    assert get(f'date=dun&shift={sid}') == 400
    assert get(f'shift={sid}') == 400
    assert get('date=2026-12-01&shift=999') == 404
    assert get(f'date=2999-01-01&shift={sid}') == 400
    assert get(f'date=9999-12-31&shift={sid}') == 400
