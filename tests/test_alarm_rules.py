"""Alarm eskalasyonu (30 dakika kuralı) ve yanıt süresi istatistikleri."""

import sqlite3
from datetime import datetime

import pytest

NOW = datetime(2026, 12, 25, 12, 0, 0)


@pytest.fixture()
def conn(fresh_db):
    c = fresh_db.connect()
    yield c
    c.close()


def add_alarm(conn, created, acked=None, note='Kültür alındı', risk='Yüksek', escalated=None):
    n = conn.execute('SELECT COUNT(*) FROM patients').fetchone()[0]
    p = conn.execute("INSERT INTO patients (patient_id, name) VALUES (?, 'Ad')", (f'P{n}',)).lastrowid
    aid = conn.execute('''INSERT INTO alarms (patient_id, risk_level, status, created_at, acknowledged_at, note, escalated_at)
                          VALUES (?, ?, ?, ?, ?, ?, ?)''',
                       (p, risk, 'acknowledged' if acked else 'open', created, acked, note if acked else None, escalated)).lastrowid
    conn.commit()
    return aid


def test_escalates_only_after_limit_and_only_once(conn):
    import alarm_rules
    exact = add_alarm(conn, '2026-12-25 11:30:00')
    add_alarm(conn, '2026-12-25 11:30:01')
    add_alarm(conn, '2026-12-25 10:00:00', acked='2026-12-25 11:55:00')
    assert alarm_rules.escalate_overdue(conn, NOW) == [exact]
    assert alarm_rules.escalate_overdue(conn, NOW) == []
    logs = conn.execute("SELECT resource_id, user_id FROM audit_logs WHERE action = 'alarm.escalated'").fetchall()
    assert [tuple(r) for r in logs] == [(exact, None)]


def test_acknowledge_after_limit_is_still_recorded_as_escalated(clients, fresh_db, conn):
    aid = add_alarm(conn, '2026-01-01 08:00:00')
    assert clients['doctor'].post(f'/api/alarms/{aid}/acknowledge', json={'note': 'Geç görüldü'}).status_code == 200
    row = conn.execute('SELECT status, escalated_at FROM alarms WHERE id = ?', (aid,)).fetchone()
    assert row['status'] == 'acknowledged' and row['escalated_at']


def test_escalated_alarms_listed_first(clients, conn):
    late = add_alarm(conn, '2026-01-01 08:00:00')
    recent = add_alarm(conn, datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    alarms = clients['nurse'].get('/api/alarms').get_json()['alarms']
    assert [a['id'] for a in alarms] == [late, recent]
    assert alarms[0]['escalated_at'] and not alarms[1]['escalated_at']


def test_escalation_reaches_live_stream(monkeypatch, clients, conn):
    import notifications
    import security
    monkeypatch.setattr(notifications, 'POLL_SECONDS', 0.01)
    token = clients['doctor'].get_cookie(security.SESSION_COOKIE).value
    events = notifications.event_stream(token)
    next(events)
    add_alarm(conn, '2026-01-01 08:00:00')
    assert 'event: alarm.escalated' in next(events)
    events.close()


def test_response_stats(conn):
    import alarm_rules
    add_alarm(conn, '2026-12-25 10:00:00', acked='2026-12-25 10:10:00')
    add_alarm(conn, '2026-12-25 10:00:00', acked='2026-12-25 10:30:00')
    add_alarm(conn, '2026-12-25 10:00:00', acked='2026-12-25 11:20:00', risk='Çok Yüksek', escalated='2026-12-25 10:30:00')
    add_alarm(conn, '2026-12-25 10:00:00', acked='2026-12-25 18:00:00', note=alarm_rules.DISCHARGE_NOTE)
    add_alarm(conn, '2026-12-25 11:59:00')
    add_alarm(conn, '2026-11-01 10:00:00', acked='2026-11-05 10:00:00')     # 30 günden eski
    s = alarm_rules.response_stats(conn, 30, NOW)
    t = s['total']
    assert (t['raised'], t['acknowledged'], t['open'], t['closed_by_discharge'], t['escalated']) == (5, 3, 1, 1, 1)
    assert (t['median'], t['mean']) == (30, 40) and t['within_limit'] == pytest.approx(2 / 3)
    assert {r['risk_level']: r['raised'] for r in s['by_risk']} == {'Yüksek': 4, 'Çok Yüksek': 1}


def test_stats_api_admin_only_and_without_identity(clients, conn):
    add_alarm(conn, datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    r = clients['admin'].get('/api/admin/alarm-stats?days=7')
    assert r.status_code == 200 and r.get_json()['total']['raised'] == 1
    assert 'P0' not in r.get_data(as_text=True) and 'patient' not in r.get_data(as_text=True)
    assert clients['nurse'].get('/api/admin/alarm-stats').status_code == 403
    assert clients['doctor'].get('/api/admin/alarm-stats').status_code == 403
    assert clients['admin'].get('/api/admin/alarm-stats?days=abc').status_code == 400
    assert clients['admin'].get('/api/admin/alarm-stats?days=0').status_code == 400


def test_stats_without_alarms(clients):
    assert clients['admin'].get('/api/admin/alarm-stats').get_json()['total'] is None


def test_older_database_gets_column(fresh_db):
    """v4 veritabanı (escalated_at yok) açılışta veri kaybı olmadan yükselir."""
    c = sqlite3.connect(fresh_db.DB_PATH)
    c.execute("INSERT INTO patients (patient_id, name) VALUES ('X', 'Ad')")
    c.execute("INSERT INTO alarms (patient_id, risk_level) VALUES (1, 'Yüksek')")
    c.execute('ALTER TABLE alarms DROP COLUMN escalated_at')
    c.execute('PRAGMA user_version = 4')
    c.commit()
    c.close()
    fresh_db.init_database()
    fresh_db.init_database()
    c = fresh_db.connect()
    assert c.execute('SELECT risk_level, escalated_at FROM alarms').fetchone()[:] == ('Yüksek', None)
    c.close()
