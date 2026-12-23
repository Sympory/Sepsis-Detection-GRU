"""Anlık alarm bildirimi (SSE): olay sırası, kaldığı yerden devam, yetki ve oturum sonu."""

import json

import pytest


@pytest.fixture()
def fast_stream(monkeypatch):
    """Akış beklemeden döner; boş turda sonsuza dek sürmesin diye süresi kısadır."""
    import notifications
    monkeypatch.setattr(notifications, 'POLL_SECONDS', 0.01)
    monkeypatch.setattr(notifications, 'MAX_STREAM_SECONDS', 0.3)
    return notifications


def raise_alarm(db, patient_pk, risk='Yüksek'):
    """Modeli yüklemeden, uygulamadakiyle aynı iki kaydı (alarm + denetim) oluşturur."""
    conn = db.connect()
    alarm_id = conn.execute('INSERT INTO alarms (patient_id, risk_level, score) VALUES (?, ?, 0.5)', (patient_pk, risk)).lastrowid
    db.audit(conn, None, 'alarm.raised', resource_type='alarm', resource_id=alarm_id, patient_id=patient_pk)
    conn.commit()
    conn.close()
    return alarm_id


def parse(body):
    events = []
    for block in body.split('\n\n'):
        fields = dict(line.split(': ', 1) for line in block.splitlines() if ': ' in line and not line.startswith(':'))
        if 'event' in fields:
            events.append((fields['event'], int(fields['id']) if 'id' in fields else None, json.loads(fields['data'])))
    return events


def stream(client, last_id=None):
    headers = {} if last_id is None else {'Last-Event-ID': str(last_id)}
    r = client.get('/api/events', headers=headers)
    assert r.status_code == 200 and r.mimetype == 'text/event-stream'
    return parse(r.get_data(as_text=True))


def test_requires_login(app_module):
    assert app_module.app.test_client().get('/api/events').status_code == 401


def test_first_connection_skips_old_events(fast_stream, fresh_db, clients, patient):
    raise_alarm(fresh_db, patient)
    assert [e[0] for e in stream(clients['doctor'])] == ['ready']


def test_resume_delivers_missed_events_once(fast_stream, fresh_db, clients, patient):
    doctor = clients['doctor']
    last_id = stream(doctor)[0][1]
    alarm_id = raise_alarm(fresh_db, patient, 'Çok Yüksek')
    r = doctor.post(f'/api/alarms/{alarm_id}/acknowledge', json={'note': 'Kültür alındı'})
    assert r.status_code == 200

    events = stream(clients['nurse'], last_id)[1:]
    assert [e[0] for e in events] == ['alarm.raised', 'alarm.acknowledge']
    raised, acked = events[0][2], events[1][2]
    assert raised['patient_code'] == 'T1' and raised['risk_level'] == 'Çok Yüksek'
    assert acked['note'] == 'Kültür alındı' and acked['actor_name']
    assert [e[0] for e in stream(clients['nurse'], events[-1][1])] == ['ready'], 'Aynı olay ikinci kez gelmemeli'


@pytest.mark.parametrize('bad', ['abc', '-5', '9' * 40, ''])
def test_invalid_last_event_id_is_ignored(fast_stream, clients, bad):
    assert [e[0] for e in stream(clients['doctor'], bad)] == ['ready']


def test_id_beyond_log_is_clamped(fast_stream, fresh_db, clients):
    conn = fresh_db.connect()
    newest = fast_stream.latest_event_id(conn)
    conn.close()
    assert stream(clients['doctor'], newest + 1000)[0][1] == newest


def test_stream_ends_after_logout(fast_stream, monkeypatch, fresh_db, clients):
    import security
    monkeypatch.setattr(fast_stream, 'MAX_STREAM_SECONDS', 30)
    doctor = clients['doctor']
    token = doctor.get_cookie(security.SESSION_COOKIE).value
    events = fast_stream.event_stream(token)
    assert next(events).startswith('id: ')
    doctor.post('/api/auth/logout')
    assert 'session-ended' in next(events)
    with pytest.raises(StopIteration):
        next(events)


def test_stream_does_not_extend_session(fast_stream, fresh_db, clients):
    conn = fresh_db.connect()
    conn.execute("UPDATE sessions SET last_activity = datetime('now', 'localtime', '-10 minutes')")
    conn.commit()
    import security
    token = clients['doctor'].get_cookie(security.SESSION_COOKIE).value
    before = conn.execute('SELECT last_activity FROM sessions ORDER BY token_hash').fetchall()
    list(fast_stream.event_stream(token))
    after = conn.execute('SELECT last_activity FROM sessions ORDER BY token_hash').fetchall()
    conn.close()
    assert [r[0] for r in before] == [r[0] for r in after]
