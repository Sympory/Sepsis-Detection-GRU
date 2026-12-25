"""FHIR R4 Observation içe aktarma: kod, birim ve zaman çevirisi; yanlış verinin sessizce alınmaması."""

import copy
from datetime import datetime, timedelta, timezone

import pytest

import fhir

ADMITTED = datetime(2026, 12, 20, 8, 0)
NOW = datetime(2026, 12, 21, 8, 0)


def stamp(local):
    return local.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def obs(code, value, unit, at=ADMITTED + timedelta(minutes=30), **extra):
    return {'resourceType': 'Observation', 'status': 'final', 'effectiveDateTime': stamp(at),
            'code': {'coding': [{'system': fhir.LOINC, 'code': code}]},
            'valueQuantity': {'value': value, 'code': unit, 'system': 'http://unitsofmeasure.org'}, **extra}


def bundle(*resources):
    return {'resourceType': 'Bundle', 'type': 'collection', 'entry': [{'resource': r} for r in resources]}


def parse(payload, code='P1', validate=lambda n, v: None):
    return fhir.parse(payload, code, ADMITTED, NOW, validate)


@pytest.mark.parametrize('code, value, unit, name, expected', [
    ('8867-4', 110, '/min', 'HR', 110),
    ('8310-5', 101.3, '[degF]', 'Temp', 38.5),
    ('2160-0', 176.84, 'umol/L', 'Creatinine', 2.0),
    ('2345-7', 10, 'mmol/L', 'Glucose', 180.16),
    ('718-7', 120, 'g/L', 'Hgb', 12.0),
    ('2524-7', 2.4, 'mmol/L', 'Lactate', 2.4),
    ('6690-2', 14, '10*9/L', 'WBC', 14),
])
def test_codes_and_units(code, value, unit, name, expected):
    hours, rejected = parse(obs(code, value, unit))
    assert not rejected and hours == {0: {name: pytest.approx(expected, abs=0.01)}}


def test_blood_pressure_panel_and_dual_coded_spo2():
    panel = {**obs('85354-9', 0, ''), 'component': [obs('8480-6', 92, 'mm[Hg]'), obs('8462-4', 54, 'mm[Hg]')]}
    del panel['valueQuantity']
    spo2 = obs('2708-6', 91, '%')
    spo2['code']['coding'].append({'system': fhir.LOINC, 'code': '59408-5'})
    hours, rejected = parse(bundle(panel, spo2))
    assert not rejected and hours == {0: {'SBP': 92, 'DBP': 54, 'O2Sat': 91}}


def test_hours_from_admission_and_latest_wins():
    hours, _ = parse(bundle(obs('8867-4', 100, '/min', ADMITTED + timedelta(hours=2, minutes=50)),
                            obs('8867-4', 90, '/min', ADMITTED + timedelta(hours=2, minutes=10)),
                            obs('8867-4', 80, '/min', ADMITTED + timedelta(hours=1, minutes=59))))
    assert hours == {1: {'HR': 80}, 2: {'HR': 100}}


def test_timezone_offset_is_respected():
    a = obs('8867-4', 80, '/min')
    a['effectiveDateTime'] = (ADMITTED + timedelta(minutes=30)).astimezone(timezone(timedelta(hours=-5))).isoformat()
    assert parse(a)[0] == {0: {'HR': 80}}


@pytest.mark.parametrize('change, reason', [
    ({'status': 'preliminary'}, 'kesin değil'),
    ({'status': 'entered-in-error'}, 'kesin değil'),
    ({'effectiveDateTime': '2026-12-20'}, 'saat dilimi'),
    ({'effectiveDateTime': '2026-12-20T10:00:00'}, 'saat dilimi'),
    ({'effectiveDateTime': None}, 'saat dilimi'),
    ({'effectiveDateTime': stamp(ADMITTED - timedelta(minutes=1))}, 'yatıştan önce'),
    ({'effectiveDateTime': stamp(NOW + timedelta(hours=1))}, 'gelecekte'),
    ({'effectiveDateTime': '2026-13-45T99:99:00Z'}, ''),
    ({'code': {'coding': [{'system': 'http://local', 'code': '8867-4'}]}}, 'desteklenmiyor'),
    ({'code': None}, 'desteklenmiyor'),
    ({'valueQuantity': {'value': 80, 'code': 'Hz'}}, 'birim'),
    ({'valueQuantity': {'value': 80, 'code': '/min', 'comparator': '<'}}, 'kesin değer değil'),
    ({'valueQuantity': {'value': '80', 'code': '/min'}}, 'sayısal'),
    ({'valueQuantity': {'value': True, 'code': '/min'}}, 'sayısal'),
    ({'valueQuantity': {'value': float('nan'), 'code': '/min'}}, 'sonlu'),
])
def test_bad_observation_is_rejected_with_reason(change, reason):
    hours, rejected = parse(bundle({**obs('8867-4', 80, '/min'), **change}, obs('9279-1', 18, '/min')))
    assert hours == {0: {'Resp': 18}}, 'Diğer geçerli ölçüm alınmalı'
    assert len(rejected) == 1 and reason in rejected[0]['reason']


@pytest.mark.parametrize('payload', [None, [], 'x', {}, {'resourceType': 'Patient'}, {'resourceType': 'Bundle'},
                                     {'resourceType': 'Bundle', 'entry': 'x'}])
def test_unusable_payload(payload):
    with pytest.raises(fhir.FhirError):
        parse(payload)


def test_other_patient_rejects_everything():
    mine = obs('8867-4', 80, '/min', subject={'identifier': {'value': 'P1'}})
    other = obs('9279-1', 18, '/min', subject={'identifier': {'value': 'P2'}})
    assert parse(mine)[0]
    with pytest.raises(fhir.FhirError, match='başka bir hastaya'):
        parse(bundle(mine, other))
    with pytest.raises(fhir.FhirError, match='birden fazla'):
        parse(bundle(obs('8867-4', 80, '/min', subject={'reference': 'Patient/1'}),
                     obs('8867-4', 80, '/min', subject={'reference': 'Patient/2'})))


def test_garbage_entries_do_not_crash():
    entries = [None, 1, {}, {'resource': 'x'}, {'resource': {'resourceType': 'Patient'}}]
    hours, rejected = parse({'resourceType': 'Bundle', 'entry': entries})
    assert hours == {} and len(rejected) == 5


# ---------- API (model ile) ----------

pytest_model = pytest.mark.model


def live_bundle(septic=True):
    """Hasta 3 saat önce yatmış gibi iki saatlik veri."""
    base = datetime.now() - timedelta(hours=3)
    v = {'8867-4': (128, '/min'), '9279-1': (28, '/min'), '59408-5': (89, '%'), '8310-5': (39.0, 'Cel'), '2524-7': (4.1, 'mmol/L')}
    items = []
    for h in (0, 2):
        at = base + timedelta(hours=h, minutes=20)
        items += [obs(c, x, u, at) for c, (x, u) in v.items()]
        panel = {**obs('85354-9', 0, '', at), 'component': [obs('8480-6', 84, 'mm[Hg]'), obs('8462-4', 48, 'mm[Hg]')]}
        items.append(panel)
    return base, bundle(*items)


@pytest_model
def test_import_creates_hours_prediction_and_alarm(model_loaded, clients, patient, fresh_db):
    base, payload = live_bundle()
    conn = fresh_db.connect()
    conn.execute('UPDATE patients SET admission_time = ? WHERE id = ?', (base.strftime('%Y-%m-%d %H:%M:%S'), patient))
    conn.commit()
    bad = copy.deepcopy(payload)
    bad['entry'].append({'resource': obs('8867-4', 400, '/min', base + timedelta(minutes=30))})
    r = clients['nurse'].post(f'/api/patients/{patient}/fhir', json=bad)
    d = r.get_json()
    assert r.status_code == 201, d
    assert [h['hour'] for h in d['hours']] == [0, 2] and d['alarm_raised']
    assert len(d['rejected']) == 1 and 'aralığında' in d['rejected'][0]['reason']
    data = clients['doctor'].get(f'/api/patients/{patient}').get_json()
    assert [o['hour'] for o in data['hourly_data']] == [0, 2]
    assert data['hourly_data'][0]['vital_signs']['MAP'] == pytest.approx(60)
    log = conn.execute("SELECT details FROM audit_logs WHERE action = 'observation.create'").fetchone()[0]
    assert '"source": "fhir"' in log
    conn.close()


@pytest_model
def test_import_does_not_block_other_writers(model_loaded, clients, patient, fresh_db, monkeypatch):
    """Tahmin hesaplanırken veritabanı kilitli kalmamalı; uzun pakette diğer kullanıcılar kayıt yapabilmeli."""
    import ml_service
    base, payload = live_bundle()
    conn = fresh_db.connect()
    conn.execute('UPDATE patients SET admission_time = ? WHERE id = ?', (base.strftime('%Y-%m-%d %H:%M:%S'), patient))
    conn.commit()
    conn.execute('PRAGMA busy_timeout = 0')
    real, writes = ml_service.assess, []

    def assess(*args, **kwargs):
        conn.execute('UPDATE patients SET name = name WHERE id = ?', (patient,))      # kilitliyse hata verir
        conn.commit()
        writes.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(ml_service, 'assess', assess)
    assert clients['nurse'].post(f'/api/patients/{patient}/fhir', json=payload).status_code == 201
    assert len(writes) == 2
    conn.close()


@pytest_model
def test_import_merges_with_manual_values(model_loaded, clients, patient, fresh_db):
    """Aynı saatte elle girilmiş değer silinmemeli; tansiyon değişince MAP yeniden hesaplanmalı."""
    nurse = clients['nurse']
    nurse.post(f'/api/patients/{patient}/hourly-data', json={'hour': 0, 'vital_signs': {'HR': 80, 'SBP': 120, 'DBP': 75, 'WBC': 9}})
    now = datetime.now()
    r = nurse.post(f'/api/patients/{patient}/fhir', json=bundle(obs('8480-6', 90, 'mm[Hg]', now), obs('8462-4', 60, 'mm[Hg]', now)))
    assert r.status_code == 201, r.get_json()
    v = nurse.get(f'/api/patients/{patient}').get_json()['hourly_data'][0]['vital_signs']
    assert (v['HR'], v['WBC'], v['SBP']) == (80, 9, 90) and v['MAP'] == pytest.approx(70)


@pytest_model
def test_api_errors(model_loaded, clients, patient):
    nurse, url = clients['nurse'], f'/api/patients/{patient}/fhir'
    assert clients['admin'].post(url, json={}).status_code == 403
    assert nurse.post(url, data='{bozuk', content_type='application/json').status_code == 400
    assert nurse.post('/api/patients/999/fhir', json=bundle(obs('8867-4', 80, '/min'))).status_code == 404
    r = nurse.post(url, json=bundle(obs('9999-9', 1, 'x', datetime.now())))
    assert r.status_code == 400 and r.get_json()['rejected']
    clients['doctor'].post(f'/api/patients/{patient}/discharge', json={'outcome': {'sepsis': 'no'}})
    assert nurse.post(url, json=bundle(obs('8867-4', 80, '/min', datetime.now()))).status_code == 400


def test_sample_file_matches_supported_codes():
    import json
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'docs', 'ornek_fhir_bundle.json')
    with open(path, encoding='utf-8') as f:
        payload = json.load(f)
    admitted = fhir.parse_time('2026-12-24T08:00:00+03:00')      # sunucunun saat diliminden bağımsız
    hours, rejected = fhir.parse(payload, 'DEMO-FHIR', admitted, admitted + timedelta(days=2), lambda n, v: None)
    assert not rejected and len(hours) == 3
