"""Model izleme: PSI hesabı, az veride susma, taburcu sonuçlarıyla gerçek başarı."""

import numpy as np
import pytest


@pytest.fixture()
def conn(fresh_db):
    c = fresh_db.connect()
    yield c
    c.close()


@pytest.fixture()
def reference():
    edges = np.arange(60, 150, 10).tolist()      # 9 sınır, 10 aralık
    return {'variables': {'HR': {'edges': edges, 'shares': [0.1] * 10, 'median': 100, 'measured_share': 0.9}}}


def fill(conn, values, patients=25):
    ids = [conn.execute("INSERT INTO patients (patient_id, name) VALUES (?, 'Ad')", (f'M{i}',)).lastrowid for i in range(patients)]
    for i, v in enumerate(values):
        oid = conn.execute('INSERT INTO observations (patient_id, hour) VALUES (?, ?)', (ids[i % patients], i // patients)).lastrowid
        conn.execute("INSERT INTO measurements VALUES (?, 'HR', ?)", (oid, float(v)))
    conn.commit()


def test_psi_zero_for_identical_and_grows_with_shift():
    import monitoring
    base = np.full(10, 0.1)
    assert monitoring.psi(base, base) == pytest.approx(0)
    small, large = base.copy(), base.copy()
    small[:2] = 0.05, 0.15
    large[:2] = 0.0, 0.2
    assert 0 < monitoring.psi(base, small) < monitoring.psi(base, large)


def test_bins_are_open_ended():
    import monitoring
    assert monitoring.bin_shares(np.array([-5.0, 10.0, 15.0, 99.0]), [10, 20]).tolist() == [0.25, 0.5, 0.25]


def test_similar_data_is_ok_and_shifted_is_flagged(conn, reference):
    import monitoring
    fill(conn, np.linspace(50, 150, 500, endpoint=False))
    row = monitoring.drift(conn, reference=reference)['variables'][0]
    assert row['status'] == 'ok' and row['n'] == 500 and row['measured_share'] == 1
    conn.execute('UPDATE measurements SET value = value + 40')
    r = monitoring.drift(conn, reference=reference)
    assert r['variables'][0]['status'] == 'high' and r['alerts'] == 1


@pytest.mark.parametrize('n, patients', [(199, 25), (400, 19)])
def test_silent_with_little_data(conn, reference, n, patients):
    import monitoring
    fill(conn, np.full(n, 149.0), patients)
    r = monitoring.drift(conn, reference=reference)
    assert r['variables'][0]['status'] == 'insufficient' and r['variables'][0]['psi'] is None and r['alerts'] == 0


def add_outcome(conn, code, sepsis, onset, alarm_hour, hours=(1, 5, 9)):
    pid = conn.execute("INSERT INTO patients (patient_id, name, status) VALUES (?, 'Ad', 'discharged')", (code,)).lastrowid
    obs = {h: conn.execute('INSERT INTO observations (patient_id, hour) VALUES (?, ?)', (pid, h)).lastrowid for h in hours}
    conn.execute('INSERT INTO outcomes (patient_id, sepsis, onset_hour) VALUES (?, ?, ?)', (pid, sepsis, onset))
    if alarm_hour is not None:
        conn.execute("INSERT INTO alarms (patient_id, observation_id, risk_level) VALUES (?, ?, 'Yüksek')", (pid, obs[alarm_hour]))


def test_outcome_counts(conn):
    import monitoring
    add_outcome(conn, 'erken', 'yes', 8, 5)
    add_outcome(conn, 'gec', 'yes', 8, 9)                     # başlangıçtan sonraki alarm yakalama değildir
    add_outcome(conn, 'kacti', 'yes', 8, None)
    add_outcome(conn, 'saatsiz', 'yes', None, 5)              # başlangıç bilinmiyor: sayılmaz
    add_outcome(conn, 'gelirken', 'yes', 0, 1)                # önceden uyarı imkânı yok: sayılmaz
    add_outcome(conn, 'yanlis', 'no', None, 5)
    add_outcome(conn, 'temiz', 'no', None, None)
    add_outcome(conn, 'belirsiz', 'unknown', None, 5)
    r = monitoring.outcome_performance(conn)
    assert (r['sepsis']['patients'], r['sepsis']['alerted']) == (3, 1)
    assert (r['no_sepsis']['patients'], r['no_sepsis']['alerted']) == (2, 1)
    assert r['sepsis']['rate'] is None, 'Az hastada oran verilmemeli'
    for i in range(18):
        add_outcome(conn, f'n{i}', 'no', None, None)
    assert monitoring.outcome_performance(conn)['no_sepsis']['rate'] == pytest.approx(1 / 20)


def test_deployed_reference_is_consistent():
    import monitoring
    ref = monitoring.load_reference()
    assert {'HR', 'MAP', 'Temp', 'Lactate', 'WBC'} <= set(ref['variables'])
    for name, v in ref['variables'].items():
        assert len(v['shares']) == len(v['edges']) + 1 and sum(v['shares']) == pytest.approx(1, abs=1e-3), name
        assert v['edges'] == sorted(set(v['edges'])), name


def test_api_admin_only(clients, patient):
    r = clients['admin'].get('/api/admin/model-monitoring')
    assert r.status_code == 200 and r.get_json()['drift']['available']
    assert 'Test Hasta' not in r.get_data(as_text=True)
    assert clients['doctor'].get('/api/admin/model-monitoring').status_code == 403
