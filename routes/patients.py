"""Hasta uçları: kabul, saatlik veri ve tahmin, taburcu, sonuç etiketi, geçmiş."""

import sqlite3

from flask import Blueprint, g, request

import alarm_rules
import db
import ml_service as ml
from config import FEATURE_SET, MODEL_INFO, OPTIMAL_THRESHOLD
from reliability import normalize_inputs
from security import require
from web import audit, fail, ok

bp = Blueprint('patients', __name__)

MODEL_VERSION = f"{FEATURE_SET} · {MODEL_INFO.get('version', '')}"


@bp.route('/api/patients', methods=['GET'])
@require('patients.view')
def list_patients():
    status = request.args.get('status', 'active')
    if status not in ('active', 'discharged', 'all'):
        return fail('Geçersiz durum filtresi')
    return ok({'patients': db.list_patients(g.db, status)})


@bp.route('/api/patients', methods=['POST'])
@require('patients.create')
def create_patient():
    data = request.get_json(silent=True) or {}
    code = (data.get('patient_id') or '').strip()
    name = (data.get('name') or '').strip()
    if not code or not name:
        return fail('Hasta ID ve ad zorunlu')
    age = data.get('age')
    if age not in (None, ''):
        try:
            age = int(age)
        except (TypeError, ValueError):
            return fail('Yaş sayı olmalı')
        if not 0 <= age <= 120:
            return fail('Yaş 0–120 arasında olmalı')
    else:
        age = None
    gender = data.get('gender') or None
    if gender not in (None, 'Male', 'Female'):
        return fail('Cinsiyet geçersiz')

    try:
        pk = g.db.execute(
            'INSERT INTO patients (patient_id, name, age, gender, admission_time, created_at, created_by) '
            'VALUES (?, ?, ?, ?, ?, ?, ?)',
            (code, name, age, gender, data.get('admission_time') or db.now(), db.now(), g.user['id'])).lastrowid
    except sqlite3.IntegrityError:
        return fail('Bu hasta ID zaten kayıtlı')
    audit('patient.create', resource_type='patient', resource_id=pk, patient_id=pk,
          details={'patient_id': code, 'name': name, 'age': age, 'gender': gender})
    g.db.commit()
    return ok({'patient_id': pk, 'message': 'Hasta kabul edildi'}, 201)


@bp.route('/api/patients/<int:patient_pk>', methods=['GET'])
@require('patients.view')
def get_patient(patient_pk):
    patient = db.get_patient(g.db, patient_pk)
    if not patient:
        return fail('Hasta bulunamadı', 404)
    open_alarm = g.db.execute("SELECT * FROM alarms WHERE patient_id = ? AND status = 'open' ORDER BY id DESC LIMIT 1",
                              (patient_pk,)).fetchone()
    # Son onaylanan alarm: doktorun notu hasta sayfasında hemşireye de görünsün
    last_ack = g.db.execute(
        '''SELECT a.*, u.full_name AS acknowledged_by_name FROM alarms a LEFT JOIN users u ON u.id = a.acknowledged_by
           WHERE a.patient_id = ? AND a.status = 'acknowledged' ORDER BY a.acknowledged_at DESC, a.id DESC LIMIT 1''',
        (patient_pk,)).fetchone()
    return ok({'patient': patient, 'hourly_data': db.get_observations(g.db, patient_pk),
               'open_alarm': dict(open_alarm) if open_alarm else None,
               'last_acknowledged_alarm': dict(last_ack) if last_ack else None})


@bp.route('/api/patients/<int:patient_pk>/hourly-data', methods=['POST'])
@require('observations.create')
def add_hourly_data(patient_pk):
    """Saatlik ölçüm ekler (veya aynı saati günceller), tahmin + güvenilirlik hesaplar."""
    if not ml.is_ready():
        return fail('Model yüklenmedi', 503)
    data = request.get_json(silent=True) or {}
    if 'hour' not in data or 'vital_signs' not in data or not isinstance(data['vital_signs'], dict):
        return fail('hour ve vital_signs gerekli')
    try:
        hour = int(data['hour'])
    except (TypeError, ValueError):
        return fail('Saat geçerli bir tam sayı olmalı')
    if hour < 0:
        return fail('Saat negatif olamaz')
    if hour > ml.MAX_HOUR:
        return fail(f'Saat en fazla {ml.MAX_HOUR} olabilir')

    is_valid, errors = ml.validate_vital_signs(data['vital_signs'])
    if not is_valid:
        return fail('Geçersiz değerler', details=errors)
    vital_signs, notes = normalize_inputs(data['vital_signs'])
    if not any(k not in ml.MODEL_UNUSED_FIELDS for k in vital_signs):
        return fail('Hiç ölçüm girilmedi. Boş form modele gönderilirse eksikler "normal" '
                    'medyan değerlerle doldurulur ve sonuç yanıltıcı olur.')

    patient = db.get_patient(g.db, patient_pk)
    if not patient:
        return fail('Hasta bulunamadı', 404)
    if patient['status'] != 'active':
        return fail('Taburcu edilmiş hastaya veri girilemez')

    demographics = {}
    if patient['gender']:
        demographics['Gender'] = 1 if patient['gender'] == 'Male' else 0
    if patient['age'] is not None:
        demographics['Age'] = patient['age']
    previous = [(o['hour'], o['vital_signs']) for o in db.get_observations(g.db, patient_pk, before_hour=hour)]

    result = ml.assess(previous, hour, vital_signs, demographics, notes)
    obs_id, old_values = db.save_observation(g.db, patient_pk, hour, vital_signs, g.user, result, MODEL_VERSION)
    alarm_id = db.raise_alarm_if_needed(g.db, patient_pk, obs_id, result)

    audit('observation.update' if old_values is not None else 'observation.create',
          resource_type='observation', resource_id=obs_id, patient_id=patient_pk,
          details={'hour': hour, 'values': vital_signs, 'old_values': old_values,
                   'risk_level': result['risk_level'], 'score': round(result['prediction'], 4),
                   'reliability': result['assessment']['score']})
    if alarm_id:
        db.audit(g.db, None, 'alarm.raised', resource_type='alarm', resource_id=alarm_id, patient_id=patient_pk,
                 details={'risk_level': result['risk_level'], 'hour': hour})
    g.db.commit()

    return ok({'hour': hour, 'prediction': result['prediction'], 'risk_level': result['risk_level'],
               'risk_color': result['risk_color'], 'is_sepsis_risk': result['is_sepsis_risk'],
               'threshold': OPTIMAL_THRESHOLD, 'reliability': result['assessment'],
               'alarm_raised': bool(alarm_id), 'overwritten': old_values is not None,
               'message': 'Veri kaydedildi'}, 201)


def _parse_outcome(data, patient_pk):
    """Doktorun girdiği sonucu doğrular. Dönüş: ((sepsis, onset_hour, note), hata)"""
    outcome = data.get('outcome') or {}
    sepsis = outcome.get('sepsis')
    if sepsis not in ('yes', 'no', 'unknown'):
        return None, 'Sepsis sonucu seçilmeli (Evet / Hayır / Belirsiz)'
    onset = outcome.get('onset_hour')
    if sepsis == 'yes' and outcome.get('onset_unknown'):
        onset = None                                   # sepsis kesin, saat bilinmiyor → veri setine alınmaz
    elif sepsis == 'yes':
        try:
            onset = int(onset)
        except (TypeError, ValueError):
            return None, 'Sepsis başlangıç saati (YBÜ saati) girilmeli'
        if onset < 0:
            return None, 'Başlangıç saati negatif olamaz'
        last = g.db.execute('SELECT MAX(hour) FROM observations WHERE patient_id = ?', (patient_pk,)).fetchone()[0]
        if last is not None and onset > last + 48:
            return None, f'Başlangıç saati son kayıttan (saat {last}) çok sonra olamaz'
    else:
        onset = None
    note = (outcome.get('note') or '').strip()[:500] or None
    return (sepsis, onset, note), None


@bp.route('/api/patients/<int:patient_pk>/discharge', methods=['POST'])
@require('patients.discharge')
def discharge_patient(patient_pk):
    """Taburcu: hasta arşive alınır, doktor gerçek sonucu (veri seti etiketi) işaretler."""
    patient = db.get_patient(g.db, patient_pk)
    if not patient:
        return fail('Hasta bulunamadı', 404)
    if patient['status'] == 'discharged':
        return fail('Hasta zaten taburcu edilmiş')
    data = request.get_json(silent=True) or {}
    outcome, error = _parse_outcome(data, patient_pk)
    if error:
        return fail(error)
    g.db.execute("UPDATE patients SET status = 'discharged', discharged_at = ?, discharged_by = ? WHERE id = ?",
                 (db.now(), g.user['id'], patient_pk))
    db.save_outcome(g.db, patient_pk, *outcome, g.user)
    closed = g.db.execute(
        "UPDATE alarms SET status = 'acknowledged', acknowledged_by = ?, acknowledged_at = ?, "
        "note = ? WHERE patient_id = ? AND status = 'open'",
        (g.user['id'], db.now(), alarm_rules.DISCHARGE_NOTE, patient_pk)).rowcount
    audit('patient.discharge', resource_type='patient', resource_id=patient_pk, patient_id=patient_pk,
          details={'sepsis': outcome[0], 'onset_hour': outcome[1], 'note': outcome[2], 'closed_alarms': closed})
    g.db.commit()
    return ok({'message': 'Hasta taburcu edildi ve arşive alındı'})


@bp.route('/api/patients/<int:patient_pk>/outcome', methods=['PUT'])
@require('outcomes.label')
def update_outcome(patient_pk):
    """Taburcu edilmiş hastanın sonucunu düzeltir (ör. kültür sonucu sonradan geldiyse)."""
    patient = db.get_patient(g.db, patient_pk)
    if not patient:
        return fail('Hasta bulunamadı', 404)
    outcome, error = _parse_outcome(request.get_json(silent=True) or {}, patient_pk)
    if error:
        return fail(error)
    old = db.save_outcome(g.db, patient_pk, *outcome, g.user)
    audit('patient.outcome', resource_type='patient', resource_id=patient_pk, patient_id=patient_pk,
          details={'sepsis': outcome[0], 'onset_hour': outcome[1], 'note': outcome[2], 'old': old})
    g.db.commit()
    return ok({'message': 'Sonuç güncellendi'})


@bp.route('/api/patients/<int:patient_pk>/readmit', methods=['POST'])
@require('patients.discharge')
def readmit_patient(patient_pk):
    patient = db.get_patient(g.db, patient_pk)
    if not patient:
        return fail('Hasta bulunamadı', 404)
    if patient['status'] == 'active':
        return fail('Hasta zaten aktif')
    g.db.execute("UPDATE patients SET status = 'active', discharged_at = NULL, discharged_by = NULL WHERE id = ?",
                 (patient_pk,))
    audit('patient.readmit', resource_type='patient', resource_id=patient_pk, patient_id=patient_pk)
    g.db.commit()
    return ok({'message': 'Hasta yeniden aktif'})


@bp.route('/api/patients/<int:patient_pk>', methods=['DELETE'])
@require('patients.delete')
def delete_patient(patient_pk):
    patient = db.get_patient(g.db, patient_pk)
    if not patient:
        return fail('Hasta bulunamadı', 404)
    hours = g.db.execute('SELECT COUNT(*) FROM observations WHERE patient_id = ?', (patient_pk,)).fetchone()[0]
    g.db.execute('DELETE FROM patients WHERE id = ?', (patient_pk,))   # ölçümler, tahminler, alarmlar CASCADE
    audit('patient.delete', resource_type='patient', resource_id=patient_pk, patient_id=patient_pk,
          details={'patient_id': patient['patient_id'], 'name': patient['name'], 'deleted_hours': hours})
    g.db.commit()
    return ok({'message': 'Hasta ve tüm kayıtları kalıcı olarak silindi'})


@bp.route('/api/patients/<int:patient_pk>/history')
@require('history.view')
def patient_history(patient_pk):
    return ok({'history': db.patient_history(g.db, patient_pk)})
