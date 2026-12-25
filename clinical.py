"""Bir saatlik ölçümün kaydı: tahmin, güvenilirlik, alarm ve denetim. Elle giriş ve FHIR aynı yolu kullanır."""

import db
import ml_service as ml
from config import FEATURE_SET, MODEL_INFO

MODEL_VERSION = f"{FEATURE_SET} · {MODEL_INFO.get('version', '')}"


def record_hour(conn, user, patient, hour, vital_signs, notes, ip=None, source=None):
    """`vital_signs` doğrulanmış ve normalize edilmiş olmalıdır. Commit çağırana aittir. Dönüş: (sonuç, alarm no, eski değerler)."""
    demographics = {}
    if patient['gender']:
        demographics['Gender'] = 1 if patient['gender'] == 'Male' else 0
    if patient['age'] is not None:
        demographics['Age'] = patient['age']
    previous = [(o['hour'], o['vital_signs']) for o in db.get_observations(conn, patient['id'], before_hour=hour)]

    result = ml.assess(previous, hour, vital_signs, demographics, notes)
    obs_id, old_values = db.save_observation(conn, patient['id'], hour, vital_signs, user, result, MODEL_VERSION)
    alarm_id = db.raise_alarm_if_needed(conn, patient['id'], obs_id, result)

    details = {'hour': hour, 'values': vital_signs, 'old_values': old_values,
               'risk_level': result['risk_level'], 'score': round(result['prediction'], 4),
               'reliability': result['assessment']['score']}
    if source:
        details['source'] = source
    db.audit(conn, user, 'observation.update' if old_values is not None else 'observation.create',
             resource_type='observation', resource_id=obs_id, patient_id=patient['id'], details=details, ip=ip)
    if alarm_id:
        db.audit(conn, None, 'alarm.raised', resource_type='alarm', resource_id=alarm_id, patient_id=patient['id'],
                 details={'risk_level': result['risk_level'], 'hour': hour})
    return result, alarm_id, old_values
