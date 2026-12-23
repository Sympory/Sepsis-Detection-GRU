"""Sayfalar, arayüz dosyaları, sağlık kontrolü ve model bilgisi."""

import json
import os

from flask import Blueprint, g, jsonify, redirect, send_from_directory

import db
import ml_service as ml
import security
from config import FEATURE_SET, MODEL_INFO, OPTIMAL_THRESHOLD
from features import feature_names
from security import require
from web import fail, ok

bp = Blueprint('system', __name__)

# Yalnızca arayüz dosyaları servis edilir; proje klasöründeki diğer dosyalar
# (patients.db, .env, modeller) dışarı açılmaz.
STATIC_FILES = {'style.css', 'script.js', 'login.js'}


@bp.route('/')
def index():
    if not security.load_user(g.db):
        return redirect('/login')
    return send_from_directory('.', 'index.html')


@bp.route('/login')
def login_page():
    if security.load_user(g.db):
        return redirect('/')
    return send_from_directory('.', 'login.html')


@bp.route('/<path:path>')
def serve_static(path):
    if path not in STATIC_FILES:
        return fail('Bulunamadı', 404)
    return send_from_directory('.', path)


@bp.route('/api/health')
def health():
    return jsonify({
        'status': 'healthy' if ml.is_ready() else 'degraded',
        'model_loaded': ml.model is not None,
        'preprocessing_loaded': ml.is_ready(),
        'feature_set': FEATURE_SET,
        'calibrator_loaded': ml.estimator is not None and ml.estimator.calibrator is not None,
        'database_exists': os.path.exists(db.DB_PATH),
    }), 200


@bp.route('/api/model-info')
@require('model.view')
def model_info():
    return ok({
        'model': MODEL_INFO,
        'threshold': OPTIMAL_THRESHOLD,
        'window_size': ml.WINDOW_SIZE,
        'features': (ml.v4_scaler.columns if FEATURE_SET == 'v4' and ml.v4_scaler is not None
                     else feature_names() if FEATURE_SET == 'v3' else ml.numerical_columns),
        'feature_set': FEATURE_SET,
        'unused_fields': ml.MODEL_UNUSED_FIELDS,
        'reliability_stats': ml.estimator.stats if ml.estimator else {},
        'clinical_comparison': _read_model_json('clinical_comparison.json'),
        'cross_validation': _read_model_json('cross_validation.json'),
        'external_validation': _read_model_json('hastane_arasi_test.json'),
    })


def _read_model_json(name):
    path = os.path.join(os.path.dirname(ml.MODEL_PATH), name)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)
