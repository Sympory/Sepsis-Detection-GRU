"""Yönetici uçları: kullanıcılar, denetim kayıtları, veritabanı özeti, veri seti."""

import csv
import io
import json
import os
import sqlite3

from flask import Blueprint, Response, g, request

import alarm_rules
import db
import monitoring
import security
from security import require
from web import audit, fail, ok

bp = Blueprint('admin', __name__)


def _user_row(u):
    return {'id': u['id'], 'username': u['username'], 'full_name': u['full_name'], 'role': u['role'],
            'role_label': security.ROLE_LABELS.get(u['role']), 'is_active': bool(u['is_active']),
            'locked_until': u['locked_until'], 'last_login': u['last_login'], 'created_at': u['created_at']}


@bp.route('/api/users')
@require('users.manage')
def list_users():
    rows = g.db.execute('SELECT * FROM users ORDER BY role, full_name').fetchall()
    return ok({'users': [_user_row(u) for u in rows]})


@bp.route('/api/users', methods=['POST'])
@require('users.manage')
def create_user():
    data = request.get_json(silent=True) or {}
    username = (data.get('username') or '').strip()
    full_name = (data.get('full_name') or '').strip()
    role = data.get('role')
    if not username or not full_name:
        return fail('Kullanıcı adı ve ad soyad zorunlu')
    if role not in security.ROLE_LABELS:
        return fail('Geçersiz rol')
    problem = security.password_problem(data.get('password'))
    if problem:
        return fail(problem)
    try:
        uid = g.db.execute('INSERT INTO users (username, password_hash, full_name, role, created_by) VALUES (?, ?, ?, ?, ?)',
                           (username, security.hash_password(data['password']), full_name, role, g.user['id'])).lastrowid
    except sqlite3.IntegrityError:
        return fail('Bu kullanıcı adı zaten var')
    audit('user.create', resource_type='user', resource_id=uid,
          details={'username': username, 'full_name': full_name, 'role': role})
    g.db.commit()
    return ok({'user_id': uid}, 201)


@bp.route('/api/users/<int:user_id>', methods=['PATCH'])
@require('users.manage')
def update_user(user_id):
    target = g.db.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    if not target:
        return fail('Kullanıcı bulunamadı', 404)
    data = request.get_json(silent=True) or {}
    changes = {}
    if 'role' in data and data['role'] != target['role']:
        if data['role'] not in security.ROLE_LABELS:
            return fail('Geçersiz rol')
        if user_id == g.user['id']:
            return fail('Kendi rolünüzü değiştiremezsiniz')
        changes['role'] = (target['role'], data['role'])
        g.db.execute('UPDATE users SET role = ? WHERE id = ?', (data['role'], user_id))
    if 'is_active' in data and bool(data['is_active']) != bool(target['is_active']):
        if user_id == g.user['id']:
            return fail('Kendi hesabınızı devre dışı bırakamazsınız')
        changes['is_active'] = (bool(target['is_active']), bool(data['is_active']))
        g.db.execute('UPDATE users SET is_active = ? WHERE id = ?', (1 if data['is_active'] else 0, user_id))
    if data.get('unlock'):
        changes['unlocked'] = True
        g.db.execute('UPDATE users SET locked_until = NULL, failed_login_attempts = 0 WHERE id = ?', (user_id,))
    if data.get('password'):
        problem = security.password_problem(data['password'])
        if problem:
            return fail(problem)
        changes['password_reset'] = True
        g.db.execute('UPDATE users SET password_hash = ? WHERE id = ?', (security.hash_password(data['password']), user_id))
    if not changes:
        return fail('Değişiklik yok')
    if 'role' in changes or 'is_active' in changes or 'password_reset' in changes:
        g.db.execute('DELETE FROM sessions WHERE user_id = ?', (user_id,))   # açık oturumları kapat
    audit('user.update', resource_type='user', resource_id=user_id,
          details={'username': target['username'], **{k: v for k, v in changes.items()}})
    g.db.commit()
    return ok({'message': 'Kullanıcı güncellendi'})


@bp.route('/api/audit-logs')
@require('audit.view')
def audit_logs():
    clauses, params = [], []
    if request.args.get('username'):
        clauses.append('a.username = ?')
        params.append(request.args['username'])
    if request.args.get('action'):
        clauses.append('a.action LIKE ?')
        params.append(request.args['action'] + '%')
    if request.args.get('patient_id'):
        clauses.append('a.patient_id = ?')
        params.append(int(request.args['patient_id']))
    if request.args.get('failed') == '1':
        clauses.append('a.success = 0')
    where = ('WHERE ' + ' AND '.join(clauses)) if clauses else ''
    limit = min(int(request.args.get('limit', 100)), 500)
    offset = max(int(request.args.get('offset', 0)), 0)
    total = g.db.execute(f'SELECT COUNT(*) FROM audit_logs a {where}', params).fetchone()[0]
    rows = g.db.execute(
        f'''SELECT a.*, p.name AS patient_name FROM audit_logs a
            LEFT JOIN patients p ON p.id = a.patient_id {where}
            ORDER BY a.id DESC LIMIT ? OFFSET ?''', params + [limit, offset]).fetchall()
    logs = []
    for r in rows:
        d = dict(r)
        d['details'] = json.loads(d['details']) if d['details'] else None
        logs.append(d)
    return ok({'logs': logs, 'total': total})


@bp.route('/api/admin/db-stats')
@require('audit.view')
def db_stats():
    return ok({'tables': db.stats(g.db), 'schema_version': db.SCHEMA_VERSION,
               'database': os.path.basename(db.DB_PATH), 'dataset': db.dataset_summary(g.db)})


@bp.route('/api/admin/alarm-stats')
@require('stats.view')
def alarm_stats():
    """Alarm yanıt süresi ve eskalasyon toplamları (?days=1–365, varsayılan 30)."""
    days = request.args.get('days', '30')
    if not days.isdecimal() or not 1 <= int(days) <= 365:
        return fail('days 1–365 arasında olmalı')
    alarm_rules.escalate_overdue(g.db)
    return ok(alarm_rules.response_stats(g.db, int(days)))


@bp.route('/api/admin/model-monitoring')
@require('stats.view')
def model_monitoring():
    """Girilen değerlerin eğitim verisine göre kayması ve taburcu sonuçlarıyla gerçek başarı (?days=1–365)."""
    days = request.args.get('days', '30')
    if not days.isdecimal() or not 1 <= int(days) <= 365:
        return fail('days 1–365 arasında olmalı')
    return ok({'drift': monitoring.drift(g.db, int(days)), 'performance': monitoring.outcome_performance(g.db)})


@bp.route('/api/admin/dataset.csv')
@require('dataset.export')
def export_dataset():
    """Etiketli, anonim veri seti (PhysioNet 2019 formatı) — yeniden eğitim için."""
    header, rows = db.export_dataset_rows(g.db)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(header)
    writer.writerows(rows)
    audit('dataset.export', details={'rows': len(rows), 'patients': len({r[-1] for r in rows})})
    g.db.commit()
    filename = f"sepsisai_veriseti_{db.now()[:10]}.csv"
    return Response(buf.getvalue(), mimetype='text/csv',
                    headers={'Content-Disposition': f'attachment; filename={filename}'})
