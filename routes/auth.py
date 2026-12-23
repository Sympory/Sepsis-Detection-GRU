"""Kimlik doğrulama uçları: giriş, çıkış, oturum bilgisi, şifre değiştirme."""

from flask import Blueprint, g, request

import db
import security
from security import require
from web import audit, fail, ok

bp = Blueprint('auth', __name__)


@bp.route('/api/auth/login', methods=['POST'])
def login():
    data = request.get_json(silent=True) or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    if not username or not password:
        return fail('Kullanıcı adı ve şifre gerekli')

    user, error = security.authenticate(g.db, username, password)
    if not user:
        db.audit(g.db, None, 'auth.login_failed', ip=security.client_ip(), success=False,
                 details={'username': username[:50], 'reason': error})
        g.db.commit()
        return fail(error, 401)

    token = security.create_session(g.db, user)
    g.user = dict(user)
    audit('auth.login', resource_type='user', resource_id=user['id'])
    g.db.commit()
    response, status = ok({'user': security.public_user(user)})
    return security.set_session_cookie(response, token), status


@bp.route('/api/auth/logout', methods=['POST'])
def logout():
    user = security.load_user(g.db)
    security.end_session(g.db, request.cookies.get(security.SESSION_COOKIE))
    if user:
        g.user = user
        audit('auth.logout', resource_type='user', resource_id=user['id'])
    g.db.commit()
    response, status = ok()
    response.delete_cookie(security.SESSION_COOKIE)
    return response, status


@bp.route('/api/auth/me')
def me():
    user = security.load_user(g.db)
    if not user:
        return fail('Oturum açmanız gerekiyor', 401, code='auth_required')
    return ok({'user': security.public_user(user), 'session_idle_minutes': security.SESSION_IDLE_MINUTES,
               'public_demo': security.public_demo()})


@bp.route('/api/auth/change-password', methods=['POST'])
@require('patients.view')
def change_password():
    data = request.get_json(silent=True) or {}
    if not security.verify_password(data.get('current_password') or '', g.user['password_hash']):
        audit('auth.password_change', resource_type='user', resource_id=g.user['id'], success=False)
        g.db.commit()
        return fail('Mevcut şifre hatalı')
    problem = security.password_problem(data.get('new_password'))
    if problem:
        return fail(problem)
    g.db.execute('UPDATE users SET password_hash = ? WHERE id = ?',
                 (security.hash_password(data['new_password']), g.user['id']))
    audit('auth.password_change', resource_type='user', resource_id=g.user['id'])
    g.db.commit()
    return ok({'message': 'Şifre değiştirildi'})


@bp.route('/api/auth/demo-accounts')
def demo_accounts():
    return ok({'public_demo': security.public_demo(),
               'accounts': [{'username': a['username'], 'password': a['password'],
                             'role_label': security.ROLE_LABELS[a['role']]} for a in security.visible_demo_accounts()]})
