"""Uç noktaların ortak yardımcıları: JSON cevap biçimi ve denetim kaydı."""

from flask import g, jsonify

import db
import security


def ok(payload=None, status=200):
    return jsonify({'success': True, **(payload or {})}), status


def fail(message, status=400, **extra):
    return jsonify({'success': False, 'error': message, **extra}), status


def audit(action, **kwargs):
    db.audit(g.db, g.user, action, ip=security.client_ip(), **kwargs)
