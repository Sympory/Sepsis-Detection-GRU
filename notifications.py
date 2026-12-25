"""
Anlık alarm bildirimi — Server-Sent Events (SSE)
================================================

Tarayıcı /api/events adresine tek bir uzun bağlantı açar; alarm açıldığında veya onaylandığında
sunucu olayı bu bağlantıdan hemen gönderir (sayfa yenilemeye ya da dakikalık sorguya gerek kalmaz).

Olay kaynağı denetim kaydıdır (audit_logs): alarm işlemleri zaten oraya, değiştirilemez ve artan
numarayla yazılır. Bu numara SSE olay kimliği olarak kullanılır; bağlantı koparsa tarayıcı son aldığı
numarayı (Last-Event-ID) gönderir ve kaçan alarmlar kaldığı yerden iletilir.

Akış, oturumu uzatmaz (last_activity güncellenmez) ve oturum kapanınca sonlanır.
"""

import json
import time

from flask import Blueprint, Response, g, request

import alarm_rules
import db
import security

bp = Blueprint('notifications', __name__)

EVENT_TYPES = ('alarm.raised', 'alarm.escalated', 'alarm.acknowledge')
POLL_SECONDS = 2          # yeni olay var mı (tek indeksli sorgu)
HEARTBEAT_SECONDS = 15    # boş satır: kopan bağlantı fark edilsin, vekil sunucular bağlantıyı kesmesin
MAX_STREAM_SECONDS = 600  # sonra kapanır; tarayıcı kendiliğinden yeniden bağlanır
MAX_REPLAY = 50           # uzun kopukluktan sonra tek seferde gönderilecek en fazla olay


def latest_event_id(conn):
    return conn.execute('SELECT COALESCE(MAX(id), 0) FROM audit_logs').fetchone()[0]


def events_after(conn, last_id, limit=MAX_REPLAY):
    """`last_id`den sonraki alarm olayları (eskiden yeniye)."""
    marks = ', '.join('?' * len(EVENT_TYPES))
    rows = conn.execute(
        f'''SELECT l.id, l.action, l.timestamp, a.id AS alarm_id, a.risk_level, a.score, a.note, o.hour,
                   p.id AS patient_pk, p.name AS patient_name, p.patient_id AS patient_code,
                   u.full_name AS actor_name
            FROM audit_logs l
            JOIN alarms a ON a.id = l.resource_id
            JOIN patients p ON p.id = a.patient_id
            LEFT JOIN observations o ON o.id = a.observation_id
            LEFT JOIN users u ON u.id = l.user_id
            WHERE l.id > ? AND l.action IN ({marks})
            ORDER BY l.id LIMIT ?''', (last_id, *EVENT_TYPES, limit)).fetchall()
    return [dict(r) for r in rows]


def format_event(name, data, event_id=None):
    head = f'id: {event_id}\n' if event_id is not None else ''
    return f'{head}event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'


def event_stream(token, last_id=None):
    """SSE üretici. İstek bittikten sonra çalıştığı için kendi veritabanı bağlantısını kullanır."""
    conn = db.connect()
    try:
        if last_id is None:
            last_id = latest_event_id(conn)       # ilk bağlantı: yalnızca bundan sonraki olaylar
        yield format_event('ready', {'last_id': last_id}, last_id)
        started = last_beat = time.monotonic()
        while time.monotonic() - started < MAX_STREAM_SECONDS:
            if not security.session_is_valid(conn, token):
                yield format_event('session-ended', {})
                return
            alarm_rules.escalate_overdue(conn)
            events = events_after(conn, last_id)
            for e in events:
                last_id = e['id']
                yield format_event(e['action'], e, last_id)
            if events:
                last_beat = time.monotonic()
            elif time.monotonic() - last_beat >= HEARTBEAT_SECONDS:
                last_beat = time.monotonic()
                yield ': \n\n'
            time.sleep(POLL_SECONDS)
    finally:
        conn.close()


def _last_event_id():
    value = request.headers.get('Last-Event-ID', '')
    return int(value) if value.isdecimal() and len(value) <= 18 else None


@bp.route('/api/events')
@security.require('alarms.view')
def stream_events():
    token = request.cookies.get(security.SESSION_COOKIE)
    last_id = _last_event_id()
    if last_id is not None:
        last_id = min(last_id, latest_event_id(g.db))   # ör. veritabanı sıfırlandıysa gelecekteki numarada takılma
    return Response(event_stream(token, last_id), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
