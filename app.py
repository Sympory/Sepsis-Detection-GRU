"""
Sepsis Tahmin Sistemi — Web Sunucusu (Flask)
============================================

Bu dosya uygulamayı kurar ve başlatır; uçların kendisi routes/ altındadır.

Katmanlar:
    routes/          → HTTP uçları: auth, patients, alarms, admin, system (Blueprint)
    notifications.py → anlık alarm akışı (SSE)
    shifts.py        → vardiya saatleri ve vardiya devri
    web.py           → ortak cevap ve denetim yardımcıları
    security.py      → giriş, oturum, rol bazlı yetki
    db.py            → SQLite şeması, taşıma, sorgular, denetim kaydı
    ml_service.py    → model, tahmin, güvenilirlik

Roller: Yönetici (admin), Doktor (doctor), Hemşire (nurse). İzinler security.PERMISSIONS'ta.
"""

import os
import traceback

from flask import Flask, g, jsonify
from werkzeug.exceptions import HTTPException

import db
import ml_service as ml
import security
from config import FEATURE_SET, HOST, MODEL_INFO, OPTIMAL_THRESHOLD, PORT
from routes import ALL_BLUEPRINTS
from web import fail

app = Flask(__name__, static_folder=None)
for blueprint in ALL_BLUEPRINTS:
    app.register_blueprint(blueprint)


@app.before_request
def open_db():
    g.db = db.connect()
    g.user = None


@app.teardown_request
def close_db(exc):
    conn = g.pop('db', None)
    if conn is not None:
        conn.close()


@app.errorhandler(Exception)
def handle_error(e):
    if isinstance(e, HTTPException):
        return fail(e.description or e.name, e.code)
    traceback.print_exc()
    return jsonify({'success': False, 'error': 'Sunucu hatası: ' + str(e)}), 500


def init_app():
    """Veritabanını hazırlar, demo hesaplarını oluşturur."""
    db.init_database()
    conn = db.connect()
    security.ensure_demo_accounts(conn)
    conn.close()


def port_in_use(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex(('127.0.0.1', port)) == 0


if __name__ == '__main__':
    if port_in_use(PORT):
        print(f"\n[FAIL] {PORT} portu kullanimda. Uygulama zaten acik olabilir: http://localhost:{PORT}")
        print("       Eski pencereyi kapatip tekrar deneyin.")
        raise SystemExit(1)

    init_app()
    if not ml.load_model_and_preprocessing():
        print("\n[FAIL] Sunucu baslatilamadi. Model yukleme hatasi!")
        raise SystemExit(1)

    print("\n[...] Model warm-up yapiliyor...")
    try:
        ml.warm_up()
        print("  [OK] Model warm-up tamamlandi")
    except Exception as e:
        print(f"  [WARN] Warm-up hatasi (onemli degil): {e}")

    url = f"http://localhost:{PORT}"
    print("\n" + "=" * 60)
    print(f"[WEB] Web arayuzu: {url}")
    print(f"[INFO] Model: {MODEL_INFO.get('name')} ({FEATURE_SET}), esik {OPTIMAL_THRESHOLD}")
    if security.visible_demo_accounts():
        print("[INFO] Demo hesaplari: " + ", ".join(f"{a['username']} / {a['password']}" for a in security.visible_demo_accounts()))
    print("[INFO] Cikmak icin: CTRL+C")
    print("=" * 60 + "\n")

    if os.environ.get('SEPSIS_OPEN_BROWSER') == '1':
        import threading
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    app.run(debug=False, host=HOST, port=PORT, threaded=True)
