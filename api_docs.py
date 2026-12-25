"""
API belgesi — OpenAPI 3 tanımı ve Swagger sayfası
=================================================

Adresler, yöntemler ve gereken yetki çalışan uygulamadan okunur; elle yazılan yalnızca açıklama, parametre ve örnek
gövdedir (DOCS). Yeni bir uç DOCS'a eklenmezse tests/test_api_docs.py kırılır; böylece belge koddan geri kalmaz.
"""

import re

from flask import Blueprint, Response, current_app

import security
from security import require

bp = Blueprint('api_docs', __name__)

SWAGGER = 'https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/'
SWAGGER_JS_SRI = 'sha384-wmyclcVGX/WhUkdkATwhaK1X1JtiNrr2EoYJ+diV3vj4v6OC5yCeSu+yW13SYJep'
SWAGGER_CSS_SRI = 'sha384-wxLW6kwyHktdDGr6Pv1zgm/VGJh99lfUbzSn6HNHBENZlCN7W602k9VkGdxuFvPn'

ALARM_STATUS = ('status', ['open', 'acknowledged', 'all'], 'Durum filtresi (varsayılan open)')
DAYS = ('days', 'integer', 'Son kaç gün (1–365, varsayılan 30)')

# uç: (grup, açıklama, sorgu parametreleri, örnek gövde)
DOCS = {
    'auth.login': ('Oturum', 'Giriş yapar; oturum çerezi verir', [], {'username': 'hemsire', 'password': '…'}),
    'auth.logout': ('Oturum', 'Oturumu kapatır', [], None),
    'auth.me': ('Oturum', 'Giriş yapan kullanıcı, rolü ve yetkileri', [], None),
    'auth.change_password': ('Oturum', 'Kendi şifresini değiştirir', [], {'current_password': '…', 'new_password': '…'}),
    'auth.demo_accounts': ('Oturum', 'Giriş ekranında gösterilen demo hesapları', [], None),
    'patients.list_patients': ('Hasta', 'Hastalar ve son riskleri', [('status', ['active', 'discharged', 'all'], 'Durum filtresi')], None),
    'patients.create_patient': ('Hasta', 'Hasta kabul', [], {'patient_id': 'P-1024', 'name': 'Ad Soyad', 'age': 67, 'gender': 'Male'}),
    'patients.get_patient': ('Hasta', 'Hasta ayrıntısı, saatlik kayıtlar, açık ve son onaylanan alarm', [], None),
    'patients.delete_patient': ('Hasta', 'Hastayı kalıcı siler', [], None),
    'patients.patient_history': ('Hasta', 'Hastanın denetim geçmişi: kim, ne zaman, ne yaptı', [], None),
    'patients.discharge_patient': ('Hasta', 'Taburcu eder ve gerçek sonucu işaretler', [],
                                   {'outcome': {'sepsis': 'yes', 'onset_hour': 18, 'note': 'Kan kültüründe üreme'}}),
    'patients.update_outcome': ('Hasta', 'İşaretlenen sonucu düzeltir', [], {'outcome': {'sepsis': 'no'}}),
    'patients.readmit_patient': ('Hasta', 'Taburcu edilen hastayı yeniden kabul eder', [], None),
    'patients.add_hourly_data': ('Ölçüm ve tahmin', 'Saatlik değerleri kaydeder; risk, güvenilirlik ve açıklama döndürür', [],
                                 {'hour': 4, 'vital_signs': {'HR': 112, 'O2Sat': 94, 'Temp': 38.6, 'Resp': 24, 'SBP': 104,
                                                             'DBP': 62, 'Lactate': 2.6, 'WBC': 14.5}}),
    'patients.import_fhir': ('Ölçüm ve tahmin', 'HL7 FHIR R4 Bundle/Observation içe aktarır', [],
                             {'resourceType': 'Observation', 'status': 'final', 'effectiveDateTime': '2026-12-24T09:10:00+03:00',
                              'code': {'coding': [{'system': 'http://loinc.org', 'code': '8867-4'}]},
                              'valueQuantity': {'value': 92, 'code': '/min', 'system': 'http://unitsofmeasure.org'}}),
    'alarms.list_alarms': ('Alarm', 'Alarmlar; eskale olanlar üstte', [ALARM_STATUS], None),
    'alarms.acknowledge_alarm': ('Alarm', 'Alarmı klinik notla onaylar', [], {'note': 'Laktat ve kültür istendi'}),
    'notifications.stream_events': ('Alarm', 'Canlı alarm akışı (Server-Sent Events); bağlantı açık kalır', [], None),
    'shifts.get_shifts': ('Vardiya', 'Vardiya saatleri ve şu anki vardiya', [], None),
    'shifts.put_shifts': ('Vardiya', 'Vardiya saatlerini değiştirir; 24 saat boşluksuz kaplanmalı', [],
                          {'shifts': [{'name': 'Gündüz', 'start_time': '08:00', 'end_time': '20:00'},
                                      {'name': 'Gece', 'start_time': '20:00', 'end_time': '08:00'}]}),
    'shifts.get_handover': ('Vardiya', 'Vardiya devri özeti; parametresiz şu anki vardiya',
                            [('date', 'string', 'Vardiyanın başladığı gün (YYYY-AA-GG)'), ('shift', 'integer', 'Vardiya numarası')], None),
    'admin.list_users': ('Yönetim', 'Kullanıcılar', [], None),
    'admin.create_user': ('Yönetim', 'Kullanıcı ekler', [],
                          {'username': 'ayse', 'full_name': 'Ayşe Demir', 'role': 'nurse', 'password': '…'}),
    'admin.update_user': ('Yönetim', 'Rol, etkinlik, kilit veya şifre günceller', [], {'role': 'doctor'}),
    'admin.audit_logs': ('Yönetim', 'Denetim kayıtları',
                         [('username', 'string', 'Kullanıcı adı'), ('action', 'string', 'İşlem öneki (ör. alarm.)'),
                          ('patient_id', 'integer', 'Hasta'), ('failed', ['1'], 'Yalnızca başarısız işlemler'),
                          ('limit', 'integer', 'En fazla 500'), ('offset', 'integer', 'Atlanacak kayıt')], None),
    'admin.db_stats': ('Yönetim', 'Tablo başına kayıt sayısı ve veri seti özeti', [], None),
    'admin.alarm_stats': ('Yönetim', 'Alarm yanıt süresi ve eskalasyon toplamları', [DAYS], None),
    'admin.model_monitoring': ('Yönetim', 'Dağılım kayması ve gerçek başarı toplamları', [DAYS], None),
    'admin.export_dataset': ('Yönetim', 'Anonim, etiketli veri seti (CSV)', [], None),
    'system.health': ('Sistem', 'Sunucu ve model durumu', [], None),
    'system.model_info': ('Sistem', 'Aktif model, ölçülmüş başarısı ve kalibrasyonu', [], None),
    'api_docs.openapi_json': ('Sistem', 'Bu belgenin OpenAPI tanımı', [], None),
    'api_docs.docs_page': ('Sistem', 'Bu sayfa', [], None),
}
CONTENT_TYPES = {'notifications.stream_events': 'text/event-stream', 'admin.export_dataset': 'text/csv', 'api_docs.docs_page': 'text/html'}


def _schema(kind):
    return {'type': 'string', 'enum': kind} if isinstance(kind, list) else {'type': kind}


def build_spec(app):
    paths = {}
    for rule in app.url_map.iter_rules():
        if not rule.rule.startswith('/api/'):
            continue
        tag, summary, query, example = DOCS[rule.endpoint]
        permission = getattr(app.view_functions[rule.endpoint], 'permission', None)
        roles = [security.ROLE_LABELS[r] for r in ('nurse', 'doctor', 'admin') if permission and r in security.PERMISSIONS[permission]]
        op = {'tags': [tag], 'summary': summary, 'operationId': rule.endpoint,
              'description': f'Yetki: {", ".join(roles)} (`{permission}`)' if permission else 'Özel yetki gerekmez.',
              'parameters': [{'name': a, 'in': 'path', 'required': True, 'schema': {'type': 'integer'}} for a in sorted(rule.arguments)]
              + [{'name': n, 'in': 'query', 'description': d, 'schema': _schema(k)} for n, k, d in query],
              'responses': {'200': {'description': 'Başarılı', 'content': {CONTENT_TYPES.get(rule.endpoint, 'application/json'): {}}}}}
        if permission:
            op['security'] = [{'oturum': []}]
            op['responses'].update({'401': {'description': 'Giriş yapılmamış'}, '403': {'description': 'Bu rol için yetki yok'}})
        if example is not None:
            op['requestBody'] = {'required': True, 'content': {'application/json': {'schema': {'type': 'object'}, 'example': example}}}
            op['responses']['400'] = {'description': 'Geçersiz istek; `error` alanında açıklama'}
        path = re.sub(r'<(?:\w+:)?(\w+)>', r'{\1}', rule.rule)
        for method in sorted(rule.methods - {'HEAD', 'OPTIONS'}):
            paths.setdefault(path, {})[method.lower()] = op
    return {
        'openapi': '3.0.3',
        'info': {'title': 'SepsisAI API', 'version': '2.0.0',
                 'description': 'Yoğun bakımda sepsis erken uyarı sistemi. Araştırma prototipidir; klinik kullanım için onaylı değildir. '
                                'Oturum HttpOnly çerezle taşınır: önce uygulamaya giriş yapın.'},
        'components': {'securitySchemes': {'oturum': {'type': 'apiKey', 'in': 'cookie', 'name': security.SESSION_COOKIE}}},
        'paths': dict(sorted(paths.items())),
    }


@bp.route('/api/openapi.json')
@require('patients.view')
def openapi_json():
    return build_spec(current_app)


@bp.route('/api/docs')
@require('patients.view')
def docs_page():
    return Response(f'''<!DOCTYPE html>
<html lang="tr"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SepsisAI API</title>
<link rel="stylesheet" href="{SWAGGER}swagger-ui.css" integrity="{SWAGGER_CSS_SRI}" crossorigin="anonymous"></head>
<body><div id="docs"><p>Belge yükleniyor… Görünmüyorsa internet bağlantısı gerekir; tanımın kendisi:
<a href="/api/openapi.json">/api/openapi.json</a></p></div>
<script src="{SWAGGER}swagger-ui-bundle.js" integrity="{SWAGGER_JS_SRI}" crossorigin="anonymous"></script>
<script>SwaggerUIBundle({{url: '/api/openapi.json', dom_id: '#docs', docExpansion: 'list', supportedSubmitMethods: ['get']}});</script>
</body></html>''', mimetype='text/html')
