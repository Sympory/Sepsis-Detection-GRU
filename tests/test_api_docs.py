"""OpenAPI belgesi çalışan uygulamayla aynı uçları ve yetkileri anlatmalı."""


def api_rules(app):
    return [r for r in app.url_map.iter_rules() if r.rule.startswith('/api/')]


def test_every_endpoint_is_documented_and_nothing_extra(app_module):
    import api_docs
    assert {r.endpoint for r in api_rules(app_module.app)} == set(api_docs.DOCS)


def test_spec_matches_routes_and_permissions(clients, app_module):
    spec = clients['nurse'].get('/api/openapi.json').get_json()
    ops = {op['operationId']: (method, op) for path in spec['paths'].values() for method, op in path.items()}
    assert len(ops) == len(api_rules(app_module.app))
    method, op = ops['alarms.acknowledge_alarm']
    assert method == 'post' and 'Doktor' in op['description'] and 'Hemşire' not in op['description']
    assert op['parameters'][0] == {'name': 'alarm_id', 'in': 'path', 'required': True, 'schema': {'type': 'integer'}}
    assert op['requestBody'] and 'security' not in ops['system.health'][1]
    assert '/api/patients/{patient_pk}/fhir' in spec['paths']


def test_docs_page(clients, app_module):
    assert app_module.app.test_client().get('/api/docs').status_code == 401
    html = clients['nurse'].get('/api/docs').get_data(as_text=True)
    assert 'swagger-ui' in html and html.count('integrity="sha384-') == 2, 'Dış betik bütünlük özetiyle yüklenmeli'
