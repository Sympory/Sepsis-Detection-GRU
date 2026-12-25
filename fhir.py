"""
FHIR ile veri alma — HL7 FHIR R4 Observation → uygulamanın saatlik ölçümleri
============================================================================

Hastane sistemleri ölçümleri `Observation` kaynağı olarak, çoğunlukla bir `Bundle` içinde gönderir. Burada yalnızca
çeviri yapılır (veritabanına dokunulmaz); kayıt ve tahmin elle girişle aynı yoldan geçer (clinical.record_hour).

Yanlış veri sessizce alınmaz. Şu durumlarda ölçüm nedeni belirtilerek reddedilir: tanınmayan LOINC kodu veya birim, eksik
saat dilimi, "<5" gibi sınır değerleri, kesinleşmemiş sonuç, fizyolojik aralık dışı değer, yatıştan önceki veya gelecekteki
zaman. Pakette başka bir hastaya ait ölçüm varsa paketin tamamı reddedilir.
"""

import math
import re
from datetime import datetime, timedelta

LOINC = 'http://loinc.org'
MAX_OBSERVATIONS = 1000
FINAL_STATUSES = {'final', 'amended', 'corrected'}
BLOOD_PRESSURE_PANELS = {'85354-9', '55284-4'}

SAME = 1.0
MMHG = {'mm[Hg]': SAME, 'mmHg': SAME}
PER_MIN = {'/min': SAME, '{beats}/min': SAME, '{breaths}/min': SAME, 'bpm': SAME}
PERCENT = {'%': SAME}
MG_DL = {'mg/dL': SAME}
G_DL = {'g/dL': SAME, 'g/L': 0.1}
MMOL_L = {'mmol/L': SAME, 'meq/L': SAME, 'mEq/L': SAME}      # tek değerlikli iyonlarda mmol/L = mEq/L
CELLS = {'10*3/uL': SAME, '10*9/L': SAME, 'K/uL': SAME}
U_L = {'U/L': SAME, '[IU]/L': SAME}
CELSIUS = {'Cel': SAME, '[degF]': lambda f: (f - 32) / 1.8}

# değişken: (LOINC kodları, birim → çarpan ya da dönüşüm)
VARIABLES = {
    'HR': (('8867-4',), PER_MIN),
    'Resp': (('9279-1',), PER_MIN),
    'O2Sat': (('59408-5',), PERCENT),                       # nabız oksimetresi
    'Temp': (('8310-5',), CELSIUS),
    'SBP': (('8480-6',), MMHG),
    'DBP': (('8462-4',), MMHG),
    'MAP': (('8478-0',), MMHG),
    'FiO2': (('3150-0',), PERCENT),
    'Lactate': (('2524-7', '2518-9', '32693-4'), {'mmol/L': SAME, 'mg/dL': 1 / 9.008}),
    'WBC': (('6690-2',), CELLS),
    'Platelets': (('777-3',), CELLS),
    'Creatinine': (('2160-0',), {'mg/dL': SAME, 'umol/L': 1 / 88.42}),
    'BUN': (('3094-0',), MG_DL),
    'Glucose': (('2345-7',), {'mg/dL': SAME, 'mmol/L': 18.016}),
    'Bilirubin_total': (('1975-2',), {'mg/dL': SAME, 'umol/L': 1 / 17.104}),
    'Potassium': (('2823-3',), MMOL_L),
    'Chloride': (('2075-0',), MMOL_L),
    'Hgb': (('718-7',), G_DL),
    'Hct': (('4544-3',), PERCENT),
    'pH': (('2744-1',), {'[pH]': SAME, '1': SAME, '': SAME}),
    'PaCO2': (('2019-8',), {**MMHG, 'kPa': 7.50062}),
    'SaO2': (('2708-6',), PERCENT),
    'AST': (('1920-8',), U_L),
}
BY_CODE = {code: name for name, (codes, _) in VARIABLES.items() for code in codes}


class FhirError(ValueError):
    """Paketin tamamını geçersiz kılan hata."""


def _codes(resource):
    code = resource.get('code')
    codings = code.get('coding') if isinstance(code, dict) else None
    return [str(c.get('code')) for c in codings or [] if isinstance(c, dict) and c.get('system') == LOINC and c.get('code')]


def _variable(codes):
    """Bir ölçüm birden çok kod taşıyabilir (ör. SpO2: 59408-5 + 2708-6); VARIABLES sırasındaki ilk eşleşme alınır."""
    found = {BY_CODE[c] for c in codes if c in BY_CODE}
    return next((name for name in VARIABLES if name in found), None)


def _quantity(resource, name):
    q = resource.get('valueQuantity')
    if not isinstance(q, dict) or isinstance(q.get('value'), bool) or not isinstance(q.get('value'), (int, float)):
        raise ValueError('sayısal değer (valueQuantity) yok')
    if q.get('comparator'):
        raise ValueError(f'kesin değer değil ("{q["comparator"]}{q["value"]}")')
    unit = str(q.get('code') or q.get('unit') or '')
    convert = VARIABLES[name][1].get(unit)
    if convert is None:
        raise ValueError(f'birim tanınmadı: "{unit}" (beklenen: {", ".join(u for u in VARIABLES[name][1] if u)})')
    value = convert(q['value']) if callable(convert) else q['value'] * convert
    if not math.isfinite(value):
        raise ValueError('değer sonlu bir sayı değil')
    return round(value, 3)


def parse_time(text):
    """FHIR dateTime → yerel saat (saat dilimsiz). Saat ve dilim zorunludur; aksi hâlde YBÜ saati hesaplanamaz."""
    m = re.fullmatch(r'(\d{4}-\d\d-\d\dT\d\d:\d\d(?::\d\d)?)(?:\.\d+)?(Z|[+-]\d\d:\d\d)', str(text or ''))
    if not m:
        raise ValueError('ölçüm zamanı (effectiveDateTime) saat ve saat dilimi içermeli')
    return datetime.fromisoformat(m[1] + ('+00:00' if m[2] == 'Z' else m[2])).astimezone().replace(tzinfo=None)


def _resources(payload):
    if not isinstance(payload, dict):
        raise FhirError('Gövde bir FHIR Bundle ya da Observation olmalı')
    if payload.get('resourceType') == 'Observation':
        return [payload]
    if payload.get('resourceType') != 'Bundle':
        raise FhirError('resourceType "Bundle" ya da "Observation" olmalı')
    entries = payload.get('entry') or []
    if not isinstance(entries, list) or not entries:
        raise FhirError('Bundle içinde kayıt yok')
    if len(entries) > MAX_OBSERVATIONS:
        raise FhirError(f'Tek pakette en fazla {MAX_OBSERVATIONS} kayıt alınır')
    return [e.get('resource') if isinstance(e, dict) else None for e in entries]


def _check_subject(resources, patient_code):
    """Ölçümler tek hastaya ait olmalı; protokol numarası verilmişse seçili hastayla aynı olmalı."""
    references = set()
    for r in resources:
        subject = r.get('subject') if isinstance(r, dict) else None
        if not isinstance(subject, dict):
            continue
        identifier = subject.get('identifier')
        value = identifier.get('value') if isinstance(identifier, dict) else None
        if value is not None and str(value) != patient_code:
            raise FhirError(f'Pakette başka bir hastaya ait ölçüm var (protokol no {value}); hiçbir değer alınmadı')
        if subject.get('reference'):
            references.add(str(subject['reference']))
    if len(references) > 1:
        raise FhirError('Paketteki ölçümler birden fazla hastaya ait; hiçbir değer alınmadı')


def parse(payload, patient_code, admitted_at, now, validate):
    """
    Dönüş: ({YBÜ saati: {değişken: değer}}, reddedilenler). Aynı saatte birden çok ölçüm varsa en son alınan geçerlidir.
    `validate(name, value)` → hata metni ya da None (uygulamanın elle girişte kullandığı aralık denetimi).
    """
    resources = _resources(payload)
    _check_subject(resources, patient_code)
    hours, taken, rejected = {}, {}, []

    for index, r in enumerate(resources):
        label = f'kayıt {index + 1}'
        try:
            if not isinstance(r, dict) or r.get('resourceType') != 'Observation':
                raise ValueError('Observation değil')
            codes = _codes(r)
            label += f' ({codes[0]})' if codes else ''
            if r.get('status') not in FINAL_STATUSES:
                raise ValueError(f'sonuç kesin değil (status: {r.get("status")})')
            at = parse_time(r.get('effectiveDateTime') or r.get('effectiveInstant'))
            if at > now + timedelta(minutes=5):
                raise ValueError('ölçüm zamanı gelecekte')
            hour = math.floor((at - admitted_at).total_seconds() / 3600)
            if hour < 0:
                raise ValueError('ölçüm yatıştan önce alınmış')
            components = r.get('component')
            parts = components if BLOOD_PRESSURE_PANELS & set(codes) and isinstance(components, list) else [r]
        except (ValueError, OverflowError) as e:
            rejected.append({'item': label, 'reason': str(e)})
            continue
        for part in parts:
            try:
                part = part if isinstance(part, dict) else {}
                name = _variable(_codes(part))
                if not name:
                    raise ValueError('LOINC kodu desteklenmiyor')
                value = _quantity(part, name)
                problem = validate(name, value)
                if problem:
                    raise ValueError(problem)
            except (ValueError, OverflowError) as e:
                rejected.append({'item': label, 'reason': str(e)})
                continue
            if (hour, name) not in taken or at >= taken[hour, name]:
                taken[hour, name] = at
                hours.setdefault(hour, {})[name] = value
    return dict(sorted(hours.items())), rejected
