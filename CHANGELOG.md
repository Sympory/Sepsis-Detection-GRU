# Değişiklik Günlüğü

Biçim [Keep a Changelog](https://keepachangelog.com/tr/1.1.0/), sürüm numaraları
[Semantic Versioning](https://semver.org/lang/tr/) kurallarına uyar. İşler GitHub Issue'larında, planlanan sürüm
kilometre taşlarında izlenir.

## [Yayımlanmadı]

## [2.0.0] — 2026-12-25

Alarmın takibi, modelin canlıda izlenmesi ve dış sistemlerden veri alma. Model v1.0.0 ile aynıdır (v5).

### Eklendi
- **API belgesi:** `/api/docs` (Swagger) ve `/api/openapi.json`; yetkiler koddan okunur (#6).
- **FHIR ile veri alma:** HL7 FHIR R4 Observation/Bundle; LOINC ve birim çevirisi, nedenli ret (#12).
- **Model izleme:** girilen değerlerin eğitim dağılımından kayması (PSI) ve taburcu sonuçlarıyla gerçek başarı (#11).
- **Alarm eskalasyonu:** 30 dakika onaylanmayan alarm öne çıkar ve yeniden bildirilir; veritabanı şeması v5 (#7).
- **Alarm yanıt süresi istatistikleri:** yönetici için, yalnızca toplamlar (#8).
- **Anlık alarm bildirimi:** alarm açılınca ve onaylanınca açık ekranlara Server-Sent Events ile iletilir; isteğe bağlı
  masaüstü bildirimi (#9).
- **Vardiya devri ekranı** ve yöneticinin ayarlayabildiği vardiya saatleri; veritabanı şeması v4 (#10).
- **Sürekli entegrasyon:** her push ve Pull Request'te testler ve kod kalitesi denetimi (#1, #2).
- README'de ER diyagramı ve belgenin şemayla uyumunu doğrulayan test (#3).
- Bu değişiklik günlüğü (#4) ve README'de ekran görüntüleri (#13).

### Değişti
- `app.py` Flask Blueprint'lere bölündü: `routes/` altında kimlik, hasta, alarm, yönetim ve sistem uçları (#5).
  Uç noktaların adresi ve davranışı aynıdır.

### Düzeltildi
- `pytest` komutu `scripts/` altındaki iki değerlendirme betiğini test sanıp çalıştırıyordu (#1).

## [1.0.0] — 2026-10-25

`v1.0.0` etiketi 2026-12-23'te, v2 çalışmaları başlamadan önceki son hâle (25 Ekim) kondu.

İlk tam sürüm: giriş ve rolleri olan, tahminin güvenilirliğini ve nedenini gösteren uygulama.

### Eklendi
- **Model v5:** 281 zaman serisi özelliği, LightGBM ve sinir ağı birleşimi, izotonik kalibrasyon. Görülmemiş 8.066 test
  hastasında ROC-AUC 0,848; tansiyon, SpO2 ve laktat için monoton kısıt.
- Tahmin güvenilirliği: veri tamlığı, MC-Dropout kararlılığı, dağılım uyumu; veri yetersizse risk verilmez.
- Tahmin açıklaması: skoru artıran ve azaltan bulgular.
- Hemşire, doktor ve yönetici rolleri; oturum, hesap kilitleme, değiştirilemez denetim kaydı.
- Normalize SQLite veritabanı ve eski kayıtların otomatik taşınması.
- Alarm onayı ve klinik not, taburcu sonucu, anonim veri seti dışa aktarma.
- Değerlendirme: 5 katlı çapraz doğrulama, PhysioNet Utility, NEWS2/SIRS/qSOFA karşılaştırması, hastaneler arası test.
- Herkese açık demo modu ve Docker dosyaları.

### Düzeltildi
- **Veri sızıntısı:** önceki modellerin 0,88 ve 0,9997 sonuçları geçersizdi (hasta içi rastgele bölme ve sentetik
  biyobelirteçler). Bölme hasta bazlı yapıldı, sentetik veriler çıkarıldı.
- Boş formda "hasta değil" sonucu verilmesi.
- Klinik kuralların önceki saatte ölçülen laboratuvar değerini unutması.
- Doktorun alarm notunun hasta sayfasında görünmemesi.

## Önceki denemeler

`v1.0.0-demo` (2025-12-01) ve `v1.1.0-backend-validation` (2025-12-02) etiketleri ilk GRU prototipine aittir. O dönemin
başarı değerleri veri sızıntısı içerdiği için geçerli değildir; kodu `legacy/` klasöründedir.

[Yayımlanmadı]: https://github.com/Sympory/Sepsis-Detection-GRU/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/Sympory/Sepsis-Detection-GRU/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/Sympory/Sepsis-Detection-GRU/releases/tag/v1.0.0
