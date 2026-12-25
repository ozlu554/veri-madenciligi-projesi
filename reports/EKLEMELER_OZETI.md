# Son Eklemeler: Kısa Özet

- Altıncı algoritma olarak **SVR (RBF)** eklendi.
- Her algoritmada ham fiyat ve log(1+fiyat) hedefi denendi; seçim CV ile yapıldı.
- Parametre aralıkları genişletildi; seçilen ayarların hiçbiri aralığın ucunda değil.
- Parametre duyarlılığı ve hedef dönüşümü grafikleri eklendi (`reports/sensitivity/`).
- Medyan mutlak hata (MedAE) ve ortalama yüzde hata (MAPE) ölçütleri eklendi.
- En büyük hatalı kaydın R² üzerindeki etkisi ayrı tabloda gösterildi (`reports/models/outlier_effect.csv`).
- Fiyat grubu sınıflandırmasında parametre aralıkları genişletildi.
- Doğrulama kodunun Windows/Mac satır sonu farkında hata vermesi düzeltildi.

Seçilen model Gradient Boosting. Eski CV MAE 10.327, yeni 8.711; eski test MAE 17.306,
yeni 16.310. SVR (CV MAE 8.740) pratikte aynı düzeydedir.

Ayrıntı: `reports/models/MODEL_RAPORU.md`, `reports/sensitivity/DUYARLILIK_RAPORU.md`,
`reports/insights/YORUMLAMA_RAPORU.md`.
