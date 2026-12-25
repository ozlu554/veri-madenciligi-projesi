# İkinci El Araç Fiyat Tahmini

Veri Madenciliğine Giriş dersi projesi · Tuğçe ve İlayda

**Görev:** Regresyon. Araç özelliklerinden (`brand`, `model_year`, `milage`, motor
bilgileri, yakıt, şanzıman, kaza/tapu bilgisi) ilan fiyatını (`price`) tahmin etmek.
**Veri:** `used_cars.csv`, 4.009 kayıt × 12 sütun, zip içindedir. Kaynak:
[Kaggle – Used Car Price Prediction Dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset)
(Taeef Najib, CC BY 4.0). Ayrıntı: [VERI_KAYNAGI.md](VERI_KAYNAGI.md).

## Sonuçlar

Altı algoritma ve bir referans model, eğitim verisinde 5 katlı çapraz doğrulama
(CV) ile karşılaştırıldı. Hata birimi veri setindeki `$` fiyattır.

| Yöntem | CV MAE | Test MAE | Test medyan hata | Test R² |
|---|---:|---:|---:|---:|
| Gradient Boosting | 8.711 | 16.310 | 3.730 | 0,137 |
| SVR (RBF) | 8.740 | 15.594 | 3.925 | 0,184 |
| Random Forest | 9.566 | 16.435 | 4.500 | 0,153 |
| kNN Regresyon | 10.588 | 17.327 | 4.726 | 0,166 |
| Lineer Regresyon | 11.526 | 19.439 | 5.002 | 0,074 |
| Regresyon Ağacı | 12.893 | 19.270 | 5.712 | 0,191 |
| Medyan başlangıç | 25.641 | 32.866 | 14.928 | -0,018 |

- **Seçilen model: Gradient Boosting** (en düşük CV MAE). SVR ile farkı katlar
  arası oynamadan çok küçük; ikisi pratikte eşit sayılmalıdır. Testte SVR'nin
  MAE'si daha düşük çıktı, seçim buna göre değiştirilmedi.
- **R² neden düşük?** R² büyük hataların karesine duyarlıdır ve testte eğitimdekilerden
  çok daha pahalı birkaç araç var. 2005 Maserati Quattroporte kaydı (ilan fiyatı
  2.954.083; veri setindeki diğer Quattroporte ilanlarında en yüksek 125.900) tek başına karesel
  hatanın yaklaşık %61'ini oluşturuyor ve hatalı giriş olabilir. Bu kayıt ölçüm dışı
  bırakılınca R² 0,137'den 0,305'e çıkıyor. Kalan farkta Bugatti Veyron ve Porsche
  Carrera GT gibi çok pahalı araçlar etkili. Asıl sonuç tüm test verisidir, kayıt
  silinmedi (`reports/models/outlier_effect.csv`).
- **Ek analizler:** parametre duyarlılığı, log hedef etkisi, özellik önemi, alt grup
  hataları ve ayrı bir fiyat grubu sınıflandırması.

## Kurulum

Python 3.9–3.12 gerekir. Proje klasöründe:

```bash
# Mac / Linux
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

```powershell
# Windows
py -3.12 -m venv .venv-windows
.\.venv-windows\Scripts\python.exe -m pip install -r requirements.txt
```

Notebook için `requirements-notebook.txt` kurulur: [JUPYTER_KULLANIM.md](JUPYTER_KULLANIM.md).
Ek kurulum notları: [KURULUM.md](KURULUM.md).

## Çalıştırma

Hazır sonuçları görmek için hiçbir şey çalıştırmak gerekmez:
`Veri_Madenciligi_Adim_Adim.ipynb` ve `arayuz/index.html` kayıtlı çıktıları içerir.

Baştan üretmek için komutlar bu sırayla çalıştırılır (`python` yerine yukarıdaki
ortamın Python'u). Rastgelelik her yerde `seed = 42` ile sabittir.

```text
python eda.py                       # keşifsel analiz
python clean_data.py                # temizleme
python feature_engineering.py       # motor ve şanzıman özellikleri
python prepare_regression.py        # %80/%20 bölme, ön işleme
python prepare_clustering.py        # keşif amaçlı ölçekli matris
python course_extensions.py         # PCA, ölçekleme, benzer araçlar
python train_models.py              # 6 algoritma, CV, test (en uzun adım, birkaç dakika)
python parametre_duyarliligi.py     # parametre ve log hedef analizi
python model_insights.py            # özellik önemi, hata grupları
python update_notebook_results.py   # notebook'un 8–14. bölümleri
python arayuz_olusturma.py          # arayuz/index.html
python verify_project.py            # hazırlık çıktılarının kontrolü
python verify_extensions.py         # model çıktılarının kontrolü
```

## Dosya yapısı

| Yol | İçerik |
|---|---|
| `used_cars.csv` | Ham veri (değiştirilmez) |
| `data/` | Temizlenmiş/özellikli veri, eğitim-test bölmesi, kayıtlı model |
| `reports/models/` | Karşılaştırma tablosu, CV sonuçları (`cv_1`–`cv_7`), test tahminleri, grafikler |
| `reports/sensitivity/` | Parametre duyarlılığı ve log hedef karşılaştırması |
| `reports/insights/` | Özellik önemi, hata grupları, en büyük hatalar |
| `reports/eda`, `cleaning`, `features`, `regression`, `clustering`, `course` | Hazırlık adımlarının raporları |
| `Veri_Madenciligi_Adim_Adim.ipynb` | Adım adım anlatım |
| `arayuz/index.html` | İnternetsiz çalışan sunum ekranı |

`main.py` ilk örnek koddur, analizde kullanılmaz. `dosya_ozeti.py` doğrulama yardımcısıdır.

## Temel kararlar

- **Test verisi ayrı tutuldu.** Doldurma, ölçekleme ve kodlama her CV katında yalnız
  o katın eğitim kısmından öğrenilir (`Pipeline`). Parametreler yalnız CV ile seçildi.
- **Medyanla doldurma:** uç değerlerden ortalamaya göre daha az etkilenir.
- **`Unknown` kategorisi:** eksik kaza bilgisi "kazasız" demek değildir.
- **StandardScaler:** kNN ve SVR uzaklık kullandığı için gereklidir.
- **Log hedef:** fiyat dağılımı sağa çarpıktır; ham ve log fiyat her algoritmada
  ayrı denendi ve CV'ye göre seçildi.
- **MAE ile seçim:** fiyat biriminde okunur, birkaç uç fiyattan RMSE'ye göre daha az etkilenir.

## Sınırlılıklar

- Veri toplama tarihi bilinmediği için araç yaşı hesaplanmadı.
- Motor bilgileri metinden kurallarla çıkarıldı, dış kaynakla doğrulanmadı.
- Çok pahalı araçlar az olduğundan model bunları düşük tahmin ediyor.
- İlk sürümün test sonuçları görüldükten sonra SVR, log hedef ve geniş parametre
  aralıkları eklendi. Seçimler yalnız CV ile yapıldı, ancak test seti tamamen el
  değmemiş sayılmaz.
- Kümeleme modeli kurulmadı; `prepare_clustering.py` çıktısı yalnız benzer araç
  aramasında kullanılır.

## Kullanılan araçlar

- **Kütüphaneler:** pandas, numpy, scikit-learn, scipy, matplotlib, seaborn, joblib, JupyterLab
- **Yapay zekâ araçları:** ChatGPT/Codex ve Claude; kod yazımı, kod denetimi ve
  belgelerin düzenlenmesinde kullanıldı.
