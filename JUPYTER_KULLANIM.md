# Jupyter Notebook: Mac ve Windows

## Yeni ders/model sonuçları

Defterin 8–14. bölümlerinde altı regresyon algoritması, parametre duyarlılığı, CV/test karşılaştırması,
PCA, ölçekleme, benzer araçlar ve ayrı fiyat grubu sınıflandırması bulunur.
Bu ek hücreler mevcut sonuçları okur; Run All model eğitimini başlatmaz.
Mevcut ilk hücreler korunmuştur. Sonuçlar kaydedildiğinden çalıştırmadan da
görülebilir. Yeni ek hücreler Python ile doğrulandı; defterin tamamı bu yeni
sürümüyle gerçek Jupyter çekirdeğinde yeniden çalıştırılmadı.
Tekrar eğitim istenirse README'deki yeni üretim sırası izlenir.
Aşağıdaki önceki Mac çekirdek doğrulaması yalnız ilk 12 kod hücresine aittir.

Mevcut analiz kodları, veriler ve arayüz değişmeden kullanılır.
Notebook için ayrı `.venv-notebook` ortamı vardır; `.venv` veya `.venv-windows`
üzerine kurulum yapılmaz. Ortam klasörleri paylaşılmaz; her bilgisayar kendi
ortamını oluşturur. Yeni ortam ve Notebook kontrol noktaları Git dışında tutulur.

## Windows: ilk kurulum

Proje klasörünü VS Code'da açın; Terminal → New Terminal ile PowerShell açın.
Python **3.12, 64 bit** kullanın. `py -3.12 --version` çalışmıyorsa Python 3.12
kurulumunu tamamlayın; bu komutlar Python'un kendisini kurmaz.

```powershell
py -3.12 --version
py -3.12 -m venv .venv-notebook
.\.venv-notebook\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv-notebook\Scripts\python.exe -m pip check
.\.venv-notebook\Scripts\python.exe -m jupyterlab Veri_Madenciligi_Adim_Adim.ipynb
```

Çalışan `.venv-notebook` ortamı zaten varsa ortam oluşturma adımını tekrarlamayın.
Tam Python yolunu kullandığımız için PowerShell `Activate.ps1` çalıştırma izni
veya sistem genelinde paket kurulumu gerekmez.

## Mac: ilk kurulum

Proje klasöründe Terminal açın. Bu projedeki sabit paketler için Python 3.9–3.12
kullanın. `python3 --version` ile kontrol edin; Python 3.13 ve üzerini bu listeyle
kullanmayın. Mac'te ayrı ortam oluşturulup kurulum yapıldıysa tekrar kurmayın.

```bash
python3 --version
python3 -m venv .venv-notebook
.venv-notebook/bin/python -m pip install -r requirements-notebook.txt
.venv-notebook/bin/python -m pip check
.venv-notebook/bin/python -m jupyterlab Veri_Madenciligi_Adim_Adim.ipynb
```

## Sonraki açılışlar

Yalnızca son `-m jupyterlab ...` komutunu çalıştırın. JupyterLab yerel tarayıcıda
açılır; port meşgulse farklı bir port seçebilir. İlk kurulumda internet gerekir;
sonraki yerel kullanımda uzak sunucu gerekmez. Terminaldeki oturum bağlantısını
ve erişim belirtecini başkalarıyla paylaşmayın. JupyterLab'i kapatmak için
terminalde Ctrl+C kullanıp kapatma sorusunu onaylayın.

## Doğru çekirdeği seçme

- JupyterLab'i yukarıdaki ayrı ortam komutuyla başlatın; **Python 3 (ipykernel)** seçin.
- VS Code kullanıyorsanız Jupyter uzantısı kurulu olmalı. Notebook'un sağ üstündeki
  **Select Kernel → Python Environments** üzerinden `.venv-notebook` seçin.
  Windows'taki yorumlayıcı `Scripts/python.exe`, Mac'teki `bin/python` yolundadır.
- VS Code uzantıları bu hazırlıkta otomatik kurulmaz.
- İlk hücre **Çekirdek ortamı: .venv-notebook** yazmalıdır.
- Kernel → **Restart Kernel and Run All Cells** ile tüm hücreleri sırayla çalıştırın.

Son hücrede `SON KONTROL GEÇTİ` ve `BÜTÜNLÜK KONTROLÜ GEÇTİ` görülmelidir.
Grafik, tablolar ve hücre sonuçları deftere kaydedilmiştir; çalıştırmadan da okunabilir.

## İşleyiş ve doğrulama sınırı

Defter mevcut temizleme/özellik işlevlerini yalnızca bellekte gösterir ve kayıtlı
çıktılarla karşılaştırır. Kayıtlı ön işleyicilere yalnızca `transform` uygulanır;
yeni model, yeni analiz yöntemi veya dosya üreten ana akış çalıştırılmaz.
Ham/temiz/özellikli CSV'ler, `data/`, `reports/` ve Python dosyaları yanında olmalıdır.
Notebook'u tek başına başka klasöre taşımak çalıştırma için yeterli değildir.

Mac'te 31 Ekim 2026 tarihinde gerçek Jupyter çekirdeğinde 12 kod hücresi
başarıyla çalıştırıldı ve dosya bütünlüğü kontrolü geçti. Bu otomatik test
ortamında çekirdek kapanırken işletim sisteminin süreç listesine erişim izni
uyarısı görüldü; hücre çalıştırma hatası oluşmadı. Windows işletim sisteminde
aynı test henüz yapılmadığından Windows'ta sıfır hata garantisi verilemez;
arkadaşınız kurulum ve **Run All** adımını kendi bilgisayarında tamamlamalıdır.
`requirements-notebook.txt` ortak doğrudan sürümleri sabitler; yardımcı paketler
Python ve işletim sistemine göre farklı olabilir.

## Sık karşılaşılan durumlar

- **ModuleNotFoundError:** Önce doğru `.venv-notebook` çekirdeğinin seçildiğini
  kontrol edin; kurulum komutunu da aynı ortamın Python'u ile çalıştırın.
- **NameError:** Aradaki hücreler atlanmış olabilir; Restart Kernel and Run All Cells kullanın.
- **FileNotFoundError:** Terminal/Notebook proje klasöründe olmalıdır. Gerekirse
  ilk hücredeki `PROJECT_DIR` değişkenine kendi proje klasörünüzü yazın.
- **scikit-learn sürümü uymuyor:** `requirements-notebook.txt` ile kurulan ayrı
  ortamı seçin. Kayıtlı ön işleyicileri farklı sürümle açmak yerine sürümü eşleştirin.
- **Kurulum hata veriyor:** Hata çıktısını paylaşın; mevcut çalışan analiz ortamını
  silmeyin ve sistem Python'una rastgele paket kurmayın.

Mac'in sistem Python 3.9 kurulumunda Jupyter açılışında LibreSSL/urllib3 uyumluluk
uyarısı görülebilir. Yerel Notebook hücre testi bu uyarıya rağmen geçti. Bu,
Windows hatası veya veri değişikliği değildir. Dış HTTPS servislerine erişim
gereken başka işlerde modern Python 3.12 tercih edilmelidir; mevcut analiz
ortamının Python sürümü bu işlemde değiştirilmedi.
