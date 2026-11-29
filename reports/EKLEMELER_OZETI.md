# Son Eklemeler — Kısa Rapor

## Son iyileştirme

Hocanın beş algoritmada deneme, performans karşılaştırma ve iyi yöntemi belirleme
istekleri aynen korundu. Kayıtlı model ve önceki skorlar değişmedi.

- Eğitim CV katlarında özellik karıştırma etkisi grafiği eklendi.
- Düşük/orta/yüksek fiyat ile yıl/mesafe gruplarında test hata analizi eklendi.
- 802 test aracından biri ve yöntem seçilerek gerçek fiyat, tahmin ve hatanın
  görülebildiği ekran eklendi; bu yeni araca canlı tahmin değildir.
- Sonuçların nasıl yorumlanacağı ve sınırları açıklandı; Notebook bölüm 14 güncellendi.

Ayrıntı: `reports/insights/YORUMLAMA_RAPORU.md`.

## Neler eklendi?

- Beş fiyat tahmin algoritması: Lineer Regresyon, kNN Regresyon, Regresyon Ağacı,
  Random Forest ve Gradient Boosting.
- Medyan başlangıç yöntemi ve logaritmik hedefli lineer model deneyi.
- Eğitim verisinde 5 katlı çapraz doğrulama ve parametre karşılaştırması;
  her katın ön işlemesi yalnızca o katın eğitiminde öğrenildi.
- MAE, RMSE, R²; gerçek/tahmin grafiği, artık analizi, ağaç görseli ve
  eğitim/doğrulama hata karşılaştırması.
- Ayrı fiyat grubu sınıflandırması: karar ağacı, kNN ve Gaussian Naive Bayes;
  çoğunluk başlangıç yöntemi, karışıklık matrisi, precision/recall/F1 ve ROC-AUC.
  Etiket eğitim fiyat medyanından oluşturulur; gerçek piyasa segmenti değildir.
- 18 sütun için veri sözlüğü; Min-Max/Standard/Robust ölçekleme karşılaştırması;
  eşit genişlik ve eşit frekansla mesafe gruplama.
- PCA ile iki boyutlu gösterim, Pearson/Spearman ve karşılıklı bilgi analizi;
  hedef ilişkileri yalnızca eğitim bölümünde hesaplandı.
- Öklid/Manhattan ile benzer araçlar; marka bazında özetler ve rastgele/katmanlı
  örnekleme karşılaştırması.
- Notebook'ta 8–13. bölümler ve kayıtlı sonuçlar; arayüzde Model sonuçları sekmesi.

## Hangi yöntem daha iyi çıktı?

Önceden belirlenen seçim ölçütü **eğitimde 5 katlı doğrulama MAE**:

- Gradient Boosting: **10.327,26**.
- Random Forest: **10.448,24**.
- kNN Regresyon: **10.847,80**.
- Lineer Regresyon (log hedef): **11.526,36**.
- Regresyon Ağacı: **13.669,19**.
- Lineer Regresyon: **15.668,16**.
- Medyan başlangıç: **25.641,25**.

Bu ölçüte göre **Gradient Boosting seçildi**. İki ilk model arasındaki küçük
fark kesin/istatistiksel üstünlük kanıtı değildir.

Seçilen modelin sabit test sonuçları: **MAE 17.306,18; RMSE 133.734,25;
R² 0,125**. Test MAE'sinde Random Forest daha düşük (**16.986,07**) çıktı;
test sonucuyla seçim geriye dönük değiştirilmedi. Test R²/RMSE sıralaması
MAE sıralamasından farklıdır; her ölçütte aynı model kazanmaz.

Testte 2.954.083 fiyatlı tek bir kayıt toplam karesel hatanın yaklaşık %59'unu
oluşturuyor. Eğitimde en yüksek fiyat 749.950. Uç kayıtlar silinmedi;
sonuçlar güçlü piyasa genellemesi veya ticari fiyatlama başarısı göstermiyor.

Ayrı sınıflandırma deneyinde CV macro-F1 ile **kNN** seçildi; test macro-F1
yaklaşık **0,888**, ROC-AUC **0,958**. Bu sonuç fiyat tahmininde %88,8 doğruluk
anlamına gelmez; yalnızca yapay ikili fiyat grubu görevinin sonucudur.

PCA'nın ilk iki bileşeni varyansın **%81,62**'sini temsil ediyor; bu bir model
başarı oranı veya kümeleme skoru değildir.

## Kontroller ve kullanım

Yeni model ayrı süreçte yeniden yüklendi; kaydedilen test tahminleri ve skorları
tekrar hesaplandı. Kaynak dosyalar, PCA, örnek eşleşmeleri, aralık sayımları
ve eski hazırlık çıktıları doğrulandı. Arayüzde sonuç tablosu ve benzer araç
seçimi tarayıcıda kontrol edildi.

Notebook'un önceden değiştirilmiş hücreleri korundu. Yeni hücreler Python ile
çalıştırılıp çıktıları kaydedildi; bütün defter gerçek Jupyter çekirdeğinde bu
çalışmada yeniden çalıştırılmadı. Notebook'u açarak kayıtlı sonuçlar görülebilir.
Kurulum yapılmadı. Çalışan Windows ortamındaki yardımcı paket sürümleri
requirements.txt ile birebir aynı değil; tam sürümler reports/models/results.json
içindeki runtime_versions alanında kayıtlı. Yeni model eğitiminin Mac doğrulaması
henüz yapılmadı.

Kısa gösterim: `arayuz/index.html` → **Model sonuçları**.
Ayrıntı: `reports/models/MODEL_RAPORU.md`, `reports/course/DERS_EKLERI_RAPORU.md`.
Ham CSV, temizlenmiş/özellikli kaynaklar ve önceki eğitim/test bölmesi korundu.
Kümeleme algoritması çalıştırılmadı. Commit veya push yapılmadı.
