# Modeli Anlama ve Örnek Tahminler

Hocanın istediği beş algoritma, CV/test karşılaştırması ve kazanan seçimi aynen korundu. Kayıtlı model yeniden ayarlanmadı.
## Özellik etkisi
Sabit seçilmiş model, eğitim verisinin beş katında yeniden kopyalanıp eğitildi. Her katın ön işlemesi yalnız o katın eğitiminde öğrenildi; doğrulama sütunları üç kez karıştırılarak MAE artışı hesaplandı. Bu kopyalar kayıtlı modeli değiştirmez.
En yüksek ortalama etki: milage (MAE artışı 7165.41).
Etki nedensellik değildir. İlişkili motor değişkenleri birbirinin etkisini örtebilir; negatif değer karıştırmanın bu örneklerde hatayı azalttığını gösterir. Aynı CV model seçiminde de kullanıldığı için bu bağımsız bir değerlendirme değildir. Std güven aralığı değildir. Otomatik sütun silinmedi.
## Model hangi araçlarda zorlanıyor?
Fiyat üçte birlik sınırları, yıl ve mesafe medyanları sadece eğitim verisinden alındı. Test gruplarında MAE, medyan mutlak hata, RMSE ve ortalama artık raporlandı. Fiyat grubu sadece sonradan hata analizi içindir; model girdisi değildir.
Yıl grupları gerçek araç yaşı değildir; veri toplama tarihi bilinmiyor. Grupların örnek sayıları farklıdır, uç değerler ortalamayı etkileyebilir. Bu sonuçlarla yeniden model/parametre seçilmedi.
```text
  dimension                      group  count      MAE  median_absolute_error      RMSE  mean_residual
price_group          Alt fiyat aralığı    269  3769.30                2922.95   5349.67       -2083.88
price_group         Orta fiyat aralığı    277  6531.20                5210.50   8783.30       -2275.73
price_group          Üst fiyat aralığı    256 43189.35               11289.55 236466.34       35100.26
 year_group Model yılı medyanı ve altı    427 22111.28                3616.41 182312.29       15582.61
 year_group Model yılı medyanının üstü    375 11834.78                7379.81  20074.57        3042.55
miles_group     Mesafe medyanı ve altı    419 29030.47                7721.72 184920.81       18363.69
miles_group     Mesafe medyanının üstü    383  4479.87                3157.50   6391.82         261.99
```
## Gerçek fiyat ve tahmin ekranı
Arayüzde testteki 802 araçtan biri ve kayıtlı yedi yöntem sonucundan biri seçilir. Gerçek fiyat, tahmin, yönlü ve mutlak hata görünür. Bu ekran yeni kullanıcı girdisine canlı tahmin yapmaz, kayıtlı test sonuçlarını gösterir. Fiyat bilgisi tahminin girdisi değildir.
## Sonuç ve sınırlar
CV MAE ile Gradient Boosting seçildi; test MAE’sinde Random Forest daha düşük. Bu farklılık gizlenmedi. Uç fiyatlar nedeniyle düşük test R² ve yüksek RMSE var; tüm araçlar için güvenilir piyasa fiyatı verdiği iddia edilemez.
Mevcut test hataları artık inceleme amaçlı görüldü; gelecekte bu bulgularla model geliştirilecekse yeni bağımsız değerlendirme verisi veya uygun iç içe doğrulama gerekir.
Kaynaklar, beş modelin karşılaştırma dosyaları ve kayıtlı seçili model SHA-256 ile kontrol edildi; değişmedi.
