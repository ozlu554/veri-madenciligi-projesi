# Modeli Anlama ve Örnek Tahminler

Bu inceleme altı algoritmalı karşılaştırmada CV ile seçilen modeli açıklar; kayıtlı modeli yeniden ayarlamaz.
## Özellik etkisi
Sabit seçilmiş model, eğitim verisinin beş katında yeniden kopyalanıp eğitildi. Her katın ön işlemesi yalnız o katın eğitiminde öğrenildi; doğrulama sütunları üç kez karıştırılarak MAE artışı hesaplandı. Bu kopyalar kayıtlı modeli değiştirmez.
En yüksek ortalama etki: milage (MAE artışı 7724.64).
Etki nedensellik değildir. İlişkili motor değişkenleri birbirinin etkisini örtebilir; negatif değer karıştırmanın bu örneklerde hatayı azalttığını gösterir. Aynı CV model seçiminde de kullanıldığı için bu bağımsız bir değerlendirme değildir. Std güven aralığı değildir. Otomatik sütun silinmedi.
## Model hangi araçlarda zorlanıyor?
Fiyat üçte birlik sınırları, yıl ve mesafe medyanları sadece eğitim verisinden alındı. Test gruplarında MAE, medyan mutlak hata, RMSE ve ortalama artık raporlandı. Fiyat grubu sadece sonradan hata analizi içindir; model girdisi değildir.
Yıl grupları gerçek araç yaşı değildir; veri toplama tarihi bilinmiyor. Grupların örnek sayıları farklıdır, uç değerler ortalamayı etkileyebilir. Bu sonuçlarla yeniden model/parametre seçilmedi.
```text
  dimension                      group  count      MAE  median_absolute_error      RMSE  mean_residual
price_group          Alt fiyat aralığı    269  3062.46                2312.05   4251.74        -888.58
price_group         Orta fiyat aralığı    277  5057.78                3621.38   7413.74        -888.48
price_group          Üst fiyat aralığı    256 42404.48                8606.60 234844.66       29384.53
 year_group Model yılı medyanı ve altı    427 20755.48                2782.90 180185.65       16209.24
 year_group Model yılı medyanının üstü    375 11247.37                5527.66  27112.19         309.22
miles_group     Mesafe medyanı ve altı    419 27733.95                5577.43 183624.02       16385.80
miles_group     Mesafe medyanının üstü    383  3811.56                2698.10   5420.77         448.18
```
## Gerçek fiyat ve tahmin ekranı
Arayüzde testteki 802 araçtan biri ve kayıtlı yöntem sonuçlarından biri seçilir. Gerçek fiyat, tahmin, yönlü ve mutlak hata görünür. Bu ekran yeni kullanıcı girdisine canlı tahmin yapmaz, kayıtlı test sonuçlarını gösterir. Fiyat bilgisi tahminin girdisi değildir.
## Sonuç ve sınırlar
CV MAE ile Gradient Boosting seçildi; testte en düşük MAE SVR (RBF) yönteminde. Uç fiyatlar nedeniyle düşük test R² ve yüksek RMSE var; tüm araçlar için güvenilir piyasa fiyatı verdiği iddia edilemez.
Mevcut test hataları artık inceleme amaçlı görüldü; gelecekte bu bulgularla model geliştirilecekse yeni bağımsız değerlendirme verisi veya uygun iç içe doğrulama gerekir.
Kaynaklar, modellerin karşılaştırma dosyaları ve kayıtlı seçili model SHA-256 ile kontrol edildi; değişmedi.
