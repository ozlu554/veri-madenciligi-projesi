# Derslerle Bağlantılı Ek Analizler

## Yöntem ve sonuç
Kaynak data/used_cars_features.csv; satırlar/sütunlar değiştirilmedi. Çıktılar keşif amaçlıdır, mevcut regresyon girdilerine otomatik eklenmez.
- Veri sözlüğü: 18 sütunun anlamı/birimi/ölçüm ölçeği data_dictionary.csv içinde. Model yılı aralık, mesafe/fiyat oran, marka nominal ölçektir.
- Ölçekleme: aynı medyanla doldurulmuş sayısal veride Min-Max, StandardScaler, RobustScaler karşılaştırıldı; parametreler tüm veri üzerinden keşif amaçlı öğrenildi. Min-Max uç değerlere duyarlıdır; RobustScaler uçları silmez. Grafik scalers.png.
- Ayrıklaştırma: mil için 4 eşit genişlik ve 4 eşit frekans aralığı, sınırları ve sayımları discretization.csv içinde. Aralıklar soldan kapalı/sağdan açık; son aralık sağdan da kapalı. Bunlar piyasa segmenti değil, öğretim amaçlı aralıklardır.
- PCA: medyan doldurma ve StandardScaler sonrası 5 özellik 2 bileşene indirildi. İlk iki bileşen toplam varyansın %81.62'sini temsil ediyor. PCA grafiği kümeleme sonucu değildir; açıklanan varyans tahmin başarısı değildir.
- Benzer araçlar: mevcut RobustScaler matrisinde Öklid ve Manhattan mesafesi; fiyat girdiye alınmaz, kaynak araç kendisinden hariç tutulur. Arayüzde herhangi bir araç seçilebilir. Eksikleri aynı medyanla doldurmak yapay yakınlık yaratabilir; sonuçlarda doldurulan alan sayısı gösterilir.
- Özellik ilişkileri: yalnızca 3.207 eğitim kaydında Pearson, Spearman ve mutual_info_regression. Silindir sayısı ayrık olarak tanımlandı. MI tahmini örnekleme/doldurma yönteminden etkilenebilir; tek başına nedensellik veya özellik silme gerekçesi değildir. Etkileşimler nedeniyle düşük tek değişken ilişkisi yararsızlığı kanıtlamaz.
- Marka bazında özetleme ve yakıt türüne göre katmanlı/rastgele %25 örnekleme karşılaştırması eklendi. Örnekleme kalan tüm-veri analizini değiştirmez; 4.009 satırı azaltmak zorunlu değildir. Küçük katmanların sayıları yuvarlanabilir.

## Ders karşılıkları
Ders 2: ölçüm ölçekleri/veri kalitesi. Ders 3: mesafe, dönüşüm, ayrıklaştırma, PCA, örnekleme, birleştirme ve karşılıklı bilgi. Ders 5: mesafeye dayalı yöntemlerde ölçeklemenin önemi.

## Sınırlar
PCA/komşuluk motor sütunlarını tekrar ağırlıklandırabilir; teknik bilgiler dış kaynakla doğrulanmış değildir. Bu gösterimler satın alma veya ekspertiz önerisi değildir. PCA'da kategoriler yoktur. Hedefle özellik ilişkileri testte öğrenilmedi; otomatik özellik seçimi uygulanmadı.
