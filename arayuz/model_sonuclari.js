// Yerel HTML'e gömülü sonuçlar. Model tarayıcıda eğitilmez.
if (D.models && D.course) {
  const M=D.models,C=D.course;
  const resultTable=(headers,rows)=>'<div class="table-wrap"><table><thead><tr>'+headers.map(h=>'<th>'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
  const imagePanel=(key,title)=>'<details class="card"><summary>'+esc(title)+'</summary><img style="width:100%;height:auto;margin-top:12px" alt="'+esc(title)+'" src="'+D.extra_images[key]+'"></details>';
  const nav=document.querySelector('nav');
  const button=document.createElement('button');button.dataset.view='models';button.textContent='Model sonuçları';nav.appendChild(button);
  const panel=document.createElement('section');panel.id='models';panel.className='section';panel.hidden=true;
  panel.innerHTML='<div class="eyebrow">Ders 2–7 uygulamaları</div><h1>Algoritmaları karşılaştırın.</h1><p class="lead">Beş regresyon ailesi, medyan başlangıç yöntemi ve log-hedef deneyi. Seçim yalnızca eğitimde 5 katlı doğrulama MAE’sine göre yapıldı; test model seçiminde kullanılmadı.</p>'+
    '<div class="stats">'+stat('CV ile seçilen',M.selected_model,'Daha düşük doğrulama MAE')+stat('Test MAE',fmt(M.selected_test_metrics.MAE),'Fiyatın $ gösteriminde mutlak hata')+stat('Test R²',Number(M.selected_test_metrics.R2).toFixed(3),'Yüzde doğruluk değildir')+stat('PCA temsili','%'+fmt(C.pca_total_explained_variance*100),'İlk 2 bileşenin açıkladığı varyans')+'</div>'+
    '<div class="card"><h2>Regresyon karşılaştırması</h2><p>CV sırasına göre gösterilir. Testte başka bir model daha düşük hata verebilir; bu sonuç seçimi geriye dönük değiştirmez. Katlar arası farklar nedeniyle küçük CV farkları kesin üstünlük kanıtı değildir.</p>'+resultTable(['Yöntem','CV MAE','CV std','Test MAE','Test RMSE','Test R²'],M.scores.map(r=>[r.model,fmt(r.cv_MAE),fmt(r.cv_MAE_std),fmt(r.test_MAE),fmt(r.test_RMSE),r.test_R2.toFixed(3)]))+'<p class="note">Uç fiyatlar korundu. Büyük test hataları ve düşük R² nedeniyle bu deney ticari fiyatlama veya ekspertiz aracı değildir.</p></div>'+
    imagePanel('comparison','Doğrulama hata karşılaştırması')+imagePanel('diagnostics','Gerçek fiyat, tahmin ve hata dağılımı')+imagePanel('tree','Regresyon ağacının ilk seviyeleri · ölçeklenmiş eşikler')+
    '<div class="card"><h2>Ayrı sınıflandırma deneyi</h2><p>'+esc(M.classification.description)+'</p><p>Fiyat girdiye alınmadı. CV macro-F1 ile seçilen: <b>'+esc(M.classification.selected_by_cv)+'</b>.</p>'+resultTable(['Yöntem','CV macro-F1','Test accuracy','Test macro-F1','Test ROC-AUC'],M.classification.scores.map(r=>[r.model,r.cv_macro_F1.toFixed(3),r.test_accuracy.toFixed(3),r.test_macro_F1.toFixed(3),r.test_ROC_AUC.toFixed(3)]))+'<h3>Karışıklık matrisleri</h3><p>Satırlar gerçek [0,1], sütunlar tahmin [0,1] fiyat grubudur.</p>'+resultTable(['Yöntem','Gerçek 0 → tahmin 0 / 1','Gerçek 1 → tahmin 0 / 1'],M.classification.scores.map(r=>[r.model,r.confusion_matrix[0].join(' / '),r.confusion_matrix[1].join(' / ')]))+'</div>'+imagePanel('roc','Fiyat grupları için ROC eğrileri')+
    '<div class="card"><h2>Benzer araçları bul</h2><p>Fiyat mesafeye dahil değildir. Motor bilgisi medyanla doldurulmuş araçlar yapay olarak yakınlaşabilir. Fiyatlar yalnızca bağlamdır.</p><div class="toolbar"><label>Araç <select id="neighbor-car" aria-label="Benzerlik için araç"></select></label><label>Uzaklık <select id="neighbor-metric"><option value="euclidean">Öklid</option><option value="manhattan">Manhattan</option></select></label></div><div id="neighbor-results"></div></div>'+
    imagePanel('pca','PCA: 5 teknik özelliğin 2 boyutta gösterimi · küme etiketi yok')+imagePanel('scalers','Min-Max / Standard / Robust ölçekleme karşılaştırması')+
    '<div class="card"><h2>Mesafeyi aralıklara ayırma</h2><p>Tüm veri üzerinde keşif amaçlı: eşit genişlik (uniform) ve eşit frekans (quantile). Birim mil; son aralık üst sınırı içerir.</p>'+resultTable(['Yöntem','Aralık','Alt sınır (mil)','Üst sınır (mil)','Kayıt'],C.discretization.map(r=>[r.method,r.bin,fmt(r.left_miles),fmt(r.right_miles),r.count]))+'</div>'+
    '<div class="card"><h2>Özellik ilişkileri · yalnızca eğitim verisi</h2><p>MI istatistiksel bağımlılık tahminidir; nedensellik veya otomatik özellik silme kararı değildir.</p>'+resultTable(['Özellik','Pearson / fiyat','Spearman / fiyat','Karşılıklı bilgi'],C.relations.map(r=>[r.feature,r.pearson_price.toFixed(3),r.spearman_price.toFixed(3),r.mutual_information.toFixed(3)]))+'</div>'+
    '<div class="card"><h2>Veri sözlüğü</h2>'+resultTable(['Sütun','Anlam','Ölçek','Birim / not'],D.dictionary.map(r=>[r.column,r.meaning,r.measurement_scale,r.unit_or_note]))+'</div>'+
    '<details class="card"><summary>Model yöntemleri, sonuçlar ve sınırlar</summary><pre class="report">'+esc(D.reports.models)+'</pre></details><details class="card"><summary>Ders ekleri yöntem raporu</summary><pre class="report">'+esc(D.reports.course)+'</pre></details>';
  const layout=document.createElement('style');
  layout.textContent='#models .stats{grid-template-columns:repeat(4,minmax(0,1fr))}#models .stat{min-width:0;padding:16px}#models .stat strong{font-size:23px;overflow-wrap:anywhere}#models .table-wrap{max-width:100%;overflow-x:auto}#models .card{margin:18px 0}#models select{max-width:100%}@media(max-width:1000px){#models .stats{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:500px){#models .stats{grid-template-columns:1fr}}';
  document.head.appendChild(layout);
  const footer=document.querySelector('footer');
  document.querySelector('main').insertBefore(panel,footer.previousElementSibling);
  button.onclick=()=>{currentView='models';document.querySelectorAll('.section').forEach(s=>s.hidden=s.id!=='models');document.querySelectorAll('nav button').forEach(b=>{b.classList.toggle('active',b===button);if(b===button)b.setAttribute('aria-current','page');else b.removeAttribute('aria-current');});window.scrollTo({top:0,behavior:'smooth'});};
  const features=D.tables.features,ci=col=>features.columns.indexOf(col);
  $('neighbor-car').innerHTML=features.rows.map((r,i)=>'<option value="'+i+'">'+(i+1)+' · '+esc(r[ci('brand')]+' '+r[ci('model')]+' '+r[ci('model_year')])+'</option>').join('');
  function showNeighbors(){
    const index=Number($('neighbor-car').value),q=C.similarity_matrix[index],metric=$('neighbor-metric').value;
    const nearest=C.similarity_matrix.map((r,i)=>({index:i,distance:metric==='manhattan'?r.reduce((s,v,j)=>s+Math.abs(v-q[j]),0):Math.sqrt(r.reduce((s,v,j)=>s+(v-q[j])**2,0))})).filter(r=>r.index!==index).sort((a,b)=>a.distance-b.distance||a.index-b.index).slice(0,5);
    $('neighbor-results').innerHTML=resultTable(['Araç','Yıl','Fiyat ($ gösterimi)','Uzaklık','Doldurulmuş teknik alan'],nearest.map(n=>{const r=features.rows[n.index];return [r[ci('brand')]+' '+r[ci('model')],r[ci('model_year')],fmt(r[ci('price')]),n.distance.toFixed(4),C.features.filter(c=>r[ci(c)]==='').length];}));
  }
  $('neighbor-car').onchange=showNeighbors;$('neighbor-metric').onchange=showNeighbors;showNeighbors();
  if(D.insights){
    const I=D.insights;
    const block=document.createElement('div');
    block.innerHTML='<div class="card"><h2>Bir test aracının tahminini incele</h2><p>802 test aracının kayıtlı sonuçlarıdır. Gerçek fiyat tahmin girdisi değildir; yeni araç için canlı ekspertiz yapılmaz.</p><div class="toolbar"><label>Araç <select id="prediction-car" aria-label="Tahmini incelenecek test aracı"></select></label><label>Yöntem <select id="prediction-model" aria-label="Tahmin yöntemi"></select></label></div><div id="prediction-values" class="stats"></div><p id="prediction-note" class="note"></p></div>'+
      '<div class="card"><h2>Sonuçları nasıl yorumlamalıyız?</h2><p><b>Hocanın istediği beş algoritmalı karşılaştırma aşağıda aynen duruyor.</b> CV MAE ile Gradient Boosting seçildi. Test MAE’sinde Random Forest daha düşük; küçük farklar kesin üstünlük kanıtı değil. Büyük uç fiyatlar ve düşük test R² nedeniyle bütün araçlar için güvenilir piyasa tahmini iddiası yok.</p><p>Özellik etkileri ve alt grup hataları açıklama amaçlıdır; bunlara bakarak modeller yeniden ayarlanmadı.</p></div>'+
      imagePanel('feature_importance','Tahminde hangi özellikler etkili? · eğitim CV sütun karıştırma')+
      '<div class="card"><h2>Model hangi araçlarda zorlanıyor?</h2><p>Grupların sınırları eğitim verisinden sabitlendi. Her boyutun toplamı 802 test aracıdır; boyutlar birbiriyle örtüşür. Model yılı araç yaşı değildir.</p>'+resultTable(['Boyut','Grup','Kayıt','MAE','Medyan mutlak hata','RMSE'],I.groups.map(g=>[({price_group:'Fiyat',year_group:'Model yılı',miles_group:'Mesafe'})[g.dimension],g.group,g.count,fmt(g.MAE),fmt(g.median_absolute_error),fmt(g.RMSE)]))+'</div>'+imagePanel('error_groups','Test hataları: fiyat, model yılı ve mesafe grupları');
    panel.querySelector('.stats').after(block);
    $('prediction-car').innerHTML=I.records.map((r,i)=>'<option value="'+i+'">'+esc(r.brand+' '+r.model+' · '+r.model_year+' · kayıt '+r.source_csv_row)+'</option>').join('');
    $('prediction-model').innerHTML=I.models.map(m=>'<option>'+esc(m)+'</option>').join('');
    $('prediction-model').value=I.selected_model;
    function showPrediction(){const r=I.records[Number($('prediction-car').value)],m=$('prediction-model').value,p=r.predictions[m],e=r.actual_price-p;
      $('prediction-values').innerHTML=stat('Gerçek fiyat',fmt(r.actual_price),'$ gösterimi')+stat('Kayıtlı tahmin',fmt(p),'$ gösterimi')+stat('Mutlak hata',fmt(Math.abs(e)),'$ gösterimi')+stat('Mutlak yüzde hata','%'+fmt(Math.abs(e)/r.actual_price*100),'Güven veya doğruluk oranı değildir');
      $('prediction-note').textContent=fmt(r.miles)+' mil · Gerçek − tahmin: '+fmt(e)+' · '+(e>0?'Model düşük tahmin etmiş.':e<0?'Model yüksek tahmin etmiş.':'Tahmin gerçek fiyatla aynı.');
    }
    $('prediction-car').onchange=showPrediction;$('prediction-model').onchange=showPrediction;showPrediction();
    const detail=document.createElement('details');detail.className='card';detail.innerHTML='<summary>Özellik etkisi ve hata analizi: yöntemler ve sınırlar</summary><pre class="report">'+esc(D.reports.insights)+'</pre>';panel.appendChild(detail);
  }
  slides.push('models');
}
