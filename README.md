# SpecGate: Yapay Zekâ ile Üretilmiş Görüntülerin Tespiti için Kapılı Uzamsal-Frekans Ağı

SpecGate, bir görüntünün gerçek bir fotoğraf mı yoksa yapay zekâ ile üretilmiş mi olduğunu ayırt eden çift kollu bir
derin öğrenme modelidir. Model, görüntüyü hem piksel düzleminde (uzamsal kol) hem de Fourier düzleminde (frekans kolu)
inceler. İki kolun katkısını her görüntü için öğrenilen bir kapı belirler.

Bu depo, modelin kaynak kodunu, eğitilmiş ağırlıklarını ve aşağıdaki soruyu inceleyen deneylerin tamamını içerir:

> **Yapay zekâ ile üretilmiş görüntü dedektörleri, gerçek görüntülerin JPEG sıkıştırmasından gelen spektral tepelere
> mi dayanıyor?**

GenImage gibi yaygın veri setlerinde gerçek görüntüler JPEG, üretilmiş görüntüler ise PNG biçimindedir. Bu nedenle
bir dedektör, görüntünün üretilmiş olup olmadığını değil, yalnızca JPEG ile sıkıştırılıp sıkıştırılmadığını öğrenebilir
(format yanlılığı). JPEG'in 8×8 bloklu yapısı Fourier spektrumunda düzenli aralıklı tepeler oluşturur. Bu çalışmada
söz konusu tepeler hedefli bir çentik filtresiyle silinerek modellerin bu ize ne ölçüde dayandığı ölçülmüştür.

## Öne çıkan bulgular

* **Format yanlılığı gerçektir.** Ham veride eğitilen SpecGate kendi test kümesinde %99,8 doğruluğa ulaşır. Üretilmiş
  görüntüler gerçeklerle aynı kalitede JPEG'e dönüştürüldüğünde doğruluk %75,8'e düşer. Hataların neredeyse tamamı,
  üretilmiş görüntülerin gerçek sanılmasıdır.
* **AUC ölçütüne göre JPEG tepelerine özgü bir bağımlılık saptanmamıştır.** Değiştirilmiş giriş katmanlı modellerin
  hiçbirinde D anlamlı biçimde pozitif değildir; hizalanmış testte JPEG tepelerini silmek, aynı enerjideki kontrol
  frekanslarını silmekten her zaman daha az zarar verir (D < 0). Ancak tepelerin silinmesi ham veride eğitilen
  SpecGate'in hizalanmış testteki doğruluğunu %75,8'den %82,1'e çıkarır; tepelerin karara kısmi bir katkısı bu nedenle
  dışlanamaz.
* **Veri hizalaması ve JPEG artırımı dayanıklılığı artırır.** JPEG artırımıyla eğitilen modeller hem tepe hem kontrol
  filtresine karşı daha az hassastır.
* **Değiştirilmiş giriş katmanı belirgin katkı sağlar.** Standart ResNet-18'e göre AUC +0,0059 artar
  (%95 GA [0,0048, 0,0071]). Frekans kolunun AUC'ye ölçülebilir bir katkısı yoktur. Kapı, frekans koluna ortalama
  yalnızca 0,07–0,13 ağırlık verir.
* **Hazır bir dedektör bu veride başarısız olur ve JPEG tepelerine dayanır.** ProGAN ile eğitilmiş Wang ve ark. modelleri
  başarısız olur (128×128 parçalarla AUC 0,53–0,63, tam çözünürlükte 0,63–0,72); bunlardan birinde D anlamlı biçimde pozitiftir.

---

## Yöntem

<p align="center"><img src="figures/pipeline.png" width="820" alt="Çalışmanın genel akışı"></p>

### Model

<p align="center"><img src="figures/specgate_architecture.png" width="820" alt="SpecGate mimarisi"></p>

* **Uzamsal kol:** ImageNet ile ön eğitilmiş ResNet-18. Giriş katmanı 3×3 evrişim, adım 1 ve maxpool'suz olacak şekilde
  değiştirilmiştir. Böylece ağ 128×128 çözünürlükte çalışır ve ilk katmanlarda yüksek frekanslı ayrıntılar kaybolmaz.
* **Frekans kolu:** Görüntünün gri seviye log-genlik Fourier spektrumunu, log(1 + |F|), alır. Dört evrişim bloğu
  (32–64–128–256 kanal) ve global ortalama havuzlama içerir. Toplam 388 bin parametredir.
* **Kapılı birleştirme:** İki kolun öznitelikleri 256 boyutlu uzaya izdüşürülür. Tek katmanlı bir kapı, her görüntü
  için softmax ağırlıkları (a_s, a_f) üretir. Ağırlıklı toplam, ikili sınıflandırıcıya verilir.

| Model | Açıklama | Parametre |
|---|---|---|
| **SpecGate** (`dual_mod`) | Değiştirilmiş girişli uzamsal kol + frekans kolu + kapılı birleştirme | 11,76 M |
| Uzamsal kol (`spatial_mod`) | Yalnızca değiştirilmiş girişli ResNet-18 (frekans kolu ablasyonu) | 11,30 M |
| Standart ResNet-18 (`spatial_std`) | 7×7 adım 2 + maxpool giriş katmanı (giriş katmanı ablasyonu) | 11,31 M |

### Veri ve veri koşulları

Deneylerde [Tiny-GenImage](https://www.kaggle.com/datasets/yangsangtai/tiny-genimage) veri seti (Kaggle, CC BY-NC-SA 4.0)
kullanılmıştır. Veri setinde yedi üreticiden (ADM, BigGAN, GLIDE, Midjourney, SD V1.5, VQDM,
Wukong) görüntüler ve ImageNet'ten gerçek görüntüler bulunur. Gerçek görüntülerin çoğunluğu QF 96 ile sıkıştırılmış
JPEG'dir. Üç koşulda da **aynı görüntüler** kullanılır, yalnızca sıkıştırma değişir:

| Koşul | Gerçek | Üretilmiş | Eğitimde artırım |
|---|---|---|---|
| **K1 – ham** | JPEG (QF 96, çoğunlukla 4:4:4) | PNG | kırpma, çevirme |
| **K2 – hizalanmış** | JPEG (QF 96, çoğunlukla 4:4:4) | JPEG (QF 96, 4:2:0) | kırpma, çevirme |
| **K3 – hizalanmış + artırım** | JPEG (QF 96, çoğunlukla 4:4:4) | JPEG (QF 96, 4:2:0) | kırpma, çevirme, rastgele JPEG (QF 70–100, p = 0,5) |

Hizalama JPEG kalitesini eşitler, ancak renk alt örneklemesini eşitlemez: seçimdeki 12.287 gerçek görüntünün 12.055'i
(%98,1) 4:4:4, üretilmiş görüntülerin tamamı 4:2:0 ile sıkıştırılmıştır (`scripts/13_jpeg_subsampling.py`,
`results/jpeg_subsampling.md`). Bu nedenle K2 ve K3'te iki sınıf arasında renk çözünürlüğü farkı kalmaktadır.

<p align="center"><img src="figures/fig2_samples_spectra.png" width="720" alt="Örnek görüntüler ve ortalama spektrumlar"></p>

Test kümesi 2.922 gerçek ve 2.922 üretilmiş görüntüden oluşur. Her görüntünün dört köşesinden ve merkezinden 128×128'lik
beş parça alınır ve olasılıkların ortalaması hesaplanır.

### Spektral tepe testi

<p align="center"><img src="figures/fig3_masks.png" width="720" alt="Tepe ve kontrol maskeleri"></p>

* **Tepe maskesi M_P:** 8 ve 16 piksel periyotlu JPEG tepelerine karşılık gelen 247 frekans katsayısını siler. Merkeze
  yakın düşük frekanslar korunur.
* **Kontrol maskesi M_C:** Tepe ızgarasının her iki eksende 4 katsayı kaydırılmış hâlidir; tepelerin arasına düşen 268 katsayıyı siler. İki maskenin sildiği katsayıların
  ortalama log-genliği eşleştirilmiştir (gerçek görüntülerde 7,02 ve 7,06; üretilmiş görüntülerde 6,36 ve 6,38).
* Filtre her renk kanalına Fourier düzleminde uygulanır ve görüntü geri dönüştürülür. Modelin iki kolu da aynı
  filtrelenmiş görüntüyü görür.

Tepe bağımlılığı şu şekilde ölçülür:

```
ΔAUC_P = AUC − AUC(tepe filtresiyle)
ΔAUC_C = AUC − AUC(kontrol filtresiyle)
D      = ΔAUC_P − ΔAUC_C
```

**D > 0** ise model, JPEG tepelerine aynı enerjideki rastgele frekanslardan daha fazla dayanıyor demektir.
Güven aralıkları, test kümesinden 1000 kez yerine koyarak örnekleme (eşleştirilmiş bootstrap) ile hesaplanır.

### Eğitim

Adam (öğrenme oranı 1×10⁻⁴, ağırlık azaltma 1×10⁻⁴), yığın boyutu 32, en fazla 20 epoch, doğrulama AUC'sine göre
erken durdurma (sabır 5), dropout 0,3. Doğrulama kümesi, eğitim seçiminin %10'udur (üretici × sınıf tabakalı). Her
yapılandırma 0, 1 ve 2 tohumlarıyla eğitilmiştir; toplam 21 eğitim yapılmıştır.

<p align="center"><img src="figures/fig_loss_curves.png" width="900" alt="Kayıp ve doğrulama AUC eğrileri"></p>

---

## Sonuçlar

Aşağıdaki değerler üç tohumun ortalaması ± standart sapmasıdır.

### Sınıflandırma başarısı

| Model | Eğitim | Kendi test ACC | Kendi test AUC | Hizalanmış test ACC | Hizalanmış test AUC |
|---|---|---|---|---|---|
| SpecGate | K1 | 0,9984 ± 0,0004 | 1,0000 ± 0,0000 | 0,7579 ± 0,0392 | 0,9603 ± 0,0131 |
| Uzamsal kol | K1 | 0,9974 ± 0,0011 | 0,9999 ± 0,0000 | 0,8105 ± 0,0544 | 0,9644 ± 0,0295 |
| SpecGate | K2 | – | – | 0,9929 ± 0,0022 | 0,9993 ± 0,0000 |
| Uzamsal kol | K2 | – | – | 0,9874 ± 0,0037 | 0,9993 ± 0,0000 |
| SpecGate | K3 | – | – | 0,9817 ± 0,0065 | 0,9978 ± 0,0007 |
| Uzamsal kol | K3 | – | – | 0,9826 ± 0,0032 | 0,9978 ± 0,0006 |
| Standart ResNet-18 | K3 | – | – | 0,9529 ± 0,0068 | 0,9919 ± 0,0009 |

### Spektral tepe bağımlılığı

| Model | Eğitim / test | ΔAUC_P | ΔAUC_C | D | D için %95 GA |
|---|---|---|---|---|---|
| SpecGate | K1 / ham | 0,0004 | 0,0006 | −0,0002 | [−0,0004, −0,0001] |
| SpecGate | K1 / hizalanmış | 0,0143 | 0,0606 | −0,0463 | [−0,0502, −0,0426] |
| Uzamsal kol | K1 / ham | 0,0004 | 0,0003 | 0,0001 | [−0,0001, 0,0002] |
| Uzamsal kol | K1 / hizalanmış | 0,0144 | 0,0419 | −0,0276 | [−0,0300, −0,0253] |
| SpecGate | K2 / hizalanmış | 0,0112 | 0,0162 | −0,0050 | [−0,0061, −0,0039] |
| Uzamsal kol | K2 / hizalanmış | 0,0162 | 0,0203 | −0,0041 | [−0,0050, −0,0032] |
| SpecGate | K3 / hizalanmış | 0,0047 | 0,0055 | −0,0007 | [−0,0010, −0,0005] |
| Uzamsal kol | K3 / hizalanmış | 0,0063 | 0,0078 | −0,0014 | [−0,0020, −0,0010] |
| Standart ResNet-18 | K3 / hizalanmış | 0,0057 | 0,0047 | 0,0010 | [0,0006, 0,0015] |

Değiştirilmiş giriş katmanlı modellerin hiçbirinde D anlamlı biçimde pozitif değildir. Bu modellerde hizalanmış testte D
her zaman negatiftir: kontrol frekanslarını silmek, JPEG tepelerini silmekten daha çok zarar verir. Yalnızca standart ResNet-18'de
küçük ama anlamlı bir pozitif D (0,0010) gözlenmiştir.

### Test edilen öngörüler

| Öngörü | Sonuç |
|---|---|
| Ham veride eğitilen modelin tepe bağımlılığı hizalanmış veride eğitilenden büyüktür | Desteklenmedi (fark negatif) |
| Tepe filtresi kontrol filtresinden daha fazla zarar verir (D > 0) | Değiştirilmiş girişli modellerde desteklenmedi |
| JPEG artırımı tepe bağımlılığını azaltır | Desteklenmedi (D zaten negatif; artırım iki filtreye hassasiyeti birlikte azaltır) |
| Frekans kolu tepe bağımlılığını artırır | Desteklenmedi (K3'te fark anlamlı ama çok küçük: +0,0007) |

### Hazır eğitilmiş dedektörle karşılaştırma

Wang ve ark. (CVPR 2020) tarafından ProGAN görüntüleriyle eğitilmiş ResNet-50 modelleri, yeniden eğitilmeden aynı protokolle
değerlendirilmiştir (`scripts/10_pretrained_baseline.py`; p: eğitimdeki bulanıklaştırma ve JPEG artırımı olasılığı).

| Model | Test | ACC | AUC | ΔAUC_P | ΔAUC_C | D | D için %95 GA |
|---|---|---|---|---|---|---|---|
| Wang ve ark., p = 0,5 | ham | 0,5376 | 0,5894 | 0,0417 | 0,0238 | 0,0179 | [0,0119, 0,0240] |
| Wang ve ark., p = 0,5 | hizalanmış | 0,5243 | 0,5636 | 0,0245 | 0,0096 | 0,0150 | [0,0093, 0,0208] |
| Wang ve ark., p = 0,1 | ham | 0,5739 | 0,6289 | 0,0392 | 0,0353 | 0,0039 | [−0,0017, 0,0090] |
| Wang ve ark., p = 0,1 | hizalanmış | 0,5147 | 0,5274 | −0,0028 | −0,0067 | 0,0039 | [−0,0019, 0,0087] |

Aynı modeller yazarların kendi protokolüyle, görüntüler kırpılmadan ve yeniden boyutlandırılmadan da test edilmiştir
(`scripts/11_pretrained_fullimage.py`; filtre uygulanmaz):

| Model | Test | ACC | AUC | AUC için %95 GA |
|---|---|---|---|---|
| Wang ve ark., p = 0,5 | ham | 0,5298 | 0,6950 | [0,6812, 0,7089] |
| Wang ve ark., p = 0,5 | hizalanmış | 0,5200 | 0,6680 | [0,6537, 0,6813] |
| Wang ve ark., p = 0,1 | ham | 0,5715 | 0,7178 | [0,7054, 0,7308] |
| Wang ve ark., p = 0,1 | hizalanmış | 0,5221 | 0,6291 | [0,6157, 0,6430] |

Yalnızca ProGAN ile eğitilen hazır modeller bu veri setinde başarısızdır: tam çözünürlükte AUC 0,09–0,11 artsa da
SpecGate'in (0,96–1,00) çok gerisinde kalır ve doğruluk şans düzeyindedir. p = 0,5 olan modelde D anlamlı biçimde
pozitiftir: SpecGate'in aksine bu model JPEG ızgarası frekanslarına, kontrol frekanslarından daha fazla dayanır.

### Model boyutu ve hız

Bir görüntünün (5 parça) sınıflandırılma süresi, Apple M2 üzerinde 20 ısınma çalıştırması hariç 200 çalıştırmanın ortalaması
(`scripts/09_speed.py`):

| Model | Parametre | GPU (MPS) | CPU |
|---|---|---|---|
| SpecGate | 11,76 M | 45,7 ± 2,3 ms | 271,7 ± 26,8 ms |
| Uzamsal kol | 11,30 M | 40,3 ± 3,4 ms | 251,0 ± 12,3 ms |
| Standart ResNet-18 | 11,31 M | 5,2 ± 0,4 ms | 27,3 ± 5,1 ms |

Değiştirilmiş giriş katmanı ağı 128×128 çözünürlükte çalıştırdığı için çıkarım standart ResNet-18'e göre yaklaşık 8 kat yavaştır.
Frekans kolu süreyi yaklaşık %8–13 artırır.

### Üreticiler, spektrumlar ve kapı ağırlıkları

<p align="center"><img src="figures/fig5_mean_spectra.png" width="900" alt="Üreticilerin ortalama spektrum farkları"></p>

Ham veride eğitilen modellerin hizalanmış testteki en büyük başarı kaybı BigGAN'dadır (AUC 0,924). BigGAN'ın spektrum
farkında, GAN büyütme katmanlarına özgü düzenli aralıklı tepeler belirgindir. Ham ve hizalanmış koşullardaki fark
desenleri birbirine çok benzer. Yani üreticileri gerçek görüntülerden ayıran frekans farkları, JPEG hizalamasından
sonra da büyük ölçüde korunur.

<p align="center"><img src="figures/fig6_gates.png" width="480" alt="Kapı ağırlıkları"></p>

SpecGate kararlarında büyük ölçüde uzamsal kola dayanır. Frekans kolunun ortalama ağırlığı K1'de 0,066, K2'de 0,089,
K3'te 0,131'dir. K3'te frekans koluna üretilmiş görüntülerde gerçek görüntülerdekinden daha fazla ağırlık verilir
(0,180'e karşı 0,082).

### Hata analizi ve Grad-CAM

* Ham veride eğitilen modellerin hatalarının %98'inden fazlası, üretilmiş görüntülerin gerçek sanılmasıdır. En çok
  hata Midjourney, en az hata GLIDE görüntülerindedir.
* Hizalanmış veride eğitilen modellerin az sayıdaki hatası çoğunlukla gerçek görüntülerdedir. Bu hatalar görüntü
  boyutuyla açıklanamaz: yanlış sınıflandırılan gerçek görüntülerin kısa kenar medyanı 375–386 piksel, doğru
  sınıflandırılanlarınki 375 pikseldir.
* Standart ResNet-18, JPEG artırımıyla eğitilen değiştirilmiş girişli modellerden yaklaşık 2,6–2,7 kat fazla hata yapar.

<p align="center"><img src="figures/fig7_gradcam.png" width="520" alt="Grad-CAM haritaları"></p>

Grad-CAM haritaları, modellerin nesnenin tamamı yerine kenar ve doku içeren küçük yerel bölgelere odaklandığını
göstermektedir. Her model için en emin olunan yanlış tahminler `figures/fig_errors_<model>.png` dosyalarındadır.

---

## Eğitilmiş modeli kullanma

### Kurulum

```bash
git clone https://github.com/icimidemirag/specgate-ai-image-detection.git
cd specgate-ai-image-detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Deneylerde kullanılan sürümlerin birebir aynısını kurmak için `requirements.txt` yerine `requirements-lock.txt`
kullanılabilir.

### Ağırlıklar

[Releases](../../releases) sayfasından `specgate_weights_v1.zip` dosyasını (yaklaşık 900 MB; 21 modelin tamamı) indirip
depo klasöründe açın:

```bash
unzip specgate_weights_v1.zip
```

Dosyalar `runs/<model_adı>/best.pt` yoluna yerleşir. Model adları `<mimari>_<giriş>_<koşul>_s<tohum>` biçimindedir,
ör. `dual_mod_K3_s0`.

### Sınıflandırma

```bash
python scripts/06_predict.py --run runs/dual_mod_K3_s0 foto1.jpg foto2.png
```

Çıktı biçimi (değerler örnektir):

```
foto1.jpg: p(üretilmiş) = 0.982 -> ÜRETİLMİŞ (yapay zekâ)  | frekans kolu ağırlığı a_f = 0.17
foto2.png: p(üretilmiş) = 0.004 -> GERÇEK  | frekans kolu ağırlığı a_f = 0.06
```

* p ≥ 0,5 ise görüntü "üretilmiş" olarak sınıflandırılır.
* `--filter peak` veya `--filter control` ile tepe ya da kontrol filtresi uygulanmış görüntü sınıflandırılabilir.
* CPU, CUDA ve Apple MPS üzerinde çalışır. İnternet bağlantısı gerekmez.
* **Önerilen model: `dual_mod_K3_s0`.** JPEG artırımıyla eğitildiği için farklı sıkıştırma kalitelerine en dayanıklı
  modeldir. K1 modelleri dosya formatına dayandığından genel kullanım için önerilmez.

---

## Deneyleri yeniden üretme

### 1. Veri hazırlığı

Tiny-GenImage'ı [Kaggle'dan](https://www.kaggle.com/datasets/yangsangtai/tiny-genimage) indirip bir klasöre açın. Veri seti lisansı gereği bu depoda
paylaşılmamaktadır.

```bash
python scripts/01_prepare_data.py --root ~/Downloads/tiny-genimage --workers 8
```

Betik görüntüleri tarar, JPEG kalitelerini kestirir, kısa kenarı 128 pikselden küçük görüntüleri ve eğitim ile test
arasındaki kopyaları çıkarır, K1/K2 seçimini ve doğrulama ayrımını yapar ve üretilmiş görüntüleri QF 96 ile sıkıştırır.
Çıktılar `data/` altına yazılır.

Makaledeki deneylerde kullanılan görüntülerin listesi `splits/selection.csv` dosyasındadır. Dosyada her görüntünün
veri seti köküne göre göreli yolu (`rel`), üreticisi, sınıfı (0 gerçek, 1 üretilmiş) ve kümesi (`train`, `val`,
`test`) yer alır. K1, K2 ve K3 bu aynı görüntüleri kullanır. Seçim sabit tohumla yapılsa da dosya tarama sırası
işletim sistemine göre değişebildiğinden, betik başka bir bilgisayarda farklı görüntüler seçebilir; aynı görüntülerle
çalışmak için hazırlanan `data/manifest_*.csv` dosyaları bu listeyle karşılaştırılabilir.

### 2. Eğitim, değerlendirme, tablolar ve şekiller

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
./run_all.sh
```

`run_all.sh` 21 eğitimi, değerlendirmeyi, sonuçların toplanmasını, şekilleri ve hata analizini sırayla çalıştırır.
Yarıda kalırsa yeniden çalıştırılabilir: bitmiş eğitimler atlanır, yarım kalan eğitim `last.pt`'den devam eder.

Tek bir model için:

```bash
python scripts/02_train.py --arch dual --stem modified --cond K3 --seed 0
python scripts/03_evaluate.py --run runs/dual_mod_K3_s0
```

Eğitim gerektirmeyen klasik karşılaştırma yöntemi (spektral tepe enerjisi oranı) ayrıca çalıştırılır:

```bash
python scripts/07_classical_baseline.py
```

Hazır eğitilmiş bir dedektörle (Wang ve ark., CVPR 2020) aynı protokolde karşılaştırma için ağırlıkları indirme
komutları `scripts/10_pretrained_baseline.py` dosyasının başındadır:

```bash
python scripts/10_pretrained_baseline.py --weights weights/blur_jpg_prob0.5.pth weights/blur_jpg_prob0.1.pth
```

Aynı modeller, yazarların değerlendirme kodundaki gibi görüntüler kırpılmadan ve yeniden boyutlandırılmadan da
test edilebilir:

```bash
python scripts/11_pretrained_fullimage.py --weights weights/blur_jpg_prob0.5.pth weights/blur_jpg_prob0.1.pth
```

Çıkarım süresi ölçümü (model ağırlığı gerektirmez):

```bash
python scripts/09_speed.py                # GPU (CUDA / MPS)
python scripts/09_speed.py --device cpu
```

Ek kontroller (yeniden eğitim gerektirmez):

```bash
python scripts/12_grid_alignment.py    # test parçalarının JPEG ızgarasına hizasının etkisi
python scripts/13_jpeg_subsampling.py  # hizalanmış verideki JPEG renk alt örneklemesi dağılımı
```

Tüm sonuç tabloları `results/tables.md` dosyasında toplanır.

### Depo yapısı

```
src/
  config.py                 hiperparametreler ve klasör yolları
  datasets.py               kırpma, çevirme, JPEG artırımı, 5 parçalı test
  engine.py                 eğitim döngüsü, tahmin, ACC/AUC
  jpeg_utils.py             JPEG kalite kestirimi, bellek içi JPEG sıkıştırma
  models.py                 uzamsal kol, frekans kolu, kapılı birleştirme
  spectral.py               log-genlik spektrumu, tepe ve kontrol maskeleri, çentik filtresi
  utils.py                  yardımcı işlevler
scripts/
  00_model_summary.py       parametre sayıları ve kütüphane sürümleri
  01_prepare_data.py        veri hazırlığı ve hizalama
  02_train.py               tek bir modelin eğitimi
  03_evaluate.py            filtresiz / tepe / kontrol filtreli test, ΔAUC_P, ΔAUC_C, D
  04_aggregate.py           tablolar, bootstrap güven aralıkları, öngörü testleri
  05_figures.py             şekiller
  06_predict.py             eğitilmiş modelle görüntü sınıflandırma
  07_classical_baseline.py  klasik karşılaştırma yöntemi
  08_error_analysis.py      hata analizi
  09_speed.py               çıkarım süresi ölçümü
  10_pretrained_baseline.py hazır eğitilmiş dedektörle (Wang ve ark., ResNet-50) karşılaştırma
  11_pretrained_fullimage.py hazır dedektörün tam çözünürlüklü görüntülerle (kendi protokolüyle) testi
  12_grid_alignment.py      test parçalarının JPEG ızgarasına hizasının etkisi
  13_jpeg_subsampling.py    hizalanmış verideki JPEG renk alt örneklemesi dağılımı
splits/selection.csv        deneylerde kullanılan görüntülerin listesi
requirements-lock.txt       deneylerde kullanılan kütüphane sürümleri
run_all.sh                  tüm deneyler
results/                    sonuç tabloları
figures/                    şekiller
runs/<model>/               eğitim geçmişi, süre bilgisi ve test metrikleri (ağırlıklar Releases'te)
```

### Ortam

Deneyler Apple M2 (16 GB) üzerinde PyTorch MPS arka ucuyla yapılmıştır: Python 3.15.2, PyTorch 2.15.0,
torchvision 0.29.2, Pillow 13.0.0, NumPy 2.5.5, scikit-learn 1.10.0. Bir epoch değiştirilmiş girişli modellerde
yaklaşık 11–12 dakika, standart ResNet-18'de ise tohuma göre ortalama 1,2–2,2 dakika sürmüştür. 21 eğitimin toplam süresi yaklaşık
59,7 saattir. CUDA GPU varsa otomatik seçilir. Veri ve çıktı klasörleri `AIGEN_DATA`, `AIGEN_RUNS`, `AIGEN_RESULTS`
ve `AIGEN_FIGURES` ortam değişkenleriyle değiştirilebilir.

---

## Sınırlamalar

* Modeller yalnızca Tiny-GenImage'daki yedi üreticiyle eğitilmiş ve test edilmiştir. Eğitimde görülmeyen üreticilere
  genelleme incelenmemiştir.
* Kısa kenarı 128 pikselden küçük görüntüler işlenemez. Parçalar görüntünün yalnızca bir bölümünü kapsar.
* Tepe filtresi yalnızca 8 ve 16 piksel periyotlu izleri hedefler. Kontrol maskesi tepe maskesiyle yalnızca ortalama
  log-genlik bakımından eşleştirilmiştir. Bu nedenle negatif D değerlerinin nedeni kesin olarak belirlenmemiştir.
* Hazır dedektör olarak yalnızca ProGAN ile eğitilmiş Wang ve ark. modelleri denenmiştir. Maskeler 128×128 için
  tanımlı olduğundan bu modellerin tepe bağımlılığı yalnızca eğitildikleri boyuttan küçük parçalarla ölçülmüştür.
* Üretilmiş görüntülerin kenar uzunlukları 8'in katı olduğundan test parçalarının tamamı 8×8'lik JPEG ızgarasıyla
  hizalıdır; boyutları değişken olan gerçek görüntülerde bu her zaman böyle değildir. `scripts/12_grid_alignment.py`
  ile yapılan testte iki sınıfın parçaları birlikte hizalı ya da birlikte 4 piksel kaydırılmış olarak test edildiğinde
  SpecGate'in AUC değeri değişmemiştir (K2'de 0,9993'e karşı 0,9994, K3'te 0,9978'e karşı 0,9979;
  `results/grid_alignment.md`). Modeller bu hiza farkından yararlanmamaktadır.
* Hizalanmış veride gerçek görüntüler büyük ölçüde 4:4:4, üretilmiş görüntüler 4:2:0 ile sıkıştırılmıştır. Modeller bu
  renk çözünürlüğü farkından yararlanmış olabileceğinden K2 ve K3'teki başarı bir miktar yüksek ölçülmüş olabilir.
* Bootstrap güven aralıkları eğitimdeki rastgeleliği kapsamaz; yalnızca üç tohum kullanılmıştır.
* Model çıktısı bir olasılıktır. Adli veya hukuki kararlarda tek başına kullanılmamalıdır.

## Lisans

* **Kod:** [MIT Lisansı](LICENSE).
* **Model ağırlıkları** (Releases'teki `specgate_weights_v1.zip`): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
  Ağırlıklar, ticari olmayan kullanım lisanslı Tiny-GenImage ile eğitildiği için ticari amaçla kullanılamaz.
* **Veri seti:** Tiny-GenImage bu depoda yer almaz; kendi lisansına (CC BY-NC-SA 4.0) tabidir.

## Atıf

Bu çalışmayı kullanırsanız lütfen şu şekilde atıf yapın:

```bibtex
@misc{demiraggencer2026specgate,
  author = {Demira{\u{g}} Gencer, {\.I}{\c{c}}imi},
  title  = {SpecGate: Yapay Zekâ ile Üretilmiş Görüntülerin Tespiti için Kapılı Uzamsal-Frekans Ağı},
  year   = {2026},
  url    = {https://github.com/icimidemirag/specgate-ai-image-detection}
}
```
