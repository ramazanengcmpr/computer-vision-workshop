# Computer Vision Workshop

**Roketsan AI Workshop** kapsamında geliştirdiğim görüntü işleme ve bilgisayarlı görü çalışmaları.

Eğitim boyunca işlenen üç ana konuyu uçtan uca uyguladım: klasik görüntü işleme, transfer learning ile
sınıflandırma ve drone görüntülerinde nesne tespiti + çoklu nesne takibi.

---

## İçerik

### 1. Görüntü İşleme Temelleri — `preprocessing.py`
OpenCV ile temel görüntü operasyonları:
- Görüntü okuma ve gösterme, boyut/kanal/veri tipi incelemesi
- Yeniden boyutlandırma (resize) ve kırpma (crop)
- Renk uzayı dönüşümleri: BGR → RGB, BGR → Grayscale
- Normalizasyon (0-255 → 0-1)
- Gaussian blur ile filtreleme
- İşlenmiş görüntülerin diske kaydedilmesi

```bash
python preprocessing.py
```

### 2. Transfer Learning ile Görüntü Sınıflandırma — `classification.py`
ImageNet üzerinde önceden eğitilmiş **MobileNetV2** kullanılarak 4 sınıflı araç sınıflandırma:
`bus`, `car`, `truck`, `motorcycle`

- `image_dataset_from_directory` ile %80 / %20 train-validation ayrımı
- Veri artırma: `RandomFlip`, `RandomRotation`, `RandomZoom`
- Base model dondurulup üzerine `GlobalAveragePooling2D` + `Dropout` + `Dense(softmax)` head eklenmesi
- Eğitim sonrası model `classifier.keras` olarak kaydedilir

```bash
python classification.py
```

### 3. Nesne Tespiti ve Takibi — `detection_tracking.py`
Drone (VisDrone) görüntü sekansları üzerinde **YOLO11 + ByteTrack** ile araç tespiti ve kalıcı ID'li takip:

- YOLO11n ile tespit, COCO araç sınıflarıyla filtreleme (`car`, `motorcycle`, `bus`, `truck`)
- ByteTrack ile kareler arası eşleştirme, her araca kalıcı takip ID'si
- Her nesne için bounding box + `sınıf | ID | güven skoru` etiketi
- Frame sayacı ile birlikte sonucun `vehicle_tracking.mp4` olarak videoya yazılması

```bash
python detection_tracking.py
```

---

## Kurulum

```bash
python -m venv venv
.\venv\Scripts\activate     # Windows
# source venv/bin/activate  # Linux / macOS

pip install -r requirements.txt
```

## Veri Setleri

Veri setleri boyutları nedeniyle repoya dahil edilmemiştir.

| Bölüm | Veri seti | Beklenen konum |
|---|---|---|
| Sınıflandırma | [Vehicle Type Recognition (Kaggle)](https://www.kaggle.com/datasets/kaggleashwin/vehicle-type-recognition) | `Dataset/` (`Bus/`, `Car/`, `Truck/`, `motorcycle/`) |
| Tespit & Takip | [VisDrone](http://aiskyeye.com/) görüntü sekansı | `video_sequence/` (sıralı `.jpg` kareler) |
| Ön işleme | Herhangi bir örnek görüntü | `images/sample.jpg` |

`detection_tracking.py` içindeki `IMAGE_DIR` değişkenini kendi sekans klasörüne göre güncelleyin.

## Kullanılan Teknolojiler

`Python` · `OpenCV` · `TensorFlow / Keras` · `MobileNetV2` · `Ultralytics YOLO11` · `ByteTrack` · `NumPy` · `Matplotlib`

---

Eğitim materyali: [Türkiye Yapay Zeka Akademisi — computer-vision-workshop](https://github.com/turkiyeyapayzekaakademisi/computer-vision-workshop)
