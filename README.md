# Klasifikasi 4 Penyakit Mata dengan CNN

Proyek ini melatih model CNN untuk empat kelas citra fundus:

- `cataract`
- `diabetic_retinopathy`
- `glaucoma`
- `normal`

Dataset asli tidak dipindahkan atau diubah. Pipeline membuat manifest CSV dan
menggunakan **grouped split** agar mata kiri/kanan dari pasien yang sama serta
varian augmentasi dari citra sumber yang sama tidak tersebar ke train,
validation, dan test.

## Struktur

```text
Dataset/
├── cataract/
├── diabetic_retinopathy/
├── glaucoma/
├── normal/
├── eye_cnn/
│   ├── data.py
│   ├── metrics.py
│   └── models.py
├── prepare_data.py
├── train.py
├── evaluate.py
├── predict.py
└── requirements.txt
```

## 1. Instalasi

Disarankan memakai Python 3.10–3.12 dan virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Untuk komputer dengan GPU NVIDIA, instal PyTorch sesuai versi CUDA komputer
dari situs resmi PyTorch sebelum memasang paket lain.

## 2. Membuat manifest dan split

```powershell
python prepare_data.py
```

Hasilnya tersimpan di `artifacts/manifest.csv` dan
`artifacts/dataset_summary.json`. Secara default, file identik yang memiliki
label berbeda akan dikeluarkan (`excluded`) karena labelnya ambigu.

Proporsi default:

- train: 70%
- validation: 15%
- test: 15%

Split dilakukan pada tingkat grup, sehingga jumlah akhir dapat sedikit berbeda
dari persentase target.

## 3. Melatih CNN

Uji cepat untuk memastikan pipeline berjalan:

```powershell
python train.py --epochs 1 --batch-size 8 --num-workers 0
```

Pelatihan utama:

```powershell
python train.py --epochs 50 --batch-size 32 --image-size 224
```

Model default adalah `eyecnn`, CNN residual ringan yang dilatih dari nol.
Model pembanding:

```powershell
python train.py --model resnet18 --pretrained --epochs 30
python train.py --model efficientnet_b0 --pretrained --epochs 30
```

Penggunaan `--pretrained` dapat memerlukan internet saat pertama kali bobot
diunduh.

Hasil setiap eksperimen tersimpan di `runs/<nama-run>/`:

- `best_model.pt`
- `history.csv`
- `test_metrics.json`
- `test_predictions.csv`
- `confusion_matrix.csv`

### Arsitektur EyeCNN

Model default menerima citra RGB dan memakai:

1. convolution stem 5×5;
2. tujuh residual block dengan Batch Normalization dan aktivasi SiLU;
3. downsampling bertahap dari 32 hingga 256 feature maps;
4. global average pooling;
5. dropout dan fully connected layer empat kelas.

Pada konfigurasi default, model memiliki sekitar **2,81 juta parameter
trainable**. Ukurannya cukup ringan untuk eksperimen awal, tetapi tetap mampu
menangkap pola lokal seperti perubahan warna lensa, lesi retina, pembuluh
darah, dan karakteristik optic disc.

### Smoke test yang telah dijalankan

Pipeline telah diverifikasi menggunakan seluruh split dengan satu epoch,
resolusi 64×64, batch size 64, dan CPU. Hasil teknis awal:

- validation macro F1: 0,528;
- test accuracy: 0,567;
- test macro F1: 0,538.

Angka tersebut **bukan hasil penelitian final**. Smoke test hanya membuktikan
bahwa pemuatan data, forward/backward pass, checkpoint, evaluasi, confusion
matrix, dan inferensi bekerja dari awal hingga akhir.

## 4. Evaluasi checkpoint

```powershell
python evaluate.py --checkpoint runs/eyecnn/best_model.pt
```

## 5. Prediksi satu gambar

```powershell
python predict.py `
  --checkpoint runs/eyecnn/best_model.pt `
  --image normal/1034_left.jpg
```

## Catatan metodologis

1. Jangan memakai random split berbasis file. Dataset memiliki pasangan mata
   pasien dan kelompok citra augmentasi yang dapat menyebabkan data leakage.
2. Dua file identik ditemukan pada kelas `cataract` dan `glaucoma`; pipeline
   mengecualikannya secara otomatis.
3. Akurasi saja tidak cukup. Gunakan macro F1, recall per kelas, dan confusion
   matrix karena konsekuensi salah diagnosis berbeda untuk setiap kelas.
4. Untuk hasil disertasi, jalankan beberapa seed dan laporkan rata-rata serta
   simpangan baku, bukan hanya satu eksperimen.
5. Checkpoint di `runs/smoke/` dilatih hanya satu epoch pada citra 64×64 dan
   tidak boleh dipakai sebagai model diagnostik.
