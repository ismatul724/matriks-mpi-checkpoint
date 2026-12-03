# Implementasi Komputasi Paralel Berbasis Python MPI (mpi4py) dengan Mekanisme Checkpoint Recovery untuk Menghitung Perkalian Matriks 4096×4096

Proyek UAS Komputasi Paralel dan Terdistribusi — Tema 3: High-Performance Computing untuk Komputasi Matriks.

Pemulihan dalam proyek ini adalah checkpoint–restart manual, bukan pemulihan otomatis ketika sebuah rank berhenti.

---

## Daftar Isi

1. [Cara Run](#1-cara-run)
2. [Dependensi](#2-dependensi)
3. [Topologi](#3-topologi)
4. [Fungsi Utama](#4-fungsi-utama)
5. [Lingkungan Pengujian](#5-lingkungan-pengujian)
6. [Struktur Berkas](#6-struktur-berkas)
7. [Input dan Referensi](#7-input-dan-referensi)
8. [Dashboard Web](#8-dashboard-web)
9. [Lokasi Hasil](#9-lokasi-hasil)
10. [Restart Manual](#10-restart-manual)
11. [Pengamanan Checkpoint](#11-pengamanan-checkpoint)
12. [Validasi Hasil](#12-validasi-hasil)
13. [Monitoring](#13-monitoring)
14. [Hasil Benchmark](#14-hasil-benchmark)
15. [Weak Scaling](#15-weak-scaling)
16. [Pengujian yang Telah Dilakukan](#16-pengujian-yang-telah-dilakukan)
17. [Keterbatasan](#17-keterbatasan)

---

## 1. Cara Run

### Langkah 1 — Siapkan Data (sekali saja)

```bash
# Generate matriks random 4096×4096
python3 preprocess_4096.py

# Hitung referensi sekuensial (~90 detik)
python3 sequential_4096.py
```

### Langkah 2 — Jalankan Program Paralel

```bash
# 1 proses (sekuensial, baseline)
mpirun -n 1 python3 parallel_checkpoint_4096_final.py

# 2 proses
mpirun -n 2 python3 parallel_checkpoint_4096_final.py

# 4 proses (optimal untuk 4 core)
mpirun -n 4 python3 parallel_checkpoint_4096_final.py

# 8 proses
mpirun -n 8 python3 parallel_checkpoint_4096_final.py
```

### Langkah 3 — Jalankan Dashboard Web

```bash
python3 dashboard.py
# Buka browser → http://localhost:5001
```

### Langkah 4 — Jalankan Benchmark (opsional)

```bash
mpirun -n 1 python3 benchmark_mpi_4096.py
mpirun -n 2 python3 benchmark_mpi_4096.py
mpirun -n 4 python3 benchmark_mpi_4096.py
mpirun -n 8 python3 benchmark_mpi_4096.py

python3 analisis_benchmark.py
python3 analisis_throughput.py
python3 analisis_tahapan.py
python3 analisis_weak_scaling.py
```

---

## 2. Dependensi

### Software Sistem

```bash
sudo apt install python3 python3-pip openmpi-bin libopenmpi-dev
```

### Package Python

```
matplotlib>=3.7     ← buat grafik benchmark
mpi4py>=3.1         ← binding Python untuk MPI
numpy>=1.24         ← operasi matriks
pandas>=2.0         ← analisis data CSV
psutil>=5.9         ← monitoring CPU/RAM
threadpoolctl>=3.1  ← batasi BLAS 1 thread per proses
flask>=3.0          ← dashboard web
```

Install semua sekaligus:

```bash
# Buat virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install
pip install -r requirements.txt
```

---

## 3. Topologi

### Arsitektur Master-Worker

```
┌─────────────────────────────────────────────────────┐
│                    COMM_WORLD                       │
│                                                     │
│  ┌──────────────┐  MPI   ┌──────────────┐           │
│  │   RANK 0     │◄──────►│   RANK 1     │           │
│  │  (MASTER)    │        │  (WORKER)    │           │
│  │              │        │              │           │
│  │ • Load A, B  │        │ • Hitung     │           │
│  │ • Hash ID    │        │   baris      │           │
│  │ • Bcast ID   │        │   1024–2047  │           │
│  │ • Gather C   │        │ • Simpan     │           │
│  │ • Validasi   │        │   checkpoint │           │
│  └──────────────┘        └──────────────┘           │
│         ▲                       ▲                   │
│         │         MPI           │                   │
│  ┌──────┴───────┐        ┌──────┴───────┐           │
│  │   RANK 2     │◄──────►│   RANK 3     │           │
│  │  (WORKER)    │        │  (WORKER)    │           │
│  │              │        │              │           │
│  │ • Hitung     │        │ • Hitung     │           │
│  │   baris      │        │   baris      │           │
│  │   2048–3071  │        │   3072–4095  │           │
│  │ • Simpan     │        │ • Simpan     │           │
│  │   checkpoint │        │   checkpoint │           │
│  └──────────────┘        └──────────────┘           │
└─────────────────────────────────────────────────────┘
```

### Pembagian Baris Matriks (4 proses)

```
Matriks A (4096×4096)
┌────────────────────┐
│ baris    0 – 1023  │ → Rank 0 (Master)
├────────────────────┤
│ baris 1024 – 2047  │ → Rank 1 (Worker)
├────────────────────┤
│ baris 2048 – 3071  │ → Rank 2 (Worker)
├────────────────────┤
│ baris 3072 – 4095  │ → Rank 3 (Worker)
└────────────────────┘
         ×
Matriks B (4096×4096) ← di-broadcast ke semua rank
         =
Matriks C (4096×4096) ← dikumpulkan di Rank 0
```

### Alur Komunikasi MPI

```
Rank 0                         Rank 1, 2, 3
  │                                │
  │── comm.bcast(identity) ───────►│  broadcast identity hash
  │                                │
  │   [cek checkpoint lokal]       │  [cek checkpoint lokal]
  │   [hitung blok sendiri]        │  [hitung blok sendiri]
  │   [simpan checkpoint]          │  [simpan checkpoint]
  │                                │
  │◄────── comm.Gather(blok) ──────│  kumpulkan hasil
  │                                │
  │   [validasi vs referensi]      │
  │                                │
  │── comm.bcast(valid) ──────────►│  broadcast hasil validasi
```

### Alur Checkpoint Recovery

```
Program dijalankan ulang
         │
         ▼
Rank 0 hitung identity hash
(SHA-256 dari isi A + B + config)
         │
         ▼
Broadcast identity ke semua rank
         │
    ┌────┴────┐
    ▼         ▼
 .npz ada?  .npz ada?
    │           │
  YA ✅      TIDAK ❌
    │           │
 Load dari   Hitung
 disk        ulang
    │           │
    └─────┬─────┘
          ▼
     Gather hasil
          ▼
       Validasi
```

### Topologi Hardware

```
┌─────────────────────────────┐
│      1 Komputer Fisik       │
│                             │
│  CPU: Intel Pentium N3540   │
│  Core: 4 fisik              │
│                             │
│  ┌────┐ ┌────┐ ┌────┐ ┌────┐│
│  │ C0 │ │ C1 │ │ C2 │ │ C3 ││  ← 4 core CPU
│  └────┘ └────┘ └────┘ └────┘│
│    R0     R1     R2     R3  │  ← 4 MPI rank
│                             │
│  Komunikasi: shared memory  │  ← bukan TCP/IP
│  Storage: folder lokal      │  ← bukan NFS/HDFS
└─────────────────────────────┘
```

> Karena semua rank berjalan di 1 komputer, MPI otomatis pakai **shared memory** — tidak butuh konfigurasi network apapun.

---

## 4. Fungsi Utama

- Menghitung perkalian matriks A × B berukuran 4096×4096 secara paralel.
- Membagi baris matriks A secara merata ke setiap proses MPI.
- Menyimpan hasil blok setiap proses sebagai checkpoint (file `.npz`) setelah selesai dihitung.
- Memuat checkpoint yang sesuai saat eksekusi diulang tanpa menghitung ulang.
- Menghitung ulang blok jika checkpoint tidak ada atau rusak (checksum tidak cocok).
- Mengumpulkan semua blok hasil di Rank 0 (Master) via `comm.Gather()`.
- Memvalidasi hasil gabungan terhadap referensi sekuensial dengan toleransi 1e-6.

> Checkpoint disimpan setelah seluruh blok satu rank selesai. Kemajuan di tengah perkalian satu blok tidak disimpan.

---

## 5. Lingkungan Pengujian

| Komponen | Spesifikasi |
|---|---|
| Sistem operasi | Linux (Ubuntu) |
| Prosesor | Intel Pentium N3540 |
| Core fisik | 4 |
| Python | 3.x |
| NumPy | 1.24+ |
| mpi4py | 3.1+ |
| OpenMPI | 4.1.6 |
| Flask | 3.1.3 |

Program membatasi penggunaan BLAS menjadi 1 thread per proses MPI via `threadpoolctl`.

---

## 6. Struktur Berkas

```
matriks-mpi-checkpoint/
│
├── data/                              ← Input matriks (.npy)
│   ├── matriks_A_4096.npy             ← Matriks A 4096×4096 float64 (seed=42)
│   ├── matriks_B_4096.npy             ← Matriks B 4096×4096 float64 (seed=7)
│   ├── matriks_A_512.npy              ← Matriks A 512×512 float64
│   └── matriks_B_512.npy              ← Matriks B 512×512 float64
│
├── results/                           ← Output benchmark, grafik, hasil
│   ├── C_sequential_4096.npy
│   ├── C_parallel_checkpoint_4096_final.npy
│   ├── ringkasan_*.csv
│   └── grafik_*.png
│
├── shared_storage/                    ← Checkpoint & hasil paralel
│   ├── checkpoints_4096_final/<id>/
│   │   └── blok_*.npz
│   └── results/
│
├── templates/index.html               ← Dashboard web UI
├── parallel_checkpoint_4096_final.py  ← Program paralel MPI (UTAMA)
├── sequential_4096.py                 ← Referensi sekuensial
├── preprocess_4096.py                 ← Generate matriks input
├── dashboard.py                       ← Dashboard web Flask
├── benchmark_mpi_4096.py              ← Strong scaling benchmark
├── benchmark_tahapan.py               ← Benchmark tahapan MPI
├── weak_scaling.py                    ← Weak scaling + monitoring
├── analisis_*.py                      ← Analisis → CSV + grafik
├── checkpoint.py                      ← Modul checkpoint
├── shared_storage.py                  ← Modul shared storage
├── monitoring.py                      ← Modul monitoring
├── Dockerfile                         ← Docker image
├── docker-compose.yml                 ← Docker Compose
└── requirements.txt                   ← Dependensi Python
```

---

## 7. Input dan Referensi

```
data/matriks_A_4096.npy        ← Matriks A (random float64, seed=42)
data/matriks_B_4096.npy        ← Matriks B (random float64, seed=7)
results/C_sequential_4096.npy  ← Referensi hasil sekuensial
```

Generate input (jika belum ada):

```bash
python3 preprocess_4096.py
python3 sequential_4096.py
```

---

## 8. Dashboard Web

```bash
python3 dashboard.py
# Buka browser → http://localhost:5001
```

| Menu | Fungsi |
|---|---|
| ▶ Jalankan Job | Mulai atau lanjutkan komputasi, progress bar + log real-time |
| 🖥️ Rank Monitor | Visualisasi Master-Worker per konfigurasi proses |
| 💾 Checkpoint | Status checkpoint disk + localStorage browser |
| 📊 Benchmark | Tabel speedup, efisiensi, throughput, latency |
| 📈 Grafik | Semua grafik hasil benchmark |

**localStorage recovery** — saat laptop mati dan dibuka lagi, dashboard otomatis deteksi sesi belum selesai dan tampilkan banner "Lanjutkan Sekarang".

---

## 9. Lokasi Hasil

| Lokasi | Isi |
|---|---|
| `shared_storage/checkpoints_4096_final/<id>/blok_*.npz` | Checkpoint per rank |
| `shared_storage/results/C_parallel_checkpoint_4096_final.npy` | Hasil matriks C |
| `results/ringkasan_*.csv` | Data benchmark |
| `results/grafik_*.png` | Grafik performa |

---

## 10. Restart Manual

1. Pastikan job MPI sebelumnya sudah berhenti.
2. Jangan ubah input atau hapus checkpoint.
3. Jalankan ulang perintah yang sama dengan jumlah proses yang sama.
4. Rank yang checkpointnya valid langsung load dari disk — tidak hitung ulang.

---

## 11. Pengamanan Checkpoint

| Pemeriksaan | Detail |
|---|---|
| Versi skema | Harus cocok `SCHEMA = 1` |
| Identity hash | SHA-256 dari isi A, B, konfigurasi |
| Rentang baris | `row_start` dan `row_end` sesuai rank |
| Shape & dtype | (rows, 4096), float64 |
| Nilai finite | Tidak ada NaN atau infinity |
| Checksum blok | SHA-256 dari isi blok C |

Ditulis secara atomic (temp file → rename) untuk mencegah korupsi.

---

## 12. Validasi Hasil

**Kriteria lulus:** `selisih absolut maksimum < 1e-6`

Hasil pengujian versi final (4 proses):
```
Selisih absolut maksimum: 0.000000000000000e+00
Sesuai referensi: True
```

---

## 13. Monitoring

```
[MONITORING] rank=0 proses=4
[MONITORING] status_checkpoint=CHECKPOINT_VALID
[MONITORING] cpu=85.00%
[MONITORING] ram=2.45 GB / 4.00 GB (61.25%)
[MONITORING] waktu_berjalan=12.345 detik
```

Data tersimpan di `results/ringkasan_monitoring_sistem.csv`.

---

## 14. Hasil Benchmark

### Strong Scaling (4096×4096, 3 ulangan)

| Proses | Waktu Median (s) | Speedup | Efisiensi |
|---|---|---|---|
| 1 | 5.468 | 1.00× | 100.0% |
| 2 | 3.208 | 1.70× | 85.2% |
| 4 | **2.194** | **2.49×** | **62.3%** |
| 8 | 2.487 | 2.20× | 27.5% |

### Throughput

| Proses | Throughput (task/s) | Waktu Pipeline (s) |
|---|---|---|
| 1 | 0.1829 | 5.468 |
| 2 | 0.3117 | 3.208 |
| 4 | **0.4557** | **2.194** |
| 8 | 0.4020 | 2.487 |

### Latency Komunikasi MPI

| Proses | Scatter (s) | Bcast (s) | Compute (s) | Gather (s) | Pipeline (s) |
|---|---|---|---|---|---|
| 1 | 0.017 | 0.000 | 5.401 | 0.013 | 5.431 |
| 2 | 0.036 | 0.053 | 4.130 | 0.087 | 4.242 |
| 4 | 0.044 | 0.082 | 2.195 | 0.120 | 2.334 |
| 8 | 0.071 | **0.302** | 2.162 | 0.222 | 2.512 |

> Bcast B pada 8 proses mencapai **0.302 s** — bottleneck yang menyebabkan pipeline 8 proses lebih lambat dari 4 proses.

### Monitoring Sistem

| Proses | RAM Rata-rata | RAM Maks | CPU Rata-rata | CPU Maks |
|---|---|---|---|---|
| 1 | 79.2% | 85.2% | 31.6% | 63.0% |
| 2 | 86.3% | 89.6% | 26.4% | 41.8% |
| 4 | 89.2% | 92.6% | 72.5% | 100.0% |
| 8 | 89.6% | 92.2% | 82.7% | 100.0% |

---

## 15. Weak Scaling

| Proses | Ukuran A | Waktu Pipeline (s) | Efisiensi |
|---|---|---|---|
| 1 | 512×2048 | 0.154 | 100.0% |
| 2 | 1024×2048 | 0.204 | 75.6% |
| 4 | 2048×2048 | 0.313 | 49.3% |
| 8 | 4096×2048 | 0.647 | 23.9% |

---

## 16. Pengujian yang Telah Dilakukan

| Pengujian | Hasil |
|---|---|
| Hitung dan simpan checkpoint — 4 proses | ✅ Lulus |
| Muat dari checkpoint — 4 proses | ✅ Lulus |
| Checkpoint rusak → hitung ulang otomatis | ✅ Lulus |
| Simulasi kegagalan rank 1 → restart | ✅ Lulus |
| Validasi hasil: selisih absolut maksimum | ✅ 0.000000000000000e+00 |
| Strong scaling: 1, 2, 4, 8 proses | ✅ Selesai |
| Throughput: 1, 2, 4, 8 proses | ✅ Selesai |
| Tahapan MPI: 1, 2, 4, 8 proses | ✅ Selesai |
| Weak scaling: 1, 2, 4, 8 proses | ✅ Selesai |
| Dashboard web Flask (port 5001) | ✅ Berjalan |

---

## 17. Keterbatasan

- Uji simulasi kegagalan dilakukan pada `uji_restart_4096.py` (versi sebelumnya), belum diulang pada versi final.
- Kegagalan komputer fisik (mati listrik saat I/O disk) belum diuji secara langsung.
- Konfigurasi 16 proses belum diuji.
- Seluruh pengujian berjalan pada satu komputer, bukan multi-node.
- Weak scaling menggunakan input sintetis, bukan dari `parallel_checkpoint_4096_final.py`.
- Pemulihan bersifat manual — pengguna harus menjalankan ulang program setelah gangguan.
- Checkpoint hanya menyimpan hasil per blok rank, bukan progress di tengah perkalian satu blok.
