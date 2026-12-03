# Implementasi Komputasi Paralel Berbasis Python MPI (mpi4py) dengan Mekanisme Checkpoint Recovery untuk Menghitung Perkalian Matriks 4096×4096

Proyek UAS Komputasi Paralel dan Terdistribusi — Tema 3: High-Performance Computing untuk Komputasi Matriks.

Pemulihan dalam proyek ini adalah checkpoint–restart manual, bukan pemulihan otomatis ketika sebuah rank berhenti.

---

## Daftar Isi

1. [Fungsi Utama](#1-fungsi-utama)
2. [Topologi dan Arsitektur](#2-topologi-dan-arsitektur)
3. [Lingkungan Pengujian](#3-lingkungan-pengujian)
4. [Dependensi dan Instalasi](#4-dependensi-dan-instalasi)
5. [Struktur Berkas](#5-struktur-berkas)
6. [Input dan Referensi](#6-input-dan-referensi)
7. [Menjalankan Program](#7-menjalankan-program)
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

## 1. Fungsi Utama

- Menghitung perkalian matriks A × B berukuran 4096×4096 secara paralel.
- Membagi baris matriks A secara merata ke setiap proses MPI.
- Menyimpan hasil blok setiap proses sebagai checkpoint (file `.npz`) setelah selesai dihitung.
- Memuat checkpoint yang sesuai saat eksekusi diulang tanpa menghitung ulang.
- Menghitung ulang blok jika checkpoint tidak ada atau rusak (checksum tidak cocok).
- Mengumpulkan semua blok hasil di Rank 0 (Master) via `comm.Gather()`.
- Memvalidasi hasil gabungan terhadap referensi sekuensial dengan toleransi 1e-6.

> Checkpoint disimpan setelah seluruh blok satu rank selesai. Kemajuan di tengah perkalian satu blok tidak disimpan.

---

## 2. Topologi dan Arsitektur

| Komponen | Implementasi |
|---|---|
| Master | Rank 0 — load input, hitung identity hash, broadcast, gather hasil, validasi |
| Worker | Rank 1+ — terima baris, cek checkpoint, hitung blok, simpan checkpoint |
| Komunikasi | MPI via mpi4py (OpenMPI) — Bcast, Scatter, Gather |
| Shared Storage | Folder `shared_storage/` untuk checkpoint dan hasil gabungan |
| Monitoring | `monitoring.py` — status checkpoint, CPU, RAM, waktu per rank |

Seluruh proses berjalan pada satu komputer. Shared storage berupa folder lokal, bukan NFS atau HDFS.

Alur kerja pada 4 proses:

```
Rank 0: baris [0:1024]      ─┐
Rank 1: baris [1024:2048]   ─┤─→ Gather di Rank 0 → Validasi → Hasil
Rank 2: baris [2048:3072]   ─┤
Rank 3: baris [3072:4096]   ─┘
   │
   └─→ shared_storage/checkpoints_4096_final/<identity>/
           blok_000000_001024.npz
           blok_001024_002048.npz
           blok_002048_003072.npz
           blok_003072_004096.npz
```

---

## 3. Lingkungan Pengujian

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

## 4. Dependensi dan Instalasi

```bash
# Install OpenMPI (Linux)
sudo apt install openmpi-bin libopenmpi-dev

# Buat virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install Python packages
pip install -r requirements.txt
```

**requirements.txt:**
```
matplotlib>=3.7
mpi4py>=3.1
numpy>=1.24
pandas>=2.0
psutil>=5.9
threadpoolctl>=3.1
flask>=3.0
```

---

## 5. Struktur Berkas

```
matriks-mpi-checkpoint/
│
├── data/                              ← Input matriks (.npy)
│   ├── matriks_A_4096.npy             ← Matriks A 4096×4096 float64 (seed=42)
│   ├── matriks_B_4096.npy             ← Matriks B 4096×4096 float64 (seed=7)
│   ├── matriks_A_512.npy              ← Matriks A 512×512 float64
│   └── matriks_B_512.npy              ← Matriks B 512×512 float64
│
├── results/                           ← Output benchmark, grafik, hasil komputasi
│   ├── C_sequential_4096.npy          ← Referensi hasil sekuensial
│   ├── C_parallel_checkpoint_4096_final.npy
│   ├── ringkasan_strong_scaling_awal.csv
│   ├── ringkasan_throughput.csv
│   ├── ringkasan_tahapan_awal.csv
│   ├── ringkasan_weak_scaling_awal.csv
│   ├── ringkasan_monitoring_sistem.csv
│   └── grafik_*.png
│
├── shared_storage/                    ← Checkpoint & hasil paralel
│   ├── checkpoints_4096_final/<id>/
│   │   ├── blok_000000_001024.npz
│   │   ├── blok_001024_002048.npz
│   │   ├── blok_002048_003072.npz
│   │   └── blok_003072_004096.npz
│   └── results/C_parallel_checkpoint_4096_final.npy
│
├── templates/
│   └── index.html                     ← Dashboard web UI
│
├── parallel_checkpoint_4096_final.py  ← Program paralel MPI (UTAMA)
├── sequential_4096.py                 ← Referensi sekuensial 4096×4096
├── sequential.py                      ← Referensi sekuensial 512×512
├── parallel.py                        ← Versi paralel 512×512
├── parallel_checkpoint.py             ← Versi paralel + checkpoint 512×512
├── preprocess_4096.py                 ← Generate matriks random 4096×4096
├── siapkan_matriks.py                 ← Generate matriks random 512×512
├── benchmark_mpi_4096.py              ← Strong scaling benchmark
├── benchmark_tahapan.py               ← Benchmark per tahapan MPI
├── weak_scaling.py                    ← Weak scaling + monitoring
├── analisis_benchmark.py              ← Analisis strong scaling → CSV + grafik
├── analisis_tahapan.py                ← Analisis tahapan → CSV + grafik
├── analisis_throughput.py             ← Analisis throughput → CSV + grafik
├── analisis_weak_scaling.py           ← Analisis weak scaling → CSV + grafik
├── buat_grafik_monitoring.py          ← Grafik monitoring CPU/RAM
├── buat_ringkasan_monitoring.py       ← Ringkasan monitoring → CSV
├── uji_restart_4096.py                ← Uji restart terkontrol
├── uji_checkpoint_rusak_final.py      ← Uji checkpoint rusak
├── siapkan_uji_checkpoint_rusak.py    ← Persiapan skenario checkpoint rusak
├── checkpoint.py                      ← Modul simpan/muat checkpoint
├── shared_storage.py                  ← Pengelolaan direktori shared storage
├── monitoring.py                      ← Modul monitoring CPU/RAM per rank
├── cek_perangkat.py                   ← Cek spesifikasi hardware
├── rekam_lingkungan.py                ← Catat lingkungan pengujian
├── dashboard.py                       ← Dashboard web Flask
├── Dockerfile                         ← Docker image
├── docker-compose.yml                 ← Docker Compose
└── requirements.txt                   ← Daftar dependensi Python
```

---

## 6. Input dan Referensi

Program utama memerlukan tiga berkas:

```
data/matriks_A_4096.npy        ← Matriks A (random float64, seed=42)
data/matriks_B_4096.npy        ← Matriks B (random float64, seed=7)
results/C_sequential_4096.npy  ← Referensi hasil sekuensial
```

Generate input (jika belum ada):

```bash
python3 preprocess_4096.py      # buat matriks_A dan matriks_B
python3 sequential_4096.py      # buat referensi C_sequential_4096
```

Semua array harus berukuran 4096×4096, tipe float64.

---

## 7. Menjalankan Program

**Jalankan program paralel utama (4 proses):**

```bash
mpirun -n 4 python3 parallel_checkpoint_4096_final.py
```

Output saat checkpoint belum ada:
```
Rank 0, baris [0:1024):    DIHITUNG DAN DISIMPAN KE SHARED STORAGE (komputasi X.XXX s)
Rank 1, baris [1024:2048): DIHITUNG DAN DISIMPAN KE SHARED STORAGE (komputasi X.XXX s)
Rank 2, baris [2048:3072): DIHITUNG DAN DISIMPAN KE SHARED STORAGE (komputasi X.XXX s)
Rank 3, baris [3072:4096): DIHITUNG DAN DISIMPAN KE SHARED STORAGE (komputasi X.XXX s)
Selisih absolut maksimum: 0.000000000000000e+00
Sesuai referensi: True
```

Output saat checkpoint sudah ada:
```
Rank 0, baris [0:1024):    DIMUAT DARI SHARED STORAGE CHECKPOINT
Rank 1, baris [1024:2048): DIMUAT DARI SHARED STORAGE CHECKPOINT
...
```

---

## 8. Dashboard Web

**Jalankan dashboard:**

```bash
python3 dashboard.py
```

Buka browser → `http://localhost:5001`

**Halaman dashboard:**

| Menu | Fungsi |
|---|---|
| ▶ Jalankan Job | Mulai atau lanjutkan komputasi MPI, lihat progress bar dan log real-time |
| 🖥️ Rank Monitor | Visualisasi pembagian kerja Master (Rank 0) dan Worker (Rank 1+) |
| 💾 Checkpoint | Status checkpoint di disk dan localStorage browser |
| 📊 Benchmark | Tabel speedup, efisiensi, throughput, latency |
| 📈 Grafik | Semua grafik hasil benchmark |

**API endpoints:**

| Endpoint | Method | Fungsi |
|---|---|---|
| `/api/benchmark` | GET | Data benchmark (JSON) |
| `/api/checkpoint` | GET | Status checkpoint (JSON) |
| `/api/graphs` | GET | List grafik tersedia (JSON) |
| `/api/job/start` | POST | Mulai job MPI baru |
| `/api/job/resume` | POST | Lanjutkan dari checkpoint |
| `/api/job/stop` | POST | Hentikan job yang berjalan |
| `/api/job/status` | GET | Status job saat ini |
| `/api/job/logs` | GET | Log output job |
| `/results/<file>` | GET | Serve file grafik PNG |

**Fitur localStorage (checkpoint recovery via browser):**
- Saat job berjalan, state disimpan otomatis ke `localStorage` browser.
- Kalau laptop mati atau browser ditutup, saat buka kembali dashboard akan mendeteksi sesi yang belum selesai dan menampilkan banner **"Lanjutkan Sekarang"**.

---

## 9. Lokasi Hasil

| Lokasi | Isi |
|---|---|
| `shared_storage/checkpoints_4096_final/<id>/blok_*.npz` | Checkpoint per rank |
| `shared_storage/results/C_parallel_checkpoint_4096_final.npy` | Hasil matriks C gabungan |
| `results/ringkasan_*.csv` | Data benchmark |
| `results/grafik_*.png` | Grafik performa |

---

## 10. Restart Manual

Setelah eksekusi berhenti di tengah jalan:

1. Pastikan job MPI sebelumnya sudah berhenti.
2. Jangan ubah input atau hapus checkpoint.
3. Jalankan ulang perintah yang sama.
4. Rank yang checkpointnya valid akan memuat dari disk — tidak hitung ulang.

> Gunakan jumlah proses yang sama agar pembagian blok cocok dengan checkpoint yang ada.

---

## 11. Pengamanan Checkpoint

Program memverifikasi setiap checkpoint sebelum dipakai:

| Pemeriksaan | Detail |
|---|---|
| Versi skema | Harus cocok dengan `SCHEMA = 1` |
| Identity hash | SHA-256 dari isi A, B, konfigurasi (N, dtype, schema) |
| Rentang baris | `row_start` dan `row_end` harus sesuai rank |
| Shape & dtype | (rows, 4096), float64 |
| Nilai finite | Tidak boleh ada NaN atau infinity |
| Checksum blok | SHA-256 dari isi blok C |

Checkpoint ditulis secara atomic (write ke temp file → rename) untuk mencegah file korup akibat gangguan saat penulisan.

---

## 12. Validasi Hasil

Program membandingkan hasil paralel dengan referensi sekuensial.

**Kriteria lulus:** `selisih absolut maksimum < 1e-6`

Hasil pengujian versi final (4 proses):
```
Selisih absolut maksimum: 0.000000000000000e+00
Sesuai referensi: True
```

---

## 13. Monitoring

Setiap rank mencetak ringkasan saat selesai:

```
[MONITORING] rank=0 proses=4
[MONITORING] status_checkpoint=CHECKPOINT_VALID
[MONITORING] cpu=85.00%
[MONITORING] ram=2.45 GB / 4.00 GB (61.25%)
[MONITORING] waktu_berjalan=12.345 detik
```

Ringkasan sistem tersimpan di `results/ringkasan_monitoring_sistem.csv`.

---

## 14. Hasil Benchmark

### Strong Scaling (matriks 4096×4096, 3 ulangan)

| Proses | Waktu Median (s) | Speedup | Efisiensi |
|---|---|---|---|
| 1 | 5.468 | 1.00× | 100.0% |
| 2 | 3.208 | 1.70× | 85.2% |
| 4 | 2.194 | **2.49×** | **62.3%** |
| 8 | 2.487 | 2.20× | 27.5% |

> 4 proses memberikan waktu terbaik (2.194 s) dan speedup tertinggi (2.49×). Performa turun di 8 proses karena overhead Bcast B yang tinggi (0.302 s) melebihi gain komputasi.

### Throughput

| Proses | Throughput (task/s) | Waktu Pipeline (s) |
|---|---|---|
| 1 | 0.1829 | 5.468 |
| 2 | 0.3117 | 3.208 |
| 4 | **0.4557** | **2.194** |
| 8 | 0.4020 | 2.487 |

> Throughput tertinggi pada 4 proses: **0.4557 task/s** (+149% dari 1 proses).

### Latency Komunikasi MPI (tahapan)

| Proses | Scatter (s) | Bcast (s) | Compute (s) | Gather (s) | Pipeline (s) |
|---|---|---|---|---|---|
| 1 | 0.017 | 0.000 | 5.401 | 0.013 | 5.431 |
| 2 | 0.036 | 0.053 | 4.130 | 0.087 | 4.242 |
| 4 | 0.044 | 0.082 | 2.195 | 0.120 | 2.334 |
| 8 | 0.071 | **0.302** | 2.162 | 0.222 | 2.512 |

> Bcast B pada 8 proses mencapai **0.302 s** — bottleneck utama yang menyebabkan pipeline 8 proses lebih lambat dari 4 proses.

### Monitoring Sistem (Weak Scaling)

| Proses | RAM Rata-rata | RAM Maksimum | CPU Rata-rata | CPU Maksimum |
|---|---|---|---|---|
| 1 | 79.2% | 85.2% | 31.6% | 63.0% |
| 2 | 86.3% | 89.6% | 26.4% | 41.8% |
| 4 | 89.2% | 92.6% | 72.5% | 100.0% |
| 8 | 89.6% | 92.2% | 82.7% | 100.0% |

---

## 15. Weak Scaling

Setiap proses mengerjakan 512 baris × 2048 kolom. Ukuran A bertambah seiring jumlah proses.

```bash
mpirun -n 1 python3 weak_scaling.py
mpirun -n 2 python3 weak_scaling.py
mpirun -n 4 python3 weak_scaling.py
mpirun -n 8 python3 weak_scaling.py
python3 buat_ringkasan_monitoring.py
python3 buat_grafik_monitoring.py
```

| Proses | Ukuran A | Waktu Pipeline (s) | Efisiensi Weak |
|---|---|---|---|
| 1 | 512×2048 | 0.154 | 100.0% |
| 2 | 1024×2048 | 0.204 | 75.6% |
| 4 | 2048×2048 | 0.313 | 49.3% |
| 8 | 4096×2048 | 0.647 | 23.9% |

> Efisiensi weak scaling menurun seiring bertambahnya proses, disebabkan oleh overhead komunikasi MPI dan persaingan sumber daya (RAM 86–92%, CPU mencapai 100% pada 4 dan 8 proses).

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
