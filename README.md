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
8. [Lokasi Hasil](#8-lokasi-hasil)
9. [Restart Manual](#9-restart-manual)
10. [Pengamanan Checkpoint](#10-pengamanan-checkpoint)
11. [Validasi Hasil](#11-validasi-hasil)
12. [Monitoring](#12-monitoring)
13. [Weak Scaling dan Monitoring](#13-weak-scaling-dan-monitoring)
14. [Pengujian yang Telah Dilakukan](#14-pengujian-yang-telah-dilakukan)
15. [Keterbatasan](#15-keterbatasan)
16. [Hasil Benchmark](#16-hasil-benchmark)

---

## 1. Fungsi Utama

- Menghitung perkalian matriks A dan B berukuran 4096×4096 secara paralel.
- Membagi baris matriks A secara merata ke setiap proses MPI.
- Menyimpan hasil blok setiap proses sebagai checkpoint (file `.npz`).
- Memuat checkpoint yang sesuai saat eksekusi diulang (recovery).
- Menghitung ulang blok jika checkpoint tidak ada atau rusak.
- Mengumpulkan semua blok hasil di Rank 0 (Master).
- Memvalidasi hasil gabungan terhadap referensi sekuensial.

> Checkpoint disimpan setelah seluruh blok satu rank selesai dihitung. Kemajuan di tengah perkalian satu blok tidak disimpan.

---

## 2. Topologi dan Arsitektur

| Komponen | Implementasi |
|---|---|
| Master | Rank 0 — load input, broadcast identity, gather hasil, validasi |
| Worker | Rank 1+ — terima baris, hitung blok, simpan checkpoint |
| Communication | MPI via mpi4py (OpenMPI) |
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
   └─→ shared_storage/checkpoints_4096_final/<identity>/ (dimuat saat restart)
```

---

## 3. Lingkungan Pengujian

| Komponen | Spesifikasi |
|---|---|
| Sistem operasi | Linux (Ubuntu) |
| Prosesor | Intel Pentium N3540 |
| Core fisik | 4 |
| Python | 3.x |
| NumPy | 2.4.6 |
| mpi4py | 4.1.2 |
| OpenMPI | 4.1.6 |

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
│   ├── matriks_A_4096.npy
│   ├── matriks_B_4096.npy
│   ├── matriks_A_512.npy
│   └── matriks_B_512.npy
│
├── results/                           ← Output benchmark & grafik
│   ├── C_sequential_4096.npy
│   ├── ringkasan_strong_scaling_awal.csv
│   ├── ringkasan_throughput.csv
│   ├── ringkasan_tahapan_awal.csv
│   ├── ringkasan_weak_scaling_awal.csv
│   ├── ringkasan_monitoring_sistem.csv
│   └── grafik_*.png
│
├── shared_storage/                    ← Checkpoint & hasil paralel
│   └── checkpoints_4096_final/<id>/
│       ├── blok_000000_002048.npz
│       └── blok_002048_004096.npz
│
├── templates/
│   └── index.html                     ← Dashboard web UI
│
│── Program Utama ──────────────────────────────────────────────
├── parallel_checkpoint_4096_final.py  ← Program paralel MPI (UTAMA)
├── sequential_4096.py                 ← Referensi sekuensial 4096×4096
├── sequential.py                      ← Referensi sekuensial 512×512
├── parallel.py                        ← Versi paralel 512×512
├── parallel_checkpoint.py             ← Versi paralel + checkpoint 512×512
│
│── Persiapan Data ─────────────────────────────────────────────
├── preprocess_4096.py                 ← Generate matriks random 4096×4096
├── siapkan_matriks.py                 ← Generate matriks random 512×512
│
│── Benchmark & Analisis ───────────────────────────────────────
├── benchmark_mpi_4096.py              ← Strong scaling benchmark
├── benchmark_tahapan.py               ← Benchmark per tahapan MPI
├── weak_scaling.py                    ← Weak scaling + monitoring
├── analisis_benchmark.py              ← Analisis strong scaling → CSV + grafik
├── analisis_tahapan.py                ← Analisis tahapan → CSV + grafik
├── analisis_throughput.py             ← Analisis throughput → CSV + grafik
├── analisis_weak_scaling.py           ← Analisis weak scaling → CSV + grafik
├── buat_grafik_monitoring.py          ← Grafik monitoring
├── buat_ringkasan_monitoring.py       ← Ringkasan monitoring → CSV
│
│── Pengujian ──────────────────────────────────────────────────
├── uji_restart_4096.py                ← Uji restart terkontrol
├── uji_checkpoint_rusak_final.py      ← Uji checkpoint rusak
├── siapkan_uji_checkpoint_rusak.py    ← Persiapan skenario checkpoint rusak
├── test_checkpoint.py                 ← Unit test modul checkpoint
├── test_dashboard.py                  ← Test dashboard Flask
│
│── Utilitas ───────────────────────────────────────────────────
├── checkpoint.py                      ← Modul simpan/muat checkpoint
├── shared_storage.py                  ← Pengelolaan direktori shared storage
├── monitoring.py                      ← Modul monitoring CPU/RAM per rank
├── cek_perangkat.py                   ← Cek spesifikasi hardware
├── rekam_lingkungan.py                ← Catat lingkungan pengujian
├── dashboard.py                       ← Dashboard web Flask
│
└── Docker ─────────────────────────────────────────────────────
    ├── Dockerfile
    ├── docker-compose.yml
    └── .dockerignore
```

---

## 6. Input dan Referensi

Program utama memerlukan:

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

**Jalankan via dashboard web:**

```bash
python3 dashboard.py
# Buka browser → http://localhost:5001
```

Output saat checkpoint belum ada:
```
Rank 0, baris [0:1024): DIHITUNG DAN DISIMPAN KE SHARED STORAGE (komputasi X.XXX s)
```

Output saat checkpoint sudah ada:
```
Rank 0, baris [0:1024): DIMUAT DARI SHARED STORAGE CHECKPOINT
```

---

## 8. Lokasi Hasil

| Lokasi | Isi |
|---|---|
| `shared_storage/checkpoints_4096_final/<id>/blok_*.npz` | Checkpoint per rank |
| `shared_storage/results/C_parallel_checkpoint_4096_final.npy` | Hasil gabungan |
| `results/ringkasan_*.csv` | Data benchmark |
| `results/grafik_*.png` | Grafik performa |

---

## 9. Restart Manual

Setelah eksekusi berhenti di tengah jalan:

1. Pastikan job MPI sebelumnya sudah berhenti.
2. Jangan ubah input atau hapus checkpoint.
3. Jalankan ulang perintah yang sama.
4. Rank yang checkpointnya valid akan memuat dari disk — tidak hitung ulang.

> Gunakan jumlah proses yang sama agar pembagian blok cocok.

---

## 10. Pengamanan Checkpoint

Program final memverifikasi setiap checkpoint:

| Pemeriksaan | Keterangan |
|---|---|
| Versi skema | Harus cocok dengan `SCHEMA = 1` |
| Identity hash | SHA-256 dari isi A, B, konfigurasi |
| Rentang baris | `row_start` dan `row_end` harus sesuai rank |
| Shape & dtype | 4096×(rows), float64 |
| Nilai finite | Tidak boleh ada NaN atau infinity |
| Checksum blok | SHA-256 isi blok C |

Checkpoint ditulis secara atomic (temp file → rename) untuk mencegah file korup akibat gangguan saat penulisan.

---

## 11. Validasi Hasil

Program membandingkan hasil dengan referensi sekuensial.

**Kriteria lulus:** `selisih absolut maksimum < 1e-6`

Hasil pengujian versi final:
```
Selisih absolut maksimum: 0.000000000000000e+00
Sesuai referensi: True
```

---

## 12. Monitoring

Setiap rank mencetak ringkasan saat selesai:

```
[MONITORING] rank=0 proses=4
[MONITORING] status_checkpoint=CHECKPOINT_VALID
[MONITORING] cpu=85.00%
[MONITORING] ram=2.45 GB / 4.00 GB (61.25%)
[MONITORING] waktu_berjalan=12.345 detik
```

Data monitoring tersimpan di `results/ringkasan_monitoring_sistem.csv`.

---

## 13. Weak Scaling dan Monitoring

Setiap proses mengerjakan 512 baris × 2048 kolom. Ukuran A bertambah seiring jumlah proses.

```bash
mpirun -n 1 python3 weak_scaling.py
mpirun -n 2 python3 weak_scaling.py
mpirun -n 4 python3 weak_scaling.py
mpirun -n 8 python3 weak_scaling.py
python3 buat_ringkasan_monitoring.py
python3 buat_grafik_monitoring.py
```

| Proses | Ukuran A | Median Pipeline (s) | Efisiensi |
|---|---|---|---|
| 1 | 512×2048 | 0.1816 | 100% |
| 2 | 1024×2048 | 0.2250 | ~81% |
| 4 | 2048×2048 | 0.5268 | ~34% |
| 8 | 4096×2048 | 0.7874 | ~23% |

---

## 14. Pengujian yang Telah Dilakukan

| Pengujian | Hasil |
|---|---|
| Hitung dan simpan checkpoint (4 proses) | ✅ Lulus |
| Muat dari checkpoint (4 proses) | ✅ Lulus |
| Checkpoint rusak → hitung ulang otomatis | ✅ Lulus |
| Simulasi kegagalan rank 1 → restart | ✅ Lulus |
| Strong scaling: 1, 2, 4, 8 proses | ✅ Selesai |
| Weak scaling sintetis: 1, 2, 4, 8 proses | ✅ Selesai |
| Pengukuran tahapan MPI: 1, 2, 4, 8 proses | ✅ Selesai |
| Dashboard web Flask | ✅ Berjalan di port 5001 |

---

## 15. Keterbatasan

- Uji simulasi kegagalan dilakukan pada versi sebelumnya (`uji_restart_4096.py`), belum diulang pada versi final.
- Kegagalan komputer fisik (mati listrik) belum diuji secara langsung.
- Konfigurasi 16 proses belum diuji.
- Seluruh pengujian berjalan pada satu komputer, bukan multi-node.
- Weak scaling menggunakan input sintetis, bukan dari `parallel_checkpoint_4096_final.py`.
- Pemulihan bersifat manual — pengguna harus menjalankan ulang program.

---

## 16. Hasil Benchmark

| File | Isi |
|---|---|
| `results/ringkasan_strong_scaling_awal.csv` | Speedup & efisiensi 1–8 proses |
| `results/ringkasan_throughput.csv` | Throughput (task/s) per proses |
| `results/ringkasan_tahapan_awal.csv` | Latency per tahapan MPI |
| `results/ringkasan_weak_scaling_awal.csv` | Weak scaling efisiensi |
| `results/ringkasan_monitoring_sistem.csv` | CPU/RAM peak per konfigurasi |
| `results/grafik_strong_scaling_awal.png` | Grafik speedup |
| `results/grafik_throughput.png` | Grafik throughput |
| `results/grafik_tahapan_awal.png` | Grafik latency |
| `results/grafik_weak_scaling_awal.png` | Grafik weak scaling |
| `results/grafik_weak_scaling_monitoring.png` | Grafik CPU/RAM |
