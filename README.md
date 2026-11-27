# Perkalian Matriks Citra Grayscale dengan MPI dan Checkpoint–Restart

## Judul proyek

Implementasi Perkalian Matriks Citra Grayscale 4096 x 4096
Menggunakan Pemrograman Paralel Berbasis Python MPI (mpi4py)
dengan Mekanisme Checkpoint Recovery.

Recovery dalam proyek ini adalah checkpoint–restart manual,
bukan pemulihan otomatis ketika sebuah rank berhenti.

## Fungsi utama

- Menghitung perkalian matriks A dan B berukuran 4096 × 4096.
- Membagi baris matriks A secara merata antarproses MPI.
- Menyimpan hasil blok setiap proses sebagai checkpoint.
- Memuat checkpoint yang sesuai pada eksekusi berikutnya.
- Menghitung ulang blok jika checkpoint tidak dapat digunakan.
- Mengumpulkan blok hasil pada rank 0.
- Membandingkan hasil gabungan dengan referensi sekuensial.

Checkpoint disimpan setelah seluruh blok milik satu rank selesai
dihitung. Kemajuan di tengah perkalian sebuah blok tidak disimpan.

## Lingkungan pengujian

| Komponen | Spesifikasi |
|---|---|
| Sistem operasi | Windows 11 Home Single Language, build 26200 |
| Prosesor | AMD Ryzen 3 7320U with Radeon Graphics |
| Core fisik | 4 |
| Prosesor logis | 8 |
| Memori total yang dilaporkan sistem | 7,28 GiB |
| Python | 3.11.9 |
| NumPy | 2.4.6 |
| mpi4py | 4.1.2 |
| Microsoft MPI | 10.1.12498.52 |

Program final membatasi penggunaan BLAS menjadi satu thread
per proses MPI melalui threadpoolctl.

RAM tersedia pada saat pencatatan lingkungan bukan pengukuran
penggunaan memori selama benchmark.

## Dependensi

Program utama memerlukan:

- Python
- NumPy
- mpi4py
- threadpoolctl
- Microsoft MPI Runtime

Skrip analisis grafik juga memerlukan Matplotlib.
Skrip dokumentasi lingkungan lengkap menggunakan paket wmi.

Daftar versi paket Python pada virtual environment pengujian
tersimpan dalam `requirements.txt`.

Untuk memasang paket pada virtual environment baru:

```bat
python -m pip install -r requirements.txt
```

Microsoft MPI Runtime perlu dipasang secara terpisah.
Instalasi ulang pada lingkungan baru belum diuji.

Rincian lingkungan yang telah direkam tersedia pada:

    results/lingkungan_pengujian_lengkap.txt

## Berkas penting

| Berkas | Fungsi |
|---|---|
| parallel_checkpoint_4096_final.py | Program utama versi final |
| parallel_checkpoint_4096.py | Versi checkpoint sebelumnya |
| sequential_4096.py | Program referensi sekuensial |
| uji_restart_4096.py | Uji restart terkontrol pada versi sebelumnya |
| siapkan_uji_checkpoint_rusak.py | Menyiapkan salinan khusus uji checkpoint rusak |
| uji_checkpoint_rusak_final.py | Skrip uji yang dihasilkan saat persiapan |
| benchmark_mpi_4096.py | Strong scaling awal |
| weak_scaling.py | Weak scaling menggunakan input sintetis |
| benchmark_tahapan.py | Pengukuran durasi tahapan |
| analisis_benchmark.py | Analisis strong scaling awal |
| analisis_weak_scaling.py | Analisis weak scaling |
| analisis_tahapan.py | Analisis durasi tahapan |
| rekam_lingkungan_lengkap.py | Dokumentasi lingkungan pengujian |

Skrip lama dan skrip pengujian dipertahankan sebagai pendukung.
Jangan menghapusnya hanya berdasarkan nama berkas.

## Input dan referensi

Program utama memerlukan berkas berikut:

    data/matriks_A_4096.npy
    data/matriks_B_4096.npy
    results/C_sequential_4096.npy

Ketiga array harus berukuran 4096 × 4096 dan bertipe float64.

Referensi sekuensial harus berasal dari pasangan input A dan B
yang sedang digunakan. Program memeriksa bentuk, tipe data,
dan nilai non-finite, tetapi tidak membuktikan asal referensi.

Input dan referensi pada proyek yang telah diuji sudah tersedia.
Jangan membuat ulang input untuk sekadar memuat checkpoint.

## Menjalankan program utama

Buka CMD pada folder proyek:

```bat
cd /d C:\Users\PC-ASUS\matriks-mpi-checkpoint
.venv\Scripts\activate
```

Jalankan dua proses MPI:

```bat
"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe" -n 2 python -u parallel_checkpoint_4096_final.py
```

Jika checkpoint yang sesuai belum tersedia, rank akan menampilkan:

    DIHITUNG DAN DISIMPAN

Jika checkpoint valid sudah tersedia, rank akan menampilkan:

    DIMUAT DARI CHECKPOINT

Urutan pesan antar-rank dapat berbeda.

Program utama versi final telah diuji dengan dua proses.
Jumlah proses harus membagi 4096 secara habis.
Terpenuhinya syarat pembagian tidak menjamin konfigurasi
tersebut cukup memori atau lebih cepat.

## Lokasi hasil

Checkpoint program final:

    checkpoints_4096_final/<identitas_input>/

Hasil gabungan yang lolos validasi:

    results/C_parallel_checkpoint_4096_final.npy

Nama berkas checkpoint menunjukkan rentang baris. Pada dua proses:

    blok_000000_002048.npz
    blok_002048_004096.npz

Identitas pekerjaan dibentuk dari hash isi A dan B serta
konfigurasi skema, ukuran, dan tipe data.

Jika input berubah, program menggunakan identitas pekerjaan lain.

## Restart manual

Setelah sebuah eksekusi berhenti:

1. Pastikan job MPI sebelumnya sudah berhenti.
2. Jangan mengubah input atau menghapus checkpoint.
3. Jalankan ulang perintah program utama.
4. Periksa status setiap rank dan hasil validasinya.

Gunakan jumlah proses yang sama untuk memakai kembali pembagian
blok yang telah disimpan.

Program tidak menggabungkan atau memecah checkpoint lama agar
sesuai dengan perubahan jumlah proses.

Restart tetap dilakukan oleh pengguna. Tidak ada penggantian
rank atau pemulihan otomatis dalam job MPI yang sama.

## Pengamanan checkpoint

Program final memeriksa:

- Versi skema checkpoint.
- Identitas input.
- Rentang baris.
- Bentuk dan tipe data blok.
- Nilai NaN atau infinity.
- Checksum isi blok.

Checkpoint ditulis ke berkas sementara, kemudian mengganti
berkas akhir setelah penulisan selesai.

Mekanisme ini bukan jaminan terhadap semua kegagalan listrik,
kerusakan perangkat penyimpanan, atau perubahan input saat
program sedang berjalan.

Jangan menjalankan beberapa job program final secara bersamaan
pada direktori checkpoint yang sama.

## Validasi hasil

Program membandingkan hasil dengan referensi sekuensial.

Kriteria kelulusan:

    selisih absolut maksimum < 1e-6

Pengujian versi final yang telah dilakukan menghasilkan:

    Selisih absolut maksimum: 0.000000000000000e+00
    Sesuai referensi: True

Jika validasi gagal, output hasil tidak diperbarui.
Berkas hasil lama, jika ada, tetap berada di lokasi sebelumnya.
Periksa pesan eksekusi, bukan hanya keberadaan berkas output.

## Pengujian yang telah dilakukan

| Pengujian | Hasil |
|---|---|
| Versi final: menghitung dan menyimpan, dua proses | Lulus |
| Versi final: memuat checkpoint, dua proses | Lulus |
| Versi final: checkpoint tidak dapat dibaca pada salinan uji | Lulus |
| Versi sebelumnya: restart setelah Abort(99) | Lulus |
| Strong scaling awal: 1, 2, 4, 8 proses | Selesai |
| Weak scaling sintetis: 1, 2, 4, 8 proses | Selesai |
| Pengukuran tahapan: 1, 2, 4, 8 proses | Selesai |

Pada uji checkpoint rusak, rank 0 memuat checkpoint valid,
sedangkan rank 1 menghitung ulang bloknya.
Hasil gabungan memiliki selisih maksimum nol.

Uji tersebut menggunakan folder terpisah:

    checkpoints_4096_uji_rusak/

Output pengujiannya:

    results/C_uji_checkpoint_rusak_final.npy

Skrip persiapan uji menolak menimpa artefak pengujian yang
sudah ada. Jangan menghapus checkpoint utama untuk mengulang uji.

## Batas bukti pengujian

- Uji penghentian terkontrol belum diulang pada versi final.
- Pemeriksaan checksum pada arsip yang masih dapat dibaca
  belum diuji secara khusus.
- Kegagalan komputer fisik belum diuji.
- Konfigurasi 16 proses belum diuji.
- OpenMP belum diverifikasi.

## Hasil benchmark

Ringkasan dan grafik:

    results/ringkasan_strong_scaling_awal.csv
    results/grafik_strong_scaling_awal.png

    results/ringkasan_weak_scaling_awal.csv
    results/grafik_weak_scaling_awal.png

    results/ringkasan_tahapan_awal.csv
    results/grafik_tahapan_awal.png

Setiap konfigurasi benchmark menggunakan tiga ulangan.
Validasi dilakukan pada hasil ulangan terakhir.

Strong scaling awal, weak scaling, dan pengukuran tahapan adalah
eksperimen terpisah. Jangan mencampurkan waktunya menjadi satu
seri benchmark.

Hasil benchmark tersebut bukan pengukuran kinerja
parallel_checkpoint_4096_final.py.

Pada strong scaling awal dan eksperimen tahapan, empat proses
memiliki median pipeline terendah di antara konfigurasi yang diuji.

Durasi operasi kolektif bukan waktu transfer murni.
Maksimum setiap tahap dapat berasal dari rank berbeda sehingga
tidak dijumlahkan sebagai waktu pipeline.