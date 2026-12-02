# Perkalian Matriks Citra Grayscale dengan MPI dan Checkpoint–Restart


Implementasi Perkalian Matriks Citra Grayscale 4096 × 4096 Menggunakan
Pemrograman Paralel Berbasis Python MPI (mpi4py) dengan Mekanisme
Checkpoint Recovery.


Proyek UAS Komputasi Paralel dan Terdistribusi, Tema 3: High-Performance
Computing untuk Komputasi Matriks.


Recovery dalam proyek ini adalah checkpoint–restart manual, bukan pemulihan
otomatis ketika sebuah rank berhenti.


## Daftar isi


1. Fungsi utama
2. Topologi dan arsitektur
3. Lingkungan pengujian
4. Dependensi dan instalasi
5. Berkas penting
6. Input dan referensi
7. Menjalankan program utama
8. Lokasi hasil
9. Restart manual
10. Pengamanan checkpoint
11. Validasi hasil
12. Monitoring
13. Weak scaling dan monitoring
14. Pengujian yang telah dilakukan
15. Batas bukti pengujian
16. Hasil benchmark lainnya


## 1. Fungsi utama


- Menghitung perkalian matriks A dan B berukuran 4096 × 4096.
- Membagi baris matriks A secara merata antarproses MPI.
- Menyimpan hasil blok setiap proses sebagai checkpoint.
- Memuat checkpoint yang sesuai pada eksekusi berikutnya.
- Menghitung ulang blok jika checkpoint tidak dapat digunakan.
- Mengumpulkan blok hasil pada rank 0.
- Membandingkan hasil gabungan dengan referensi sekuensial.


Checkpoint disimpan setelah seluruh blok milik satu rank selesai dihitung.
Kemajuan di tengah perkalian sebuah blok tidak disimpan.


## 2. Topologi dan arsitektur


| Komponen | Implementasi |
|---|---|
| Koordinator | Rank 0: mengumpulkan blok hasil dan menyimpan hasil gabungan |
| Worker | Setiap rank menghitung satu blok baris dari matriks A |
| Communication layer | MPI melalui mpi4py (Microsoft MPI) |
| Shared storage | Folder `shared_storage/` untuk checkpoint dan hasil gabungan |
| Monitoring | `monitoring.py`: status checkpoint, CPU, RAM, dan waktu berjalan per rank |


Seluruh proses berjalan pada satu komputer. Shared storage berupa folder lokal,
bukan NFS atau HDFS, dan tidak ada konfigurasi multi-node yang diuji.


Alur kerja pada dua proses:


```text
Rank 0: baris [0:2048]     --\
                              +--> kumpulkan di rank 0 --> validasi --> hasil
Rank 1: baris [2048:4096]  --/
        |                         ^
        v                         |
shared_storage/checkpoints_4096_final/<identitas>/  (dimuat saat restart)
```


## 3. Lingkungan pengujian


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


Program final membatasi penggunaan BLAS menjadi satu thread per proses MPI
melalui threadpoolctl.


RAM tersedia pada saat pencatatan lingkungan bukan pengukuran penggunaan
memori selama benchmark. Rincian lingkungan yang telah direkam tersedia pada:


    results/lingkungan_pengujian_lengkap.txt


## 4. Dependensi dan instalasi


Program utama memerlukan:


- Python
- NumPy
- mpi4py
- threadpoolctl
- Microsoft MPI Runtime


Skrip analisis dan monitoring juga memerlukan Matplotlib dan psutil.
Skrip dokumentasi lingkungan lengkap menggunakan paket wmi.


Daftar versi paket Python pada virtual environment pengujian tersimpan dalam
`requirements.txt`.


Membuat virtual environment dan memasang paket:


```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```


Microsoft MPI Runtime perlu dipasang secara terpisah. Instalasi ulang pada
lingkungan baru belum diuji.


## 5. Berkas penting


| Berkas | Fungsi |
|---|---|
| parallel_checkpoint_4096_final.py | Program utama versi final |
| parallel_checkpoint_4096.py | Versi checkpoint sebelumnya |
| sequential_4096.py | Program referensi sekuensial |
| shared_storage.py | Pengelolaan direktori shared storage |
| monitoring.py | Modul monitoring per rank |
| uji_restart_4096.py | Uji restart terkontrol pada versi sebelumnya |
| siapkan_uji_checkpoint_rusak.py | Menyiapkan salinan khusus uji checkpoint rusak |
| uji_checkpoint_rusak_final.py | Skrip uji yang dihasilkan saat persiapan |
| benchmark_mpi_4096.py | Strong scaling awal |
| weak_scaling.py | Weak scaling menggunakan input sintetis, dengan monitoring |
| benchmark_tahapan.py | Pengukuran durasi tahapan |
| analisis_benchmark.py | Analisis strong scaling awal |
| analisis_weak_scaling.py | Analisis weak scaling awal |
| analisis_tahapan.py | Analisis durasi tahapan |
| buat_ringkasan_monitoring.py | Ringkasan weak scaling dan monitoring ke CSV |
| buat_grafik_monitoring.py | Grafik weak scaling dengan monitoring |
| rekam_lingkungan_lengkap.py | Dokumentasi lingkungan pengujian |


Skrip lama dan skrip pengujian dipertahankan sebagai pendukung. Jangan
menghapusnya hanya berdasarkan nama berkas.


## 6. Input dan referensi


Program utama memerlukan berkas berikut:


    data/matriks_A_4096.npy
    data/matriks_B_4096.npy
    results/C_sequential_4096.npy


Ketiga array harus berukuran 4096 × 4096 dan bertipe float64.


Referensi sekuensial harus berasal dari pasangan input A dan B yang sedang
digunakan. Program memeriksa bentuk, tipe data, dan nilai non-finite, tetapi
tidak membuktikan asal referensi.


Folder `data/` dan `shared_storage/` serta berkas `.npy` dan `.npz` tidak
disertakan di repository karena berukuran besar (diabaikan oleh `.gitignore`).
Input dan referensi pada proyek yang telah diuji sudah tersedia secara lokal.
Jangan membuat ulang input untuk sekadar memuat checkpoint.


## 7. Menjalankan program utama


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


    DIMUAT DARI SHARED STORAGE CHECKPOINT


Urutan pesan antar-rank dapat berbeda.


Program utama versi final telah diuji dengan dua proses. Jumlah proses harus
membagi 4096 secara habis. Terpenuhinya syarat pembagian tidak menjamin
konfigurasi tersebut cukup memori atau lebih cepat.


## 8. Lokasi hasil


Checkpoint program final:


    shared_storage/checkpoints_4096_final/<identitas_input>/


Hasil gabungan yang lolos validasi:


    shared_storage/results/C_parallel_checkpoint_4096_final.npy


Nama berkas checkpoint menunjukkan rentang baris. Pada dua proses:


    blok_000000_002048.npz
    blok_002048_004096.npz


Identitas pekerjaan dibentuk dari hash isi A dan B serta konfigurasi skema,
ukuran, dan tipe data. Jika input berubah, program menggunakan identitas
pekerjaan lain.


## 9. Restart manual


Setelah sebuah eksekusi berhenti:


1. Pastikan job MPI sebelumnya sudah berhenti.
2. Jangan mengubah input atau menghapus checkpoint.
3. Jalankan ulang perintah program utama.
4. Periksa status setiap rank dan hasil validasinya.


Gunakan jumlah proses yang sama untuk memakai kembali pembagian blok yang
telah disimpan. Program tidak menggabungkan atau memecah checkpoint lama agar
sesuai dengan perubahan jumlah proses.


Restart tetap dilakukan oleh pengguna. Tidak ada penggantian rank atau
pemulihan otomatis dalam job MPI yang sama.


## 10. Pengamanan checkpoint


Program final memeriksa:


- Versi skema checkpoint.
- Identitas input.
- Rentang baris.
- Bentuk dan tipe data blok.
- Nilai NaN atau infinity.
- Checksum isi blok.


Checkpoint ditulis ke berkas sementara, kemudian mengganti berkas akhir
setelah penulisan selesai.


Mekanisme ini bukan jaminan terhadap semua kegagalan listrik, kerusakan
perangkat penyimpanan, atau perubahan input saat program sedang berjalan.
Jangan menjalankan beberapa job program final secara bersamaan pada direktori
checkpoint yang sama.


## 11. Validasi hasil


Program membandingkan hasil dengan referensi sekuensial.


Kriteria kelulusan:


    selisih absolut maksimum < 1e-6


Pengujian versi final yang telah dilakukan menghasilkan:


    Selisih absolut maksimum: 0.000000000000000e+00
    Sesuai referensi: True


Jika validasi gagal, output hasil tidak diperbarui. Berkas hasil lama, jika
ada, tetap berada di lokasi sebelumnya. Periksa pesan eksekusi, bukan hanya
keberadaan berkas output.


## 12. Monitoring


Setiap rank mencetak ringkasan monitoring saat selesai:


    [MONITORING] rank=0 proses=2
    [MONITORING] status_checkpoint=TIDAK_DIGUNAKAN
    [MONITORING] cpu=...
    [MONITORING] ram=... GB / ... GB (...%)
    [MONITORING] waktu_berjalan=... detik


Catatan juga ditulis ke `results/monitoring_weak_scaling_p<N>.csv`.


Pembacaan CPU per rank adalah cuplikan sesaat dan dapat bernilai 0% atau
100%. Gunakan rata-rata pada `results/ringkasan_monitoring_sistem.csv`.


## 13. Weak scaling dan monitoring


Setiap proses mengerjakan 512 baris matriks A, dengan B berukuran
2048 × 2048. Ukuran A bertambah bersama jumlah proses.


Perintah:


```bat
mpiexec -n 1 python weak_scaling.py
mpiexec -n 2 python weak_scaling.py
mpiexec -n 4 python weak_scaling.py
mpiexec -n 8 python weak_scaling.py
python buat_ringkasan_monitoring.py
python buat_grafik_monitoring.py
```


Tutup berkas CSV di `results/` sebelum menjalankan ringkasan agar tidak
terjadi PermissionError.


Hasil (median dari tiga ulangan). Efisiensi dihitung sebagai T1 / Tp dari
median pipeline.


| Proses | Ukuran A | Median komputasi (s) | Median pipeline (s) | Efisiensi |
|---|---|---|---|---|
| 1 | 512 × 2048 | 0,1780 | 0,1816 | 100% |
| 2 | 1024 × 2048 | 0,1961 | 0,2250 | sekitar 81% |
| 4 | 2048 × 2048 | 0,4263 | 0,5268 | sekitar 34% |
| 8 | 4096 × 2048 | 0,6032 | 0,7874 | sekitar 23% |


Seluruh konfigurasi lolos validasi (selisih maksimum nol).


Ringkasan monitoring sistem:


| Proses | RAM rata-rata | RAM maksimum | CPU rata-rata | CPU maksimum |
|---|---|---|---|---|
| 1 | 79,2% | 85,2% | 31,6% | 63,0% |
| 2 | 86,3% | 89,6% | 26,4% | 41,8% |
| 4 | 89,2% | 92,6% | 72,5% | 100% |
| 8 | 89,6% | 92,2% | 82,7% | 100% |


Catatan analisis:


- Pada weak scaling ideal, waktu tetap. Di sini waktu naik seiring jumlah
  proses.
- Selisih waktu pipeline dan komputasi membesar (sekitar 0,004 s pada 1
  proses dan 0,184 s pada 8 proses). Ini menunjukkan biaya distribusi dan
  pengumpulan data.
- Waktu komputasi juga naik. Penyebab yang mungkin adalah persaingan sumber
  daya: RAM terpakai sekitar 86–92% dan CPU mencapai 100% pada 4 dan 8 proses.
- Komputer memiliki 4 core fisik dan 8 prosesor logis, sehingga 8 proses
  memakai thread logis. Hal ini kemungkinan ikut menurunkan efisiensi, tetapi
  kontribusinya belum diukur terpisah.


Grafik:


    results/grafik_weak_scaling_monitoring.png


Ringkasan CSV:


    results/ringkasan_weak_scaling_monitoring.csv
    results/ringkasan_monitoring_sistem.csv


## 14. Pengujian yang telah dilakukan


| Pengujian | Hasil |
|---|---|
| Versi final: menghitung dan menyimpan, dua proses | Lulus |
| Versi final: memuat checkpoint, dua proses | Lulus |
| Versi final: checkpoint tidak dapat dibaca pada salinan uji | Lulus |
| Versi sebelumnya: restart setelah Abort(99) | Lulus |
| Versi sebelumnya: simulasi kegagalan rank 1 lalu restart (2 Desember 2026) | Lulus |
| Strong scaling awal: 1, 2, 4, 8 proses | Selesai |
| Weak scaling sintetis dengan monitoring: 1, 2, 4, 8 proses | Selesai |
| Pengukuran tahapan: 1, 2, 4, 8 proses | Selesai |


Pada uji checkpoint rusak, rank 0 memuat checkpoint valid, sedangkan rank 1
menghitung ulang bloknya. Hasil gabungan memiliki selisih maksimum nol.


Uji tersebut menggunakan folder terpisah:


    checkpoints_4096_uji_rusak/


Output pengujiannya:


    results/C_uji_checkpoint_rusak_final.npy


Skrip persiapan uji menolak menimpa artefak pengujian yang sudah ada. Jangan
menghapus checkpoint utama untuk mengulang uji.


Uji simulasi kegagalan satu rank dilakukan dengan `uji_restart_4096.py`
(versi sebelumnya, bukan versi final) pada dua proses MPI. Perintahnya:


```bat
mpiexec -n 2 python -u uji_restart_4096.py --simulate-failure
mpiexec -n 2 python -u uji_restart_4096.py
```


Hasil pengujian pada 2 Desember 2026:


| Tahap | Rank 0 (baris 0:2048) | Rank 1 (baris 2048:4096) |
|---|---|---|
| Run dengan simulasi kegagalan | Dihitung dan disimpan (0,907 s) | Job dihentikan sebelum menghitung blok (abort code 99) |
| Restart | Dimuat dari checkpoint | Dihitung dan disimpan (1,148 s) |


Setelah restart, selisih absolut maksimum adalah nol dan hasil sesuai
referensi. Kedua berkas blok checkpoint ada setelah restart.


Uji ini memakai folder `checkpoints_4096_uji_restart/` dan menulis hasil ke
`results/C_parallel_checkpoint_4096.npy`. Pada dua proses yang berjalan
paralel, restart menghemat pekerjaan komputasi rank yang selamat, tetapi
waktu dinding tidak berubah banyak. Penghematan waktu hanya diharapkan pada
pekerjaan yang jauh lebih lama.


## 15. Batas bukti pengujian


- Uji simulasi kegagalan dan restart dilakukan pada `uji_restart_4096.py`
  (versi sebelumnya) dan belum diulang pada versi final.
- Pemeriksaan checksum pada arsip yang masih dapat dibaca belum diuji
  secara khusus.
- Kegagalan komputer fisik belum diuji.
- Konfigurasi 16 proses belum diuji.
- OpenMP belum diverifikasi.
- Seluruh pengujian berjalan pada satu komputer, bukan beberapa node.
- Weak scaling memakai input sintetis dan bukan pengukuran kinerja
  `parallel_checkpoint_4096_final.py`.


## 16. Hasil benchmark lainnya


Ringkasan dan grafik:


    results/ringkasan_strong_scaling_awal.csv
    results/grafik_strong_scaling_awal.png


    results/ringkasan_weak_scaling_awal.csv
    results/grafik_weak_scaling_awal.png


    results/ringkasan_tahapan_awal.csv
    results/grafik_tahapan_awal.png


Setiap konfigurasi benchmark menggunakan tiga ulangan. Validasi dilakukan
pada hasil ulangan terakhir.


Strong scaling awal, weak scaling, dan pengukuran tahapan adalah eksperimen
terpisah. Jangan mencampurkan waktunya menjadi satu seri benchmark.


Pada strong scaling awal dan eksperimen tahapan, empat proses memiliki median
pipeline terendah di antara konfigurasi yang diuji.


Durasi operasi kolektif bukan waktu transfer murni. Maksimum setiap tahap
dapat berasal dari rank berbeda sehingga tidak dijumlahkan sebagai waktu
pipeline.