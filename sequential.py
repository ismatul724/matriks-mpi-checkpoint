"""
Komputasi Sekuensial Matriks 512×512 (Baseline)

Menghitung C = A @ B secara sekuensial (1 proses, 1 thread BLAS)
sebagai referensi perbandingan dengan hasil paralel MPI.

Cara menjalankan:
    python3 sequential.py
"""

from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

FOLDER_PROYEK = Path(__file__).resolve().parent
FOLDER_DATA   = FOLDER_PROYEK / "data"
FOLDER_HASIL  = FOLDER_PROYEK / "results"
FOLDER_HASIL.mkdir(exist_ok=True)

A = np.load(FOLDER_DATA / "matriks_A_512.npy", allow_pickle=False)
B = np.load(FOLDER_DATA / "matriks_B_512.npy", allow_pickle=False)

for nama, matriks in [("A", A), ("B", B)]:
    if matriks.shape != (512, 512):
        raise ValueError(f"Ukuran matriks {nama} tidak sesuai: {matriks.shape}")
    if matriks.dtype != np.float64:
        raise ValueError(f"Tipe data matriks {nama} harus float64")

with threadpool_limits(limits=1, user_api="blas"):
    mulai = perf_counter()
    C = A @ B
    waktu = perf_counter() - mulai

if not np.isfinite(C).all():
    raise ValueError("Hasil mengandung nilai NaN atau infinity.")

np.save(FOLDER_HASIL / "C_sequential_512.npy", C, allow_pickle=False)

print("=== KOMPUTASI SEKUENSIAL 512×512 ===")
print(f"Ukuran matriks A : {A.shape}")
print(f"Ukuran matriks B : {B.shape}")
print(f"Ukuran hasil C   : {C.shape}")
print(f"Tipe data        : {C.dtype}")
print(f"Waktu komputasi  : {waktu:.6f} detik")
print(f"Hasil disimpan   : results/C_sequential_512.npy")
