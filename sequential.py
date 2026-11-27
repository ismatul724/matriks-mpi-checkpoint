from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

FOLDER_PROYEK = Path(__file__).resolve().parent
FOLDER_DATA = FOLDER_PROYEK / "data"
FOLDER_HASIL = FOLDER_PROYEK / "results"
FOLDER_HASIL.mkdir(exist_ok=True)

A = np.load(
    FOLDER_DATA / "matriks_A_512.npy",
    allow_pickle=False
)

if A.shape != (512, 512):
    raise ValueError(f"Ukuran matriks A tidak sesuai: {A.shape}")

rng = np.random.default_rng(seed=42)
B = rng.random((512, 512))

np.save(
    FOLDER_DATA / "matriks_B_512.npy",
    B,
    allow_pickle=False
)

with threadpool_limits(limits=1, user_api="blas"):
    mulai = perf_counter()
    C = A @ B
    waktu = perf_counter() - mulai

if not np.isfinite(C).all():
    raise ValueError("Hasil mengandung nilai NaN atau infinity.")

np.save(
    FOLDER_HASIL / "C_sequential_512.npy",
    C,
    allow_pickle=False
)

print("=== PERKALIAN SATU PROSES ===")
print("Ukuran matriks A :", A.shape)
print("Ukuran matriks B :", B.shape)
print("Ukuran hasil C   :", C.shape)
print("Tipe data hasil  :", C.dtype)
print(f"Waktu perkalian  : {waktu:.6f} detik")

print("\nCuplikan hasil C, 3 baris dan 3 kolom pertama:")
print(C[:3, :3])

print("\nMatriks B disimpan di data/matriks_B_512.npy")
print("Hasil C disimpan di results/C_sequential_512.npy")