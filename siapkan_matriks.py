"""
Persiapan Matriks Input 512×512

Membuat dua matriks float64 berukuran 512×512 dengan nilai acak
yang digunakan sebagai input komputasi paralel MPI skala kecil.

Cara menjalankan:
    python3 siapkan_matriks.py
"""

from pathlib import Path
import numpy as np

FOLDER_PROYEK = Path(__file__).resolve().parent
FOLDER_DATA = FOLDER_PROYEK / "data"
FOLDER_DATA.mkdir(exist_ok=True)

OUTPUT_A = FOLDER_DATA / "matriks_A_512.npy"
OUTPUT_B = FOLDER_DATA / "matriks_B_512.npy"

UKURAN = 512
SEED_A = 42
SEED_B = 7

rng = np.random.default_rng(SEED_A)
matriks_A = rng.random((UKURAN, UKURAN), dtype=np.float64)
np.save(OUTPUT_A, matriks_A, allow_pickle=False)

rng = np.random.default_rng(SEED_B)
matriks_B = rng.random((UKURAN, UKURAN), dtype=np.float64)
np.save(OUTPUT_B, matriks_B, allow_pickle=False)

print("=== PERSIAPAN MATRIKS 512x512 BERHASIL ===")
print(f"Ukuran matriks (baris, kolom) : {matriks_A.shape}")
print(f"Tipe data                     : {matriks_A.dtype}")
print(f"Nilai minimum A               : {matriks_A.min():.6f}")
print(f"Nilai maksimum A              : {matriks_A.max():.6f}")
print(f"Ukuran data matriks A         : {matriks_A.nbytes / (1024**2):.2f} MiB")
print(f"Matriks A disimpan            : {OUTPUT_A.name}")
print(f"Matriks B disimpan            : {OUTPUT_B.name}")
