"""
Persiapan Matriks Input 4096×4096

Membuat dua matriks float64 berukuran 4096×4096 dengan nilai acak
yang digunakan sebagai input komputasi paralel MPI.

Cara menjalankan:
    python3 preprocess_4096.py
"""

import numpy as np
import os

N = 4096
SEED_A = 42
SEED_B = 7

A_OUT = os.path.join("data", "matriks_A_4096.npy")
B_OUT = os.path.join("data", "matriks_B_4096.npy")

os.makedirs("data", exist_ok=True)

rng = np.random.default_rng(SEED_A)
A = rng.random((N, N), dtype=np.float64)
np.save(A_OUT, A)
print(f"Matriks A {A.shape} disimpan: {A_OUT}")
print(f"  dtype : {A.dtype}")
print(f"  min   : {A.min():.6f}")
print(f"  max   : {A.max():.6f}")
print(f"  size  : {A.nbytes / (1024**2):.1f} MiB")

rng = np.random.default_rng(SEED_B)
B = rng.random((N, N), dtype=np.float64)
np.save(B_OUT, B)
print(f"\nMatriks B {B.shape} disimpan: {B_OUT}")
print(f"  dtype : {B.dtype}")
print(f"  min   : {B.min():.6f}")
print(f"  max   : {B.max():.6f}")
print(f"  size  : {B.nbytes / (1024**2):.1f} MiB")

print("\n=== PERSIAPAN MATRIKS 4096x4096 SELESAI ===")
