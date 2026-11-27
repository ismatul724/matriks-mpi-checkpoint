import os
import time

import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info

N = 4096
A_PATH = os.path.join("data", "matriks_A_4096.npy")
B_PATH = os.path.join("data", "matriks_B_4096.npy")
C_PATH = os.path.join("results", "C_sequential_4096.npy")

print(f"=== SEKUENSIAL {N}x{N}, 1 THREAD BLAS ===", flush=True)

print("Membaca matriks A dan B yang sudah ada...", flush=True)
A = np.load(A_PATH, allow_pickle=False)
B = np.load(B_PATH, allow_pickle=False)

if A.shape != (N, N) or B.shape != (N, N):
    raise ValueError(
        f"Ukuran input harus {(N, N)}; "
        f"didapat A={A.shape}, B={B.shape}"
    )

os.makedirs("results", exist_ok=True)

with threadpool_limits(limits=1, user_api="blas"):
    for info in threadpool_info():
        if info.get("user_api") == "blas":
            print(
                f"BLAS: {info['internal_api']}, "
                f"thread aktif: {info['num_threads']}",
                flush=True,
            )

    print("Menghitung C = A @ B...", flush=True)
    t_start = time.perf_counter()
    C = A @ B
    t_elapsed = time.perf_counter() - t_start

np.save(C_PATH, C)

print(f"Ukuran matriks: {N}x{N}", flush=True)
print(f"Tipe data: A={A.dtype}, B={B.dtype}", flush=True)
print(f"Waktu perkalian sekuensial: {t_elapsed:.6f} s", flush=True)
print(f"Referensi C disimpan: {C_PATH}", flush=True)
print("B tidak diubah; checkpoint lama tetap disimpan.", flush=True)