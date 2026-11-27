import sys
from mpi4py import MPI
import numpy as np
import os
import hashlib
import time

N = 4096
A_PATH = os.path.join("data", "matriks_A_4096.npy")
B_PATH = os.path.join("data", "matriks_B_4096.npy")
REF_PATH = os.path.join("results", "C_sequential_4096.npy")
C_OUT = os.path.join("results", "C_parallel_checkpoint_4096.npy")
CKPT_DIR = "checkpoints_4096_uji_restart"

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

simulate_failure = "--simulate-failure" in sys.argv

if size != 2:
    if rank == 0:
        print("Uji ini harus memakai tepat 2 proses.", flush=True)
    comm.Abort(2)

assert N % size == 0, f"Ukuran {N} harus habis dibagi jumlah proses ({size})"
rows_per_rank = N // size
row_start = rank * rows_per_rank
row_end = row_start + rows_per_rank


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


identity = hashlib.sha256(
    (file_hash(A_PATH) + file_hash(B_PATH) + str(N)).encode()
).hexdigest()

ckpt_subdir = os.path.join(CKPT_DIR, identity)
os.makedirs(ckpt_subdir, exist_ok=True)
ckpt_file = os.path.join(ckpt_subdir, f"blok_{row_start:06d}_{row_end:06d}.npz")

if rank == 0:
    print(f"=== MPI CHECKPOINT {N}x{N}, {size} PROSES ===")

A_full = np.load(A_PATH)
B = np.load(B_PATH)

if simulate_failure and rank == 1:
    print(
        "[Rank 1] Menunggu rank 0 menyimpan checkpoint...",
        flush=True,
    )
    comm.recv(source=0, tag=99)
    print(
        "[Rank 1] SIMULASI: menghentikan job sebelum menghitung blok.",
        flush=True,
    )
    comm.Abort(99)

if os.path.exists(ckpt_file):
    data = np.load(ckpt_file)
    C_block = data["C_block"]
    assert data["identity"] == identity, "Identitas checkpoint tidak cocok"
    assert C_block.shape == (rows_per_rank, N), "Ukuran blok tidak cocok"
    status = "DIMUAT DARI CHECKPOINT"
else:
    t0 = time.perf_counter()
    C_block = A_full[row_start:row_end, :] @ B
    t_elapsed = time.perf_counter() - t0
    np.savez(ckpt_file, C_block=C_block, identity=identity,
             row_start=row_start, row_end=row_end)
    status = f"DIHITUNG DAN DISIMPAN ({t_elapsed:.6f} s)"

print(
    f"Rank {rank}, baris [{row_start}:{row_end}): {status}",
    flush=True,
)

if simulate_failure and rank == 0:
    print(
        "[Rank 0] Checkpoint siap; mengirim sinyal ke rank 1.",
        flush=True,
    )
    comm.send(True, dest=1, tag=99)

gathered = comm.gather(C_block, root=0)

if rank == 0:
    C = np.vstack(gathered)
    np.save(C_OUT, C)

    ref = np.load(REF_PATH)
    max_diff = np.max(np.abs(C - ref))
    print(f"\nSelisih absolut maksimum: {max_diff:.15e}")
    print(f"Sesuai referensi: {bool(max_diff < 1e-6)}")
    print(f"Hasil gabungan disimpan: {C_OUT}")