from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

print(f"[Rank {rank}] Mulai, total {size} proses", flush=True)

if rank == 0:
    try:
        print("[Rank 0] Membaca matriks A...", flush=True)
        A = np.load("data/matriks_A_4096.npy")
        print(
            f"[Rank 0] A selesai: shape={A.shape}, dtype={A.dtype}",
            flush=True,
        )

        print("[Rank 0] Membaca matriks B...", flush=True)
        B = np.load("data/matriks_B_4096.npy")
        print(
            f"[Rank 0] B selesai: shape={B.shape}, dtype={B.dtype}",
            flush=True,
        )
    except Exception as exc:
        print(f"[Rank 0] GAGAL membaca matriks: {exc}", flush=True)
        comm.Abort(1)
else:
    A = None
    B = None

print(f"[Rank {rank}] Masuk broadcast A...", flush=True)
A = comm.bcast(A, root=0)
print(f"[Rank {rank}] Broadcast A selesai", flush=True)

print(f"[Rank {rank}] Masuk broadcast B...", flush=True)
B = comm.bcast(B, root=0)
print(f"[Rank {rank}] Broadcast B selesai", flush=True)

print(
    f"[Rank {rank}] TES SELESAI: A={A.shape}, B={B.shape}",
    flush=True,
)