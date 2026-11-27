import csv
import os

import numpy as np
from mpi4py import MPI
from threadpoolctl import threadpool_limits

N = 4096
REPEATS = 3

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def main():
    if N % size != 0:
        raise ValueError(f"{N} harus habis dibagi jumlah proses {size}")

    rows = N // size

    if rank == 0:
        print(
            f"=== BENCHMARK {N}x{N}, {size} PROSES, "
            f"{REPEATS} ULANGAN ===",
            flush=True,
        )
        print("Membaca input...", flush=True)

        A = np.load("data/matriks_A_4096.npy", allow_pickle=False)
        B = np.load("data/matriks_B_4096.npy", allow_pickle=False)

        for name, matrix in (("A", A), ("B", B)):
            if matrix.shape != (N, N):
                raise ValueError(f"Shape {name} salah: {matrix.shape}")
            if matrix.dtype != np.float64:
                raise ValueError(f"{name} harus bertipe float64")

        A = np.ascontiguousarray(A)
        B = np.ascontiguousarray(B)
        C = np.empty((N, N), dtype=np.float64)
    else:
        A = None
        B = np.empty((N, N), dtype=np.float64)
        C = None

    A_local = np.empty((rows, N), dtype=np.float64)
    C_local = np.empty((rows, N), dtype=np.float64)
    records = []

    with threadpool_limits(limits=1, user_api="blas"):
        for trial in range(1, REPEATS + 1):
            if rank == 0:
                print(f"Mulai ulangan {trial}...", flush=True)

            comm.Barrier()
            t_total = MPI.Wtime()

            comm.Scatter(A, A_local, root=0)
            comm.Bcast(B, root=0)

            t_compute = MPI.Wtime()
            np.matmul(A_local, B, out=C_local)
            compute_local = MPI.Wtime() - t_compute

            comm.Gather(C_local, C, root=0)
            total_local = MPI.Wtime() - t_total

            compute_max = comm.reduce(
                compute_local, op=MPI.MAX, root=0
            )
            total_max = comm.reduce(
                total_local, op=MPI.MAX, root=0
            )

            if rank == 0:
                records.append({
                    "n": N,
                    "processes": size,
                    "blas_threads": 1,
                    "trial": trial,
                    "compute_max_s": compute_max,
                    "pipeline_max_s": total_max,
                })
                print(
                    f"Ulangan {trial}: "
                    f"komputasi maks={compute_max:.6f} s, "
                    f"pipeline maks={total_max:.6f} s",
                    flush=True,
                )

    if rank == 0:
        print("Memvalidasi hasil terakhir...", flush=True)
        ref = np.load(
            "results/C_sequential_4096.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        if ref.shape != C.shape:
            raise ValueError("Ukuran referensi tidak cocok")

        max_diff = 0.0
        for start in range(0, N, 128):
            end = min(start + 128, N)
            diff = np.max(np.abs(C[start:end] - ref[start:end]))
            max_diff = max(max_diff, float(diff))

        valid = bool(np.isfinite(C).all() and max_diff < 1e-6)

        os.makedirs("results", exist_ok=True)
        path = f"results/benchmark_mpi_4096_p{size}.csv"

        for record in records:
            record["max_abs_diff"] = max_diff
            record["valid"] = valid

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

        median = np.median([r["pipeline_max_s"] for r in records])
        print(f"Selisih maksimum: {max_diff:.15e}", flush=True)
        print(f"Sesuai referensi: {valid}", flush=True)
        print(f"Median waktu pipeline: {median:.6f} s", flush=True)
        print(f"CSV disimpan: {path}", flush=True)


try:
    main()
except Exception as exc:
    print(f"[Rank {rank}] ERROR: {exc}", flush=True)
    comm.Abort(1)