import csv
from pathlib import Path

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
        raise ValueError("Ukuran matriks harus habis dibagi jumlah proses")

    rows = N // size

    if rank == 0:
        print(
            f"=== BENCHMARK TAHAPAN {N}x{N}, "
            f"{size} PROSES ===",
            flush=True,
        )
        print("Membaca input...", flush=True)

        A = np.load("data/matriks_A_4096.npy", allow_pickle=False)
        B = np.load("data/matriks_B_4096.npy", allow_pickle=False)

        for name, matrix in (("A", A), ("B", B)):
            if matrix.shape != (N, N):
                raise ValueError(f"Ukuran {name} tidak sesuai")
            if matrix.dtype != np.float64:
                raise ValueError(f"{name} harus float64")

        A = np.ascontiguousarray(A)
        B = np.ascontiguousarray(B)
        C = np.empty((N, N), dtype=np.float64)
    else:
        A = None
        B = np.empty((N, N), dtype=np.float64)
        C = None

    A_local = np.empty((rows, N), dtype=np.float64)
    C_local = np.empty_like(A_local)
    records = []

    with threadpool_limits(limits=1, user_api="blas"):
        for trial in range(1, REPEATS + 1):
            comm.Barrier()
            t0 = MPI.Wtime()

            comm.Scatter(A, A_local, root=0)
            t1 = MPI.Wtime()

            comm.Bcast(B, root=0)
            t2 = MPI.Wtime()

            np.matmul(A_local, B, out=C_local)
            t3 = MPI.Wtime()

            comm.Gather(C_local, C, root=0)
            t4 = MPI.Wtime()

            local_times = np.array([
                t1 - t0,
                t2 - t1,
                t3 - t2,
                t4 - t3,
                t4 - t0,
            ], dtype=np.float64)

            max_times = (
                np.empty_like(local_times) if rank == 0 else None
            )
            comm.Reduce(
                local_times, max_times, op=MPI.MAX, root=0
            )

            if rank == 0:
                record = {
                    "processes": size,
                    "n": N,
                    "blas_threads": 1,
                    "trial": trial,
                    "scatter_max_s": float(max_times[0]),
                    "bcast_max_s": float(max_times[1]),
                    "compute_max_s": float(max_times[2]),
                    "gather_max_s": float(max_times[3]),
                    "pipeline_max_s": float(max_times[4]),
                }
                records.append(record)

                print(
                    f"Ulangan {trial}:\n"
                    f"  Scatter A : {max_times[0]:.6f} s\n"
                    f"  Bcast B   : {max_times[1]:.6f} s\n"
                    f"  Komputasi : {max_times[2]:.6f} s\n"
                    f"  Gather C  : {max_times[3]:.6f} s\n"
                    f"  Pipeline  : {max_times[4]:.6f} s",
                    flush=True,
                )

    if rank == 0:
        print("Memvalidasi hasil terakhir...", flush=True)
        reference = np.load(
            "results/C_sequential_4096.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        if reference.shape != C.shape:
            raise ValueError("Ukuran referensi tidak sesuai")

        max_diff = 0.0
        valid = True

        for start in range(0, N, 128):
            end = min(start + 128, N)
            block = C[start:end]
            ref_block = reference[start:end]

            if not (
                np.isfinite(block).all()
                and np.isfinite(ref_block).all()
            ):
                valid = False
                max_diff = float("inf")
                break

            difference = float(
                np.max(np.abs(block - ref_block))
            )
            max_diff = max(max_diff, difference)

        valid = bool(valid and max_diff < 1e-6)

        output_dir = Path("results")
        output_dir.mkdir(exist_ok=True)
        path = output_dir / f"benchmark_tahapan_p{size}.csv"

        for record in records:
            record["max_abs_diff_last_trial"] = max_diff
            record["last_trial_valid"] = valid

        with path.open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(records[0])
            )
            writer.writeheader()
            writer.writerows(records)

        print(f"Selisih maksimum: {max_diff:.15e}", flush=True)
        print(f"Sesuai referensi: {valid}", flush=True)
        print(f"CSV disimpan: {path}", flush=True)


try:
    main()
except Exception as exc:
    print(f"[Rank {rank}] ERROR: {exc}", flush=True)
    comm.Abort(1)