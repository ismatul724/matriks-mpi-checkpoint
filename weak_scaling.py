import csv
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI
from threadpoolctl import threadpool_limits

from monitoring import catat_monitoring, tampilkan_status


ROWS_PER_RANK = 512
K = 2048
REPEATS = 3


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

waktu_mulai = time.time()
monitoring_csv = Path("results") / f"monitoring_weak_scaling_p{size}.csv"


def main():
    total_rows = ROWS_PER_RANK * size

    if rank == 0:
        print(
            f"=== WEAK SCALING: {size} PROSES ===",
            flush=True,
        )
        print(
            f"A=({total_rows}, {K}), B=({K}, {K})",
            flush=True,
        )
        print(
            f"Blok A per proses=({ROWS_PER_RANK}, {K})",
            flush=True,
        )

        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(43)

        A = rng_a.random((total_rows, K))
        B = rng_b.random((K, K))
        C = np.empty((total_rows, K), dtype=np.float64)
    else:
        A = None
        B = np.empty((K, K), dtype=np.float64)
        C = None

    A_local = np.empty(
        (ROWS_PER_RANK, K), dtype=np.float64
    )
    C_local = np.empty_like(A_local)
    records = []

    catat_monitoring(
        file_csv=monitoring_csv,
        jumlah_proses=size,
        rank=rank,
        status="MULAI",
        checkpoint_status="TIDAK_DIGUNAKAN",
        waktu_mulai=waktu_mulai,
        catatan=f"Ukuran total A=({total_rows}, {K})"
    )

    with threadpool_limits(limits=1, user_api="blas"):
        for trial in range(1, REPEATS + 1):
            comm.Barrier()
            t_pipeline = MPI.Wtime()

            comm.Scatter(A, A_local, root=0)
            comm.Bcast(B, root=0)

            t_compute = MPI.Wtime()
            np.matmul(A_local, B, out=C_local)
            compute_local = MPI.Wtime() - t_compute

            catat_monitoring(
                file_csv=monitoring_csv,
                jumlah_proses=size,
                rank=rank,
                status=f"SETELAH_KOMPUTASI_ULANGAN_{trial}",
                checkpoint_status="TIDAK_DIGUNAKAN",
                waktu_mulai=waktu_mulai,
                catatan=f"komputasi={compute_local:.6f} detik"
            )

            comm.Gather(C_local, C, root=0)
            pipeline_local = MPI.Wtime() - t_pipeline

            compute_max = comm.reduce(
                compute_local, op=MPI.MAX, root=0
            )
            pipeline_max = comm.reduce(
                pipeline_local, op=MPI.MAX, root=0
            )

            if rank == 0:
                records.append({
                    "processes": size,
                    "rows_total": total_rows,
                    "rows_per_process": ROWS_PER_RANK,
                    "k": K,
                    "blas_threads": 1,
                    "trial": trial,
                    "compute_max_s": compute_max,
                    "pipeline_max_s": pipeline_max,
                })
                print(
                    f"Ulangan {trial}: "
                    f"komputasi maks={compute_max:.6f} s, "
                    f"pipeline maks={pipeline_max:.6f} s",
                    flush=True,
                )

        if rank == 0:
            print(
                "Memvalidasi hasil terakhir per blok...",
                flush=True,
            )

            max_diff = 0.0
            valid = True

            for start in range(0, total_rows, 128):
                end = min(start + 128, total_rows)
                reference = A[start:end] @ B
                block = C[start:end]

                if not (
                    np.isfinite(reference).all()
                    and np.isfinite(block).all()
                ):
                    valid = False
                    max_diff = float("inf")
                    break

                difference = float(
                    np.max(np.abs(block - reference))
                )
                max_diff = max(max_diff, difference)

            valid = bool(valid and max_diff < 1e-6)

            output_dir = Path("results")
            output_dir.mkdir(exist_ok=True)
            path = output_dir / f"weak_scaling_p{size}.csv"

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

            median = np.median([
                row["pipeline_max_s"] for row in records
            ])

            print(
                f"Selisih maksimum: {max_diff:.15e}",
                flush=True,
            )
            print(
                f"Sesuai referensi: {valid}",
                flush=True,
            )
            print(
                f"Median pipeline: {median:.6f} s",
                flush=True,
            )
            print(f"CSV disimpan: {path}", flush=True)

    catat_monitoring(
        file_csv=monitoring_csv,
        jumlah_proses=size,
        rank=rank,
        status="SELESAI",
        checkpoint_status="TIDAK_DIGUNAKAN",
        waktu_mulai=waktu_mulai,
        catatan="Weak scaling selesai"
    )

    tampilkan_status(
        rank=rank,
        jumlah_proses=size,
        checkpoint_status="TIDAK_DIGUNAKAN",
        waktu_mulai=waktu_mulai
    )


try:
    main()
except Exception as exc:
    print(f"[Rank {rank}] ERROR: {exc}", flush=True)
    comm.Abort(1)