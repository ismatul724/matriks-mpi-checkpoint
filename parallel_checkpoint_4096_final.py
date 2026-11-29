import hashlib
import os
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from mpi4py import MPI
from threadpoolctl import threadpool_limits

from shared_storage import (
    SHARED_STORAGE_DIR,
    path_shared,
    siapkan_shared_storage,
)


N = 4096
SCHEMA = 1
TOLERANCE = 1e-6


BASE = Path(__file__).resolve().parent
A_PATH = BASE / "data" / "matriks_A_4096.npy"
B_PATH = BASE / "data" / "matriks_B_4096.npy"
REF_PATH = BASE / "results" / "C_sequential_4096.npy"


siapkan_shared_storage()

CKPT_DIR = SHARED_STORAGE_DIR / "checkpoints_4096_final"
C_OUT = SHARED_STORAGE_DIR / "results" / "C_parallel_checkpoint_4096_final.npy"


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def block_hash(block):
    block = np.ascontiguousarray(block)
    return hashlib.sha256(memoryview(block).cast("B")).hexdigest()


def check_array(array, shape, label):
    if array.shape != shape:
        raise ValueError(f"{label}: bentuk {array.shape}, perlu {shape}")
    if array.dtype != np.dtype("float64"):
        raise ValueError(f"{label}: tipe data harus float64")

    for start in range(0, shape[0], 128):
        if not np.isfinite(array[start:start + 128]).all():
            raise ValueError(f"{label}: ditemukan NaN atau infinity")


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(path.parent),
    )

    try:
        with os.fdopen(fd, "wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_checkpoint(path, identity, start, end):
    with np.load(path, allow_pickle=False) as data:
        if int(data["schema"].item()) != SCHEMA:
            raise ValueError("Versi checkpoint tidak cocok")

        if str(data["identity"].item()) != identity:
            raise ValueError("Identitas input tidak cocok")

        if (
            int(data["row_start"].item()) != start
            or int(data["row_end"].item()) != end
        ):
            raise ValueError("Rentang baris tidak cocok")

        block = np.ascontiguousarray(data["C_block"])
        check_array(block, (end - start, N), "Checkpoint")

        if str(data["checksum"].item()) != block_hash(block):
            raise ValueError("Checksum blok tidak cocok")

    return block


def save_checkpoint(path, block, identity, start, end):
    checksum = block_hash(block)

    def writer(f):
        np.savez(
            f,
            schema=SCHEMA,
            identity=identity,
            row_start=start,
            row_end=end,
            checksum=checksum,
            C_block=block,
        )

    atomic_write(path, writer)


def main():
    if N % size != 0:
        raise ValueError(
            f"Ukuran {N} harus habis dibagi {size} proses"
        )

    rows = N // size
    start = rank * rows
    end = start + rows

    identity = None

    if rank == 0:
        print(
            f"=== MPI CHECKPOINT FINAL: {N}x{N}, "
            f"{size} PROSES ===",
            flush=True,
        )
        print("Memeriksa input dan referensi...", flush=True)

        for path in (A_PATH, B_PATH, REF_PATH):
            if not path.is_file():
                raise FileNotFoundError(f"Berkas tidak ditemukan: {path}")

        for label, path in (("A", A_PATH), ("B", B_PATH)):
            array = np.load(
                path, mmap_mode="r", allow_pickle=False
            )
            check_array(array, (N, N), label)
            del array

        reference = np.load(
            REF_PATH, mmap_mode="r", allow_pickle=False
        )
        check_array(reference, (N, N), "Referensi")
        del reference

        identity = hashlib.sha256(
            (
                f"schema={SCHEMA};N={N};dtype=float64;"
                + file_hash(A_PATH)
                + file_hash(B_PATH)
            ).encode("utf-8")
        ).hexdigest()

        print(f"Identitas pekerjaan: {identity[:16]}...", flush=True)
        print(f"Shared storage: {SHARED_STORAGE_DIR.resolve()}", flush=True)

    identity = comm.bcast(identity, root=0)

    folder = CKPT_DIR / identity
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / f"blok_{start:06d}_{end:06d}.npz"

    block = None

    if checkpoint.exists():
        try:
            block = load_checkpoint(
                checkpoint, identity, start, end
            )
            status = "DIMUAT DARI SHARED STORAGE CHECKPOINT"
        except (
            OSError, ValueError, KeyError, EOFError
        ) as exc:
            print(
                f"Rank {rank}: checkpoint tidak dapat digunakan "
                f"({exc}); blok akan dihitung ulang.",
                flush=True,
            )
        except Exception as exc:
            import zipfile

            if not isinstance(exc, zipfile.BadZipFile):
                raise

            print(
                f"Rank {rank}: arsip checkpoint rusak "
                f"({exc}); blok akan dihitung ulang.",
                flush=True,
            )

    if block is None:
        A = np.load(A_PATH, mmap_mode="r", allow_pickle=False)
        B = np.load(B_PATH, mmap_mode="r", allow_pickle=False)

        with threadpool_limits(limits=1, user_api="blas"):
            t0 = time.perf_counter()
            block = np.ascontiguousarray(A[start:end] @ B)
            elapsed = time.perf_counter() - t0

        del A, B

        check_array(block, (rows, N), "Hasil komputasi")
        save_checkpoint(checkpoint, block, identity, start, end)

        status = (
            f"DIHITUNG DAN DISIMPAN KE SHARED STORAGE "
            f"(komputasi {elapsed:.6f} s)"
        )

    print(
        f"Rank {rank}, baris [{start}:{end}): {status}",
        flush=True,
    )

    C = np.empty((N, N), dtype=np.float64) if rank == 0 else None
    comm.Gather(block, C, root=0)

    valid = None

    if rank == 0:
        print("Memvalidasi hasil gabungan...", flush=True)
        reference = np.load(
            REF_PATH, mmap_mode="r", allow_pickle=False
        )

        max_diff = 0.0

        for offset in range(0, N, 128):
            part = C[offset:offset + 128]
            ref_part = reference[offset:offset + 128]

            if not np.isfinite(part).all():
                raise ValueError("Hasil gabungan mengandung NaN/infinity")

            difference = float(np.max(np.abs(part - ref_part)))
            max_diff = max(max_diff, difference)

        del reference
        valid = bool(max_diff < TOLERANCE)

        print(
            f"Selisih absolut maksimum: {max_diff:.15e}",
            flush=True,
        )
        print(f"Sesuai referensi: {valid}", flush=True)

        if valid:
            atomic_write(
                C_OUT,
                lambda f: np.save(f, C, allow_pickle=False),
            )
            print(f"Hasil disimpan ke shared storage: {C_OUT}", flush=True)
        else:
            print(
                "Hasil tidak disimpan karena validasi gagal. "
                "Jika ada output lama, berkas tersebut tidak diperbarui.",
                flush=True,
            )

    valid = comm.bcast(valid, root=0)
    return 0 if valid else 2


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception:
        print(f"\n[Rank {rank}] KESALAHAN FATAL:", flush=True)
        traceback.print_exc()
        comm.Abort(1)
        raise
    else:
        raise SystemExit(exit_code)