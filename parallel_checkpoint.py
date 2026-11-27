import hashlib
from pathlib import Path

import numpy as np
from mpi4py import MPI
from threadpoolctl import threadpool_limits

from checkpoint import simpan_checkpoint, muat_checkpoint

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

PROYEK = Path(__file__).resolve().parent
DATA = PROYEK / "data"
HASIL = PROYEK / "results"

N = 512

A = None
B = None
referensi = None
identitas = None
error_input = None


def hash_berkas(lokasi):
    checksum = hashlib.sha256()

    with lokasi.open("rb") as berkas:
        for bagian in iter(lambda: berkas.read(1024 * 1024), b""):
            checksum.update(bagian)

    return checksum.hexdigest()


if rank == 0:
    try:
        file_A = DATA / "matriks_A_512.npy"
        file_B = DATA / "matriks_B_512.npy"

        A = np.load(file_A, allow_pickle=False)
        B = np.load(file_B, allow_pickle=False)
        referensi = np.load(
            HASIL / "C_sequential_512.npy",
            allow_pickle=False
        )

        for nama, matriks in [
            ("A", A),
            ("B", B),
            ("referensi", referensi)
        ]:
            if matriks.shape != (N, N):
                raise ValueError(f"Ukuran {nama} tidak sesuai.")

            if matriks.dtype != np.float64:
                raise ValueError(f"Tipe data {nama} harus float64.")

        if size > N:
            raise ValueError("Jumlah proses melebihi jumlah baris.")

        A = np.ascontiguousarray(A)
        B = np.ascontiguousarray(B)

        identitas = (
            f"matmul-float64-v1:"
            f"{hash_berkas(file_A)}:"
            f"{hash_berkas(file_B)}"
        )

    except Exception as error:
        error_input = str(error)

error_input = comm.bcast(error_input, root=0)

if error_input is not None:
    if rank == 0:
        print("Gagal menyiapkan input:", error_input)
    raise SystemExit(1)

identitas = comm.bcast(identitas, root=0)

id_folder = hashlib.sha256(identitas.encode("utf-8")).hexdigest()
folder_checkpoint = PROYEK / "checkpoints" / id_folder

baris_per_rank = [
    N // size + (1 if i < N % size else 0)
    for i in range(size)
]

counts = [jumlah * N for jumlah in baris_per_rank]

displacements = [0]
for jumlah in counts[:-1]:
    displacements.append(displacements[-1] + jumlah)

awal = sum(baris_per_rank[:rank])
akhir = awal + baris_per_rank[rank]

if rank != 0:
    B = np.empty((N, N), dtype=np.float64)

A_lokal = np.empty(
    (baris_per_rank[rank], N),
    dtype=np.float64
)

comm.Bcast(B, root=0)

buffer_A = (
    [A, counts, displacements, MPI.DOUBLE]
    if rank == 0 else None
)

comm.Scatterv(buffer_A, A_lokal, root=0)

error_lokal = None
status = None
C_lokal = None

try:
    C_lokal = muat_checkpoint(
        folder_checkpoint,
        identitas,
        awal,
        akhir,
        N
    )

    if C_lokal is None:
        with threadpool_limits(limits=1, user_api="blas"):
            C_lokal = A_lokal @ B

        simpan_checkpoint(
            folder_checkpoint,
            identitas,
            awal,
            akhir,
            C_lokal
        )
        status = "DIHITUNG DAN DISIMPAN"
    else:
        status = "DIMUAT DARI CHECKPOINT"

except Exception as error:
    error_lokal = f"Rank {rank}: {error}"

daftar_error = comm.allgather(error_lokal)

if any(pesan is not None for pesan in daftar_error):
    if rank == 0:
        for pesan in daftar_error:
            if pesan is not None:
                print(pesan)
    raise SystemExit(1)

C = np.empty((N, N), dtype=np.float64) if rank == 0 else None

buffer_C = (
    [C, counts, displacements, MPI.DOUBLE]
    if rank == 0 else None
)

comm.Gatherv(C_lokal, buffer_C, root=0)

status_semua = comm.gather(
    (rank, awal, akhir, status),
    root=0
)

if rank == 0:
    valid = np.allclose(C, referensi, rtol=1e-10, atol=1e-8)
    selisih = np.max(np.abs(C - referensi))

    print("=== MPI DENGAN CHECKPOINT ===")
    print("Jumlah proses:", size)

    for nomor, mulai, selesai, keterangan in status_semua:
        print(
            f"Rank {nomor}, baris [{mulai}:{selesai}): "
            f"{keterangan}"
        )

    print(f"\nSelisih absolut maksimum: {selisih:.12e}")
    print("Sesuai referensi:", valid)

    if not valid:
        raise AssertionError("Hasil tidak sesuai referensi.")

    HASIL.mkdir(exist_ok=True)
    np.save(
        HASIL / f"C_checkpoint_512_p{size}.npy",
        C,
        allow_pickle=False
    )

    print("Hasil gabungan berhasil disimpan.")