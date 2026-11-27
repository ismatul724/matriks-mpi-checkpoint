from pathlib import Path

import numpy as np
from mpi4py import MPI
from threadpoolctl import threadpool_limits

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

FOLDER_PROYEK = Path(__file__).resolve().parent
FOLDER_DATA = FOLDER_PROYEK / "data"
FOLDER_HASIL = FOLDER_PROYEK / "results"

N = 512

if size > N:
    if rank == 0:
        print("Jumlah proses tidak boleh melebihi jumlah baris.")
    raise SystemExit(1)

A = None
B = None
referensi = None
error_input = None

if rank == 0:
    try:
        A = np.load(
            FOLDER_DATA / "matriks_A_512.npy",
            allow_pickle=False
        )
        B = np.load(
            FOLDER_DATA / "matriks_B_512.npy",
            allow_pickle=False
        )
        referensi = np.load(
            FOLDER_HASIL / "C_sequential_512.npy",
            allow_pickle=False
        )

        for nama, matriks in [
            ("A", A),
            ("B", B),
            ("referensi", referensi)
        ]:
            if matriks.shape != (N, N):
                raise ValueError(
                    f"Ukuran {nama} tidak sesuai: {matriks.shape}"
                )
            if matriks.dtype != np.float64:
                raise ValueError(
                    f"Tipe data {nama} harus float64."
                )

        A = np.ascontiguousarray(A)
        B = np.ascontiguousarray(B)

    except Exception as error:
        error_input = str(error)

error_input = comm.bcast(error_input, root=0)

if error_input is not None:
    if rank == 0:
        print("Gagal membaca input:", error_input)
    raise SystemExit(1)

baris_per_rank = [
    N // size + (1 if i < N % size else 0)
    for i in range(size)
]

counts = [jumlah_baris * N for jumlah_baris in baris_per_rank]

displacements = [0]
for jumlah_elemen in counts[:-1]:
    displacements.append(displacements[-1] + jumlah_elemen)

if rank != 0:
    B = np.empty((N, N), dtype=np.float64)

A_lokal = np.empty(
    (baris_per_rank[rank], N),
    dtype=np.float64
)

C = np.empty((N, N), dtype=np.float64) if rank == 0 else None

buffer_kirim = (
    [A, counts, displacements, MPI.DOUBLE]
    if rank == 0 else None
)

buffer_terima = (
    [C, counts, displacements, MPI.DOUBLE]
    if rank == 0 else None
)

with threadpool_limits(limits=1, user_api="blas"):
    comm.Barrier()
    mulai = MPI.Wtime()

    comm.Bcast(B, root=0)
    comm.Scatterv(buffer_kirim, A_lokal, root=0)

    C_lokal = A_lokal @ B

    comm.Gatherv(C_lokal, buffer_terima, root=0)

    durasi_lokal = MPI.Wtime() - mulai

waktu_paralel = comm.reduce(
    durasi_lokal,
    op=MPI.MAX,
    root=0
)

if rank == 0:
    valid = np.allclose(
        C,
        referensi,
        rtol=1e-10,
        atol=1e-8
    )
    selisih_maksimum = np.max(np.abs(C - referensi))

    output = FOLDER_HASIL / f"C_parallel_512_p{size}.npy"
    np.save(output, C, allow_pickle=False)

    print("=== PERKALIAN PARALEL MPI ===")
    print("Jumlah proses        :", size)
    print("Ukuran matriks       :", (N, N))
    print("Pembagian baris       :", baris_per_rank)
    print(f"Waktu paralel         : {waktu_paralel:.6f} detik")
    print(f"Selisih absolut maks. : {selisih_maksimum:.12e}")
    print("Sesuai referensi     :", valid)

    print("\nCuplikan hasil C:")
    print(C[:3, :3])

    print("\nHasil disimpan:", output.name)

    if not valid:
        raise AssertionError("Hasil paralel tidak sesuai referensi.")