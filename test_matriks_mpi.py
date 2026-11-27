from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

if size != 2:
    if rank == 0:
        print("Jalankan program ini dengan tepat 2 proses MPI.")
    raise SystemExit(1)

if rank == 0:
    A = np.array([
        [1, 2],
        [3, 4]
    ], dtype=np.float64)

    B = np.array([
        [5, 6],
        [7, 8]
    ], dtype=np.float64)
else:
    A = None
    B = np.empty((2, 2), dtype=np.float64)

comm.Bcast(B, root=0)

A_lokal = np.empty((1, 2), dtype=np.float64)
comm.Scatter(A, A_lokal, root=0)

C_lokal = A_lokal @ B

if rank == 0:
    C = np.empty((2, 2), dtype=np.float64)
else:
    C = None

comm.Gather(C_lokal, C, root=0)

if rank == 0:
    referensi = A @ B
    valid = np.allclose(C, referensi)

    print("Jumlah proses MPI:", size)

    print("\nHasil perkalian paralel:")
    print(C)

    print("\nHasil referensi satu proses:")
    print(referensi)

    print("\nHasil paralel sesuai referensi:", valid)

    if not valid:
        raise AssertionError("Hasil paralel belum sesuai referensi.")