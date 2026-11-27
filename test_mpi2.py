from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

print(f"Halo dari rank {rank} dari {size} proses", flush=True)

total = comm.reduce(rank, root=0)
if rank == 0:
    print(f"Jumlah rank: {total}", flush=True)