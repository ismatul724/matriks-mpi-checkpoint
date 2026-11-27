import platform
import sys
from pathlib import Path

import mpi4py
import numpy
from mpi4py import MPI

lines = []
lines.append("LINGKUNGAN PENGUJIAN")
lines.append(f"Tanggal          : {__import__('datetime').date.today().isoformat()}")
lines.append(f"Sistem operasi   : {platform.system()} {platform.release()}")
lines.append(f"Versi OS         : {platform.version()}")
lines.append(f"Prosesor         : {platform.processor()}")
lines.append(f"Python           : {sys.version.split()[0]}")
lines.append(f"numpy            : {numpy.__version__}")
lines.append(f"mpi4py           : {mpi4py.__version__}")
lines.append(f"Microsoft MPI    : {MPI.Get_library_version().splitlines()[0]}")
lines.append(f"Jumlah proses MPI: {MPI.COMM_WORLD.Get_size()}")

output = Path("results")
output.mkdir(exist_ok=True)
path = output / "lingkungan_pengujian.txt"
path.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print(f"\nDisimpan: {path}")