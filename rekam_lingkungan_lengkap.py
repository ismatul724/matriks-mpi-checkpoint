import datetime
import platform
import sys
from pathlib import Path

import mpi4py
import numpy
from mpi4py import MPI

import wmi

computer = wmi.WMI()
processor = computer.Win32_Processor()[0]
os_info = computer.Win32_OperatingSystem()[0]
system = computer.Win32_ComputerSystem()[0]

ram_gb = int(system.TotalPhysicalMemory) / (1024 ** 3)
free_gb = int(os_info.FreePhysicalMemory) * 1024 / (1024 ** 3)

lines = [
    "LINGKUNGAN PENGUJIAN (LENGKAP)",
    f"Tanggal            : {datetime.date.today().isoformat()}",
    f"Sistem operasi     : {os_info.Caption} "
    f"(build {os_info.BuildNumber})",
    f"Versi OS (platform): {platform.version()}",
    f"Prosesor           : {processor.Name.strip()}",
    f"Jumlah core fisik  : {processor.NumberOfCores}",
    f"Jumlah thread      : {processor.NumberOfLogicalProcessors}",
    f"RAM total          : {ram_gb:.2f} GiB",
    f"RAM tersedia       : {free_gb:.2f} GiB",
    f"Python             : {sys.version.split()[0]}",
    f"numpy              : {numpy.__version__}",
    f"mpi4py             : {mpi4py.__version__}",
    "Microsoft MPI      : "
    f"{MPI.Get_library_version().splitlines()[0]}",
    f"Proses MPI         : {MPI.COMM_WORLD.Get_size()}",
]

output = Path("results")
output.mkdir(exist_ok=True)
path = output / "lingkungan_pengujian_lengkap.txt"
path.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print(f"\nDisimpan: {path}")