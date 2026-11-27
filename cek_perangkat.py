import platform
import psutil

memori = psutil.virtual_memory()

print("=== SPESIFIKASI PERANGKAT ===")
print("Sistem operasi :", platform.platform())
print("Prosesor       :", platform.processor())
print("Core fisik     :", psutil.cpu_count(logical=False))
print("CPU logis      :", psutil.cpu_count(logical=True))
print(f"RAM total      : {memori.total / (1024 ** 3):.2f} GiB")
print(f"RAM tersedia   : {memori.available / (1024 ** 3):.2f} GiB")