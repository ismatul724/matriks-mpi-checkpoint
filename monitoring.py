import os
import time
import csv
import psutil
from datetime import datetime


def buat_folder_hasil():
    os.makedirs("results", exist_ok=True)


def catat_monitoring(
    file_csv,
    jumlah_proses,
    rank,
    status,
    checkpoint_status,
    waktu_mulai,
    catatan=""
):
    buat_folder_hasil()

    proses = psutil.Process()
    cpu_percent = psutil.cpu_percent(interval=None)
    ram_used_gb = psutil.virtual_memory().used / (1024 ** 3)
    ram_total_gb = psutil.virtual_memory().total / (1024 ** 3)
    ram_percent = psutil.virtual_memory().percent
    waktu_berjalan = time.time() - waktu_mulai

    file_ada = os.path.isfile(file_csv)

    with open(file_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if not file_ada:
            writer.writerow([
                "timestamp",
                "jumlah_proses",
                "rank",
                "status",
                "checkpoint_status",
                "cpu_percent",
                "ram_used_gb",
                "ram_total_gb",
                "ram_percent",
                "waktu_berjalan_detik",
                "catatan"
            ])

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            jumlah_proses,
            rank,
            status,
            checkpoint_status,
            f"{cpu_percent:.2f}",
            f"{ram_used_gb:.2f}",
            f"{ram_total_gb:.2f}",
            f"{ram_percent:.2f}",
            f"{waktu_berjalan:.3f}",
            catatan
        ])


def tampilkan_status(rank, jumlah_proses, checkpoint_status, waktu_mulai):
    cpu_percent = psutil.cpu_percent(interval=None)
    ram = psutil.virtual_memory()

    print(f"[MONITORING] rank={rank} proses={jumlah_proses}")
    print(f"[MONITORING] status_checkpoint={checkpoint_status}")
    print(f"[MONITORING] cpu={cpu_percent:.2f}%")
    print(f"[MONITORING] ram={ram.used / (1024 ** 3):.2f} GB / "
          f"{ram.total / (1024 ** 3):.2f} GB ({ram.percent:.2f}%)")
    print(f"[MONITORING] waktu_berjalan={time.time() - waktu_mulai:.3f} detik")