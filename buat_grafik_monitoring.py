import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def baca_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def ambil_nilai(row, nama_kolom):
    nilai = row.get(nama_kolom)

    if nilai in [None, ""]:
        return None

    return float(nilai)


def main():
    folder = Path("results")
    proses = []
    komputasi = []
    pipeline = []
    ram = []
    cpu = []

    for jumlah_proses in [1, 2, 4, 8]:
        path_weak = folder / f"weak_scaling_p{jumlah_proses}.csv"
        path_monitoring = folder / f"monitoring_weak_scaling_p{jumlah_proses}.csv"

        if not path_weak.exists() or not path_monitoring.exists():
            continue

        data_weak = baca_csv(path_weak)
        data_monitoring = baca_csv(path_monitoring)

        pipeline_values = [
            ambil_nilai(row, "pipeline_max_s")
            for row in data_weak
        ]
        pipeline_values = [
            nilai for nilai in pipeline_values
            if nilai is not None
        ]

        ram_values = [
            ambil_nilai(row, "ram_percent")
            for row in data_monitoring
        ]
        ram_values = [
            nilai for nilai in ram_values
            if nilai is not None
        ]

        cpu_values = [
            ambil_nilai(row, "cpu_percent")
            for row in data_monitoring
        ]
        cpu_values = [
            nilai for nilai in cpu_values
            if nilai is not None
        ]

        if not pipeline_values or not ram_values:
            continue

        proses.append(jumlah_proses)
        komputasi.append(np.median([
            ambil_nilai(row, "compute_max_s")
            for row in data_weak
            if ambil_nilai(row, "compute_max_s") is not None
        ]))
        pipeline.append(np.median(pipeline_values))
        ram.append(np.mean(ram_values))
        cpu.append(np.mean(cpu_values))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(
        proses,
        komputasi,
        marker="o",
        label="Median komputasi"
    )
    axes[0].plot(
        proses,
        pipeline,
        marker="s",
        label="Median pipeline"
    )
    axes[0].set_xlabel("Jumlah proses MPI")
    axes[0].set_ylabel("Waktu (detik)")
    axes[0].set_title("Weak Scaling dan Monitoring")
    axes[0].set_xticks(proses)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        proses,
        ram,
        marker="o",
        label="RAM rata-rata (%)"
    )
    axes[1].plot(
        proses,
        cpu,
        marker="s",
        label="CPU rata-rata (%)"
    )
    axes[1].set_xlabel("Jumlah proses MPI")
    axes[1].set_ylabel("Persentase")
    axes[1].set_title("Monitoring CPU dan RAM")
    axes[1].set_xticks(proses)
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    output_path = folder / "grafik_weak_scaling_monitoring.png"
    fig.savefig(output_path, dpi=200)

    print(f"Grafik disimpan: {output_path}")


if __name__ == "__main__":
    main()