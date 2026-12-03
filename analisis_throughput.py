"""
Analisis Throughput dari data strong scaling yang sudah ada.

Throughput = Jumlah task (matriks 4096x4096) yang selesai per detik
           = 1 / waktu_pipeline
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
INPUT_CSV = RESULTS / "ringkasan_strong_scaling_awal.csv"

# Baca data strong scaling yang sudah ada
with INPUT_CSV.open(newline="", encoding="utf-8") as f:
    strong_scaling = list(csv.DictReader(f))

# Hitung throughput
summary = []
for row in strong_scaling:
    p = int(row["processes"])
    median_time = float(row["pipeline_median_s"])
    min_time = float(row["pipeline_min_s"])
    max_time = float(row["pipeline_max_s"])
    
    # Throughput = task per detik
    throughput_median = 1.0 / median_time
    throughput_min = 1.0 / max_time  # max time → min throughput
    throughput_max = 1.0 / min_time  # min time → max throughput
    
    summary.append({
        "processes": p,
        "throughput_median_task_per_s": throughput_median,
        "throughput_min_task_per_s": throughput_min,
        "throughput_max_task_per_s": throughput_max,
        "pipeline_median_s": median_time,
    })

# Simpan CSV
output_csv = RESULTS / "ringkasan_throughput.csv"
with output_csv.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

# Print ringkasan
print("RINGKASAN THROUGHPUT")
print("Task: perkalian matriks 4096 × 4096")
print(f"{'Proses':>7} {'Throughput':>15} {'Waktu Pipeline':>18}")
print(f"{'':>7} {'(task/detik)':>15} {'(detik)':>18}")

for row in summary:
    print(
        f"{row['processes']:>7} "
        f"{row['throughput_median_task_per_s']:>15.4f} "
        f"{row['pipeline_median_s']:>18.3f}"
    )

# Buat grafik
p_values = [row["processes"] for row in summary]
throughput_median = [row["throughput_median_task_per_s"] for row in summary]
throughput_min = [row["throughput_min_task_per_s"] for row in summary]
throughput_max = [row["throughput_max_task_per_s"] for row in summary]
times = [row["pipeline_median_s"] for row in summary]

errors = [
    [median - low for median, low in zip(throughput_median, throughput_min)],
    [high - median for high, median in zip(throughput_max, throughput_median)],
]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

# Grafik throughput
axes[0].errorbar(
    p_values,
    throughput_median,
    yerr=errors,
    fmt="o-",
    capsize=5,
    color="green",
    label="Median; rentang min–maks",
)
axes[0].set_xlabel("Jumlah proses MPI")
axes[0].set_ylabel("Throughput (task/detik)")
axes[0].set_title("Throughput vs Jumlah Proses")
axes[0].legend()
axes[0].set_xticks(p_values)
axes[0].grid(True, alpha=0.3)

# Grafik throughput vs waktu
axes[1].plot(times, throughput_median, "o-", color="purple")
axes[1].set_xlabel("Waktu pipeline (detik)")
axes[1].set_ylabel("Throughput (task/detik)")
axes[1].set_title("Throughput vs Waktu Eksekusi")
axes[1].grid(True, alpha=0.3)

# Annotate proses count
for p, t, tp in zip(p_values, times, throughput_median):
    axes[1].annotate(
        f"{p}p",
        (t, tp),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontsize=9,
    )

fig.suptitle(
    "Throughput — matriks 4096 × 4096\n"
    "1 laptop, 1 thread BLAS/proses, 3 ulangan"
)
fig.tight_layout()

figure_path = RESULTS / "grafik_throughput.png"
fig.savefig(figure_path, dpi=180)
plt.close(fig)

print(f"\nRingkasan disimpan: {output_csv}")
print(f"Grafik disimpan: {figure_path}")
print("\nInterpretasi:")
best_idx = throughput_median.index(max(throughput_median))
print(f"  - Throughput tertinggi: {max(throughput_median):.4f} task/detik pada {p_values[best_idx]} proses")
print(f"  - Peningkatan dari 1 ke 4 proses: {(throughput_median[2]/throughput_median[0] - 1)*100:.1f}%")
print("  - Throughput menurun di 8 proses karena overhead komunikasi (Bcast B)")
