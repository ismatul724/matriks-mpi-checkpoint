import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
PROCESS_COUNTS = [1, 2, 4, 8]

summary = []

for p in PROCESS_COUNTS:
    path = RESULTS / f"benchmark_mpi_4096_p{p}.csv"

    with path.open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    if not records:
        raise ValueError(f"CSV kosong: {path}")

    if not all(row["valid"].strip().lower() == "true" for row in records):
        raise ValueError(f"Ada status validasi gagal pada {path}")

    times = np.array(
        [float(row["pipeline_max_s"]) for row in records]
    )

    summary.append({
        "processes": p,
        "repeats": len(times),
        "pipeline_median_s": float(np.median(times)),
        "pipeline_min_s": float(np.min(times)),
        "pipeline_max_s": float(np.max(times)),
    })

baseline = summary[0]["pipeline_median_s"]

for row in summary:
    row["speedup"] = baseline / row["pipeline_median_s"]
    row["efficiency_percent"] = (
        100.0 * row["speedup"] / row["processes"]
    )

output = RESULTS / "ringkasan_strong_scaling_awal.csv"

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

print("RINGKASAN STRONG SCALING AWAL")
print("Baseline: pipeline satu proses MPI")
print(f"{'Proses':>7} {'Median (s)':>12} {'Speedup':>10} {'Efisiensi':>12}")

for row in summary:
    print(
        f"{row['processes']:>7} "
        f"{row['pipeline_median_s']:>12.6f} "
        f"{row['speedup']:>9.3f}x "
        f"{row['efficiency_percent']:>11.1f}%"
    )

p_values = [row["processes"] for row in summary]
medians = [row["pipeline_median_s"] for row in summary]
minimums = [row["pipeline_min_s"] for row in summary]
maximums = [row["pipeline_max_s"] for row in summary]
speedups = [row["speedup"] for row in summary]

errors = [
    [median - low for median, low in zip(medians, minimums)],
    [high - median for high, median in zip(maximums, medians)],
]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

axes[0].errorbar(
    p_values,
    medians,
    yerr=errors,
    fmt="o-",
    capsize=5,
    label="Median; rentang min–maks",
)
axes[0].set_xlabel("Jumlah proses MPI")
axes[0].set_ylabel("Waktu pipeline (detik)")
axes[0].set_title("Waktu eksekusi")
axes[0].legend()

axes[1].plot(p_values, speedups, "o-", label="Terukur")
axes[1].plot(p_values, p_values, "--", label="Ideal")
axes[1].set_xlabel("Jumlah proses MPI")
axes[1].set_ylabel("Speedup terhadap 1 proses MPI")
axes[1].set_title("Speedup")
axes[1].legend()

for ax in axes:
    ax.set_xticks(p_values)
    ax.grid(True, alpha=0.3)

fig.suptitle(
    "Strong scaling awal — matriks 4096 × 4096\n"
    "1 laptop, 1 thread BLAS/proses, 3 ulangan tanpa warm-up terpisah"
)
fig.tight_layout()

figure_path = RESULTS / "grafik_strong_scaling_awal.png"
fig.savefig(figure_path, dpi=180)
plt.close(fig)

print(f"\nRingkasan disimpan: {output}")
print(f"Grafik disimpan: {figure_path}")
print("Catatan: validasi benchmark dilakukan pada hasil ulangan terakhir.")