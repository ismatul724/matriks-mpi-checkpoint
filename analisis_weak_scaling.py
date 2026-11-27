import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
PROCESS_COUNTS = [1, 2, 4, 8]
summary = []

for p in PROCESS_COUNTS:
    path = RESULTS / f"weak_scaling_p{p}.csv"

    with path.open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    if not records:
        raise ValueError(f"CSV kosong: {path}")

    if not all(
        row["last_trial_valid"].strip().lower() == "true"
        for row in records
    ):
        raise ValueError(f"Validasi hasil terakhir gagal: {path}")

    for row in records:
        if (
            int(row["processes"]) != p
            or int(row["rows_per_process"]) != 512
            or int(row["k"]) != 2048
            or int(row["rows_total"]) != 512 * p
        ):
            raise ValueError(f"Konfigurasi tidak sesuai: {path}")

    pipeline = np.array([
        float(row["pipeline_max_s"]) for row in records
    ])
    compute = np.array([
        float(row["compute_max_s"]) for row in records
    ])

    summary.append({
        "processes": p,
        "rows_total": int(records[0]["rows_total"]),
        "rows_per_process": 512,
        "k": 2048,
        "repeats": len(records),
        "pipeline_median_s": float(np.median(pipeline)),
        "pipeline_min_s": float(np.min(pipeline)),
        "pipeline_max_s": float(np.max(pipeline)),
        "compute_median_s": float(np.median(compute)),
    })

baseline = summary[0]["pipeline_median_s"]

for row in summary:
    row["weak_efficiency_percent"] = (
        baseline / row["pipeline_median_s"] * 100.0
    )

csv_path = RESULTS / "ringkasan_weak_scaling_awal.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

print("RINGKASAN WEAK SCALING AWAL")
print("Beban per proses: (512 x 2048) @ (2048 x 2048)")
print(f"{'Proses':>7} {'Median (s)':>12} {'Efisiensi':>12}")

for row in summary:
    print(
        f"{row['processes']:>7} "
        f"{row['pipeline_median_s']:>12.6f} "
        f"{row['weak_efficiency_percent']:>11.1f}%"
    )

p_values = [row["processes"] for row in summary]
medians = [row["pipeline_median_s"] for row in summary]
efficiencies = [
    row["weak_efficiency_percent"] for row in summary
]

errors = [
    [
        row["pipeline_median_s"] - row["pipeline_min_s"]
        for row in summary
    ],
    [
        row["pipeline_max_s"] - row["pipeline_median_s"]
        for row in summary
    ],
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
axes[0].axhline(
    baseline,
    linestyle="--",
    color="gray",
    label="Ideal: waktu tetap",
)
axes[0].set_xlabel("Jumlah proses MPI")
axes[0].set_ylabel("Waktu pipeline (detik)")
axes[0].set_title("Waktu weak scaling")
axes[0].legend()

axes[1].plot(p_values, efficiencies, "o-", label="Terukur")
axes[1].axhline(
    100,
    linestyle="--",
    color="gray",
    label="Ideal: 100%",
)
axes[1].set_xlabel("Jumlah proses MPI")
axes[1].set_ylabel("Efisiensi weak scaling (%)")
axes[1].set_title("Efisiensi weak scaling")
axes[1].set_ylim(bottom=0)
axes[1].legend()

for ax in axes:
    ax.set_xticks(p_values)
    ax.grid(True, alpha=0.3)

fig.suptitle(
    "Weak scaling awal — data sintetis, blok A 512 × 2048/proses\n"
    "1 laptop, 1 thread BLAS/proses, 3 ulangan tanpa warm-up terpisah"
)
fig.tight_layout()

figure_path = RESULTS / "grafik_weak_scaling_awal.png"
fig.savefig(figure_path, dpi=180)
plt.close(fig)

print(f"\nRingkasan disimpan: {csv_path}")
print(f"Grafik disimpan: {figure_path}")
print("Validasi hanya dilakukan pada hasil ulangan terakhir.")
print("Batang galat menunjukkan rentang min–maks, bukan interval kepercayaan.")