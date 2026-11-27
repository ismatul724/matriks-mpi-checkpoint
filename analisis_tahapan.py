import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

RESULTS = Path("results")
PROCESS_COUNTS = [1, 2, 4, 8]

STAGES = {
    "scatter_max_s": "Scatter A",
    "bcast_max_s": "Bcast B",
    "compute_max_s": "Komputasi",
    "gather_max_s": "Gather C",
    "pipeline_max_s": "Pipeline",
}

summary = []

for p in PROCESS_COUNTS:
    path = RESULTS / f"benchmark_tahapan_p{p}.csv"

    with path.open(newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    if not records:
        raise ValueError(f"CSV kosong: {path}")

    for record in records:
        if (
            int(record["processes"]) != p
            or int(record["n"]) != 4096
            or int(record["blas_threads"]) != 1
        ):
            raise ValueError(f"Konfigurasi tidak sesuai: {path}")

        if record["last_trial_valid"].strip().lower() != "true":
            raise ValueError(f"Validasi hasil terakhir gagal: {path}")

    row = {
        "processes": p,
        "n": 4096,
        "repeats": len(records),
    }

    for field in STAGES:
        values = [float(record[field]) for record in records]
        row[field.replace("_max_s", "_median_max_s")] = median(values)

    row["last_trial_valid"] = True
    summary.append(row)

csv_path = RESULTS / "ringkasan_tahapan_awal.csv"

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

print("RINGKASAN TAHAPAN: MEDIAN MAKSIMUM ANTAR-RANK")
print(
    f"{'Proses':>7} {'Scatter':>10} {'Bcast':>10} "
    f"{'Komputasi':>11} {'Gather':>10} {'Pipeline':>10}"
)

for row in summary:
    values = [
        row[field.replace("_max_s", "_median_max_s")]
        for field in STAGES
    ]
    print(
        f"{row['processes']:>7} "
        + " ".join(f"{value:>10.6f}" for value in values)
    )

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

for field in ("compute_max_s", "pipeline_max_s"):
    key = field.replace("_max_s", "_median_max_s")
    axes[0].plot(
        PROCESS_COUNTS,
        [row[key] for row in summary],
        "o-",
        label=STAGES[field],
    )

for field in ("scatter_max_s", "bcast_max_s", "gather_max_s"):
    key = field.replace("_max_s", "_median_max_s")
    axes[1].plot(
        PROCESS_COUNTS,
        [row[key] for row in summary],
        "o-",
        label=STAGES[field],
    )

axes[0].set_title("Komputasi dan pipeline")
axes[1].set_title("Durasi pemanggilan operasi kolektif")

for ax in axes:
    ax.set_xlabel("Jumlah proses MPI")
    ax.set_ylabel("Median waktu maksimum antar-rank (detik)")
    ax.set_xticks(PROCESS_COUNTS)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle(
    "Pengukuran tahapan perkalian matriks 4096 × 4096\n"
    "3 ulangan, 1 thread BLAS/proses, tanpa warm-up terpisah"
)
fig.tight_layout()

figure_path = RESULTS / "grafik_tahapan_awal.png"
fig.savefig(figure_path, dpi=180)
plt.close(fig)

print(f"\nRingkasan disimpan: {csv_path}")
print(f"Grafik disimpan: {figure_path}")
print("Validasi hanya untuk hasil ulangan terakhir.")
print("Maksimum setiap tahap dapat berasal dari rank berbeda.")
print("Jangan menjumlahkan median tahap sebagai median pipeline.")