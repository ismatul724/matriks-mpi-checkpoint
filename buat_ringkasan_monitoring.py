import csv
from pathlib import Path

import numpy as np


def baca_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def buat_ringkasan_weak_scaling():
    hasil = []

    for jumlah_proses in [1, 2, 4, 8]:
        path = Path("results") / f"weak_scaling_p{jumlah_proses}.csv"

        if not path.exists():
            continue

        data = baca_csv(path)
        pipeline = [
            float(row["pipeline_max_s"]) for row in data
        ]
        komputasi = [
            float(row["compute_max_s"]) for row in data
        ]

        hasil.append({
            "jumlah_proses": jumlah_proses,
            "ukuran_matriks": f"{int(data[0]['rows_total'])} x {int(data[0]['k'])}",
            "median_komputasi_detik": np.median(komputasi),
            "median_pipeline_detik": np.median(pipeline),
            "waktu_per_elemen_mikrodetik": (
                np.median(pipeline) /
                (int(data[0]["rows_total"]) * int(data[0]["k"]))
            ) * 1_000_000,
            "selisih_maksimum": float(data[-1]["max_abs_diff_last_trial"]),
            "valid": data[-1]["last_trial_valid"]
        })

    return hasil


def buat_ringkasan_monitoring():
    hasil = []

    for jumlah_proses in [1, 2, 4, 8]:
        path = Path("results") / f"monitoring_weak_scaling_p{jumlah_proses}.csv"

        if not path.exists():
            continue

        data = baca_csv(path)
        ram = []
        cpu = []

        for row in data:
            ram_value = row.get("ram_percent")
            cpu_value = row.get("cpu_percent")

            if ram_value not in [None, ""]:
                ram.append(float(ram_value))

            if cpu_value not in [None, ""]:
                cpu.append(float(cpu_value))

        if not ram:
            continue

        hasil.append({
            "jumlah_proses": jumlah_proses,
            "jumlah_catatan_monitoring": len(data),
            "jumlah_catatan_ram_valid": len(ram),
            "jumlah_catatan_cpu_valid": len(cpu),
            "ram_rata_rata_persen": np.mean(ram),
            "ram_maksimum_persen": np.max(ram),
            "cpu_rata_rata_persen": np.mean(cpu) if cpu else 0.0,
            "cpu_maksimum_persen": np.max(cpu) if cpu else 0.0
        })

    return hasil


def simpan_csv(data, path, fieldnames):
    path.parent.mkdir(exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)


def main():
    weak = buat_ringkasan_weak_scaling()
    monitoring = buat_ringkasan_monitoring()

    simpan_csv(
        weak,
        Path("results") / "ringkasan_weak_scaling_monitoring.csv",
        [
            "jumlah_proses",
            "ukuran_matriks",
            "median_komputasi_detik",
            "median_pipeline_detik",
            "waktu_per_elemen_mikrodetik",
            "selisih_maksimum",
            "valid"
        ]
    )

    simpan_csv(
        monitoring,
        Path("results") / "ringkasan_monitoring_sistem.csv",
        [
            "jumlah_proses",
            "jumlah_catatan_monitoring",
            "jumlah_catatan_ram_valid",
            "jumlah_catatan_cpu_valid",
            "ram_rata_rata_persen",
            "ram_maksimum_persen",
            "cpu_rata_rata_persen",
            "cpu_maksimum_persen"
        ]
    )

    print("Ringkasan weak scaling:")
    for row in weak:
        print(row)

    print()
    print("Ringkasan monitoring:")
    for row in monitoring:
        print(row)

    print()
    print("CSV disimpan:")
    print("results/ringkasan_weak_scaling_monitoring.csv")
    print("results/ringkasan_monitoring_sistem.csv")


if __name__ == "__main__":
    main()