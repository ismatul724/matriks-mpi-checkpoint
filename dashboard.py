"""
Dashboard Monitoring MPI Matrix Multiplication with Checkpoint Recovery

Menampilkan hasil benchmark, grafik, dan status checkpoint secara real-time
melalui web interface sederhana menggunakan Flask.

Cara menjalankan:
    python3 dashboard.py

Lalu buka browser di http://localhost:5000
"""

import csv
import json
from pathlib import Path
from flask import Flask, render_template, jsonify

app = Flask(__name__)

RESULTS_DIR = Path("results")


def load_csv_data(filename):
    """Load data dari CSV dan return sebagai list of dict"""
    path = RESULTS_DIR / filename
    if not path.exists():
        return []
    
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_benchmark_summary():
    """Ambil ringkasan dari semua benchmark"""
    strong_scaling = load_csv_data("ringkasan_strong_scaling_awal.csv")
    throughput = load_csv_data("ringkasan_throughput.csv")
    tahapan = load_csv_data("ringkasan_tahapan_awal.csv")
    weak_scaling = load_csv_data("ringkasan_weak_scaling_awal.csv")
    monitoring = load_csv_data("ringkasan_monitoring_sistem.csv")
    
    return {
        "strong_scaling": strong_scaling,
        "throughput": throughput,
        "tahapan": tahapan,
        "weak_scaling": weak_scaling,
        "monitoring": monitoring,
    }


def get_checkpoint_status():
    """Cek status checkpoint yang ada"""
    checkpoint_dir = Path("shared_storage/checkpoints_4096_final")
    
    if not checkpoint_dir.exists():
        return {"status": "no_checkpoint", "folders": []}
    
    folders = []
    for identity_folder in checkpoint_dir.iterdir():
        if identity_folder.is_dir():
            blocks = list(identity_folder.glob("*.npz"))
            folders.append({
                "identity": identity_folder.name[:16] + "...",
                "blocks": len(blocks),
                "files": [b.name for b in blocks]
            })
    
    return {
        "status": "available" if folders else "empty",
        "folders": folders
    }


def get_available_graphs():
    """List semua grafik yang tersedia"""
    graphs = []
    for img_file in RESULTS_DIR.glob("grafik_*.png"):
        graphs.append({
            "name": img_file.stem.replace("grafik_", "").replace("_", " ").title(),
            "filename": img_file.name
        })
    return graphs


@app.route("/")
def index():
    """Halaman utama dashboard"""
    summary = get_benchmark_summary()
    checkpoint = get_checkpoint_status()
    graphs = get_available_graphs()
    
    return render_template(
        "index.html",
        summary=summary,
        checkpoint=checkpoint,
        graphs=graphs
    )


@app.route("/api/benchmark")
def api_benchmark():
    """API endpoint untuk data benchmark (JSON)"""
    return jsonify(get_benchmark_summary())


@app.route("/api/checkpoint")
def api_checkpoint():
    """API endpoint untuk status checkpoint (JSON)"""
    return jsonify(get_checkpoint_status())


@app.route("/api/graphs")
def api_graphs():
    """API endpoint untuk list grafik (JSON)"""
    return jsonify(get_available_graphs())


if __name__ == "__main__":
    print("=" * 60)
    print("  MONITORING DASHBOARD")
    print("  MPI Matrix Multiplication with Checkpoint Recovery")
    print("=" * 60)
    print("\nDashboard running at: http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    
    app.run(debug=True, host="0.0.0.0", port=5000)
