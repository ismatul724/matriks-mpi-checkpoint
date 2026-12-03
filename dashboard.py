"""
Dashboard Monitoring Komputasi Paralel MPI
Implementasi Perkalian Matriks 4096×4096 dengan Checkpoint Recovery

Menampilkan hasil benchmark, grafik, dan status checkpoint secara real-time
melalui web interface menggunakan Flask.

Cara menjalankan:
    python3 dashboard.py

Lalu buka browser di http://localhost:5001
"""

import csv
import json
import subprocess
import threading
import time
from pathlib import Path
from flask import Flask, render_template, jsonify, send_from_directory, request

app = Flask(__name__)

RESULTS_DIR = Path("results")

# Global state untuk tracking job yang sedang berjalan
job_state = {
    "running": False,
    "progress": 0,
    "status": "idle",
    "checkpoint_id": None,
    "num_processes": 4,
    "matrix_size": 4096,
    "last_checkpoint_block": None,
    "error": None,
    "logs": []
}
job_process = None  # referensi ke subprocess yang sedang berjalan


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


@app.route("/results/<path:filename>")
def serve_graph(filename):
    """Serve file gambar dari folder results"""
    return send_from_directory("results", filename)


def run_mpi_job(num_processes, resume=False):
    """Jalankan MPI job di background thread"""
    global job_state, job_process

    BASE = Path(__file__).resolve().parent

    try:
        job_state["running"] = True
        job_state["status"] = "resuming" if resume else "starting"
        job_state["error"] = None
        job_state["progress"] = 0
        job_state["logs"] = []

        cmd = [
            "mpirun", "-n", str(num_processes),
            "python3", str(BASE / "parallel_checkpoint_4096_final.py")
        ]

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(BASE)
        )

        job_process = process
        job_state["status"] = "running"

        completed_blocks = 0
        total_blocks = num_processes

        for line in process.stdout:
            line = line.strip()
            if not line:
                continue

            # Simpan log
            job_state["logs"].append(line)
            if len(job_state["logs"]) > 200:
                job_state["logs"] = job_state["logs"][-200:]

            # Update progress
            if "DIHITUNG DAN DISIMPAN" in line or "DIMUAT DARI" in line:
                completed_blocks += 1
                pct = int((completed_blocks / total_blocks) * 90)
                job_state["progress"] = pct
                job_state["status"] = f"running — {completed_blocks}/{total_blocks} blok selesai"

            elif "Memvalidasi" in line:
                job_state["progress"] = 92
                job_state["status"] = "validating"

            elif "Sesuai referensi: True" in line:
                job_state["progress"] = 98
                job_state["status"] = "saving"

            elif "Hasil disimpan" in line or "disimpan ke shared storage" in line.lower():
                job_state["progress"] = 100

            elif "KESALAHAN" in line or "ERROR" in line:
                job_state["error"] = (job_state["error"] or "") + line + "\n"

        process.wait()
        job_process = None

        if process.returncode == 0:
            job_state["status"] = "completed"
            job_state["progress"] = 100
        else:
            job_state["status"] = "error"
            if not job_state["error"]:
                job_state["error"] = f"mpirun exited with code {process.returncode}"

    except FileNotFoundError:
        job_state["status"] = "error"
        job_state["error"] = "mpirun tidak ditemukan. Pastikan OpenMPI terinstall."
    except Exception as e:
        job_state["status"] = "error"
        job_state["error"] = str(e)
    finally:
        job_state["running"] = False
        job_process = None


@app.route("/api/job/start", methods=["POST"])
def start_job():
    """Start MPI job baru"""
    global job_state
    
    if job_state["running"]:
        return jsonify({"error": "Job already running"}), 400
    
    data = request.get_json() or {}
    num_processes = int(data.get("num_processes", 4))
    
    job_state["num_processes"] = num_processes
    job_state["progress"] = 0
    
    # Jalankan di background thread
    thread = threading.Thread(target=run_mpi_job, args=(num_processes, False))
    thread.daemon = True
    thread.start()
    
    return jsonify({
        "success": True,
        "message": f"Job started with {num_processes} processes"
    })


@app.route("/api/job/resume", methods=["POST"])
def resume_job():
    """Resume MPI job dari checkpoint"""
    global job_state
    
    if job_state["running"]:
        return jsonify({"error": "Job already running"}), 400
    
    # Cek apakah ada checkpoint
    checkpoint_status = get_checkpoint_status()
    if checkpoint_status["status"] != "available":
        return jsonify({"error": "No checkpoint found to resume"}), 400
    
    data = request.get_json() or {}
    num_processes = int(data.get("num_processes", 4))
    
    job_state["num_processes"] = num_processes
    
    # Jalankan di background thread
    thread = threading.Thread(target=run_mpi_job, args=(num_processes, True))
    thread.daemon = True
    thread.start()
    
    return jsonify({
        "success": True,
        "message": f"Job resumed with {num_processes} processes"
    })


@app.route("/api/job/status")
def job_status():
    """Get status job yang sedang berjalan"""
    return jsonify({
        "running": job_state["running"],
        "progress": job_state["progress"],
        "status": job_state["status"],
        "num_processes": job_state["num_processes"],
        "error": job_state["error"],
        "checkpoint": get_checkpoint_status()
    })


@app.route("/api/job/logs")
def job_logs():
    """Get log output job"""
    return jsonify({
        "logs": job_state.get("logs", [])
    })


@app.route("/api/job/stop", methods=["POST"])
def stop_job():
    """Hentikan job yang sedang berjalan"""
    global job_process
    if not job_state["running"]:
        return jsonify({"error": "Tidak ada job yang berjalan"}), 400
    if job_process:
        job_process.terminate()
        job_state["status"] = "stopped"
        job_state["running"] = False
        job_state["logs"].append("[DASHBOARD] Job dihentikan oleh user.")
    return jsonify({"success": True, "message": "Job dihentikan"})


if __name__ == "__main__":
    print("=" * 60)
    print("  MONITORING DASHBOARD")
    print("  MPI Matrix Multiplication with Checkpoint Recovery")
    print("=" * 60)
    print("\nDashboard running at: http://localhost:5001")
    print("Press Ctrl+C to stop\n")
    
    app.run(debug=True, host="0.0.0.0", port=5001)
