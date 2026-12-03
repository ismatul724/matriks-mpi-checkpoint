#!/usr/bin/env python3
"""
Test Dashboard Components
Verifikasi semua file dan data yang dibutuhkan dashboard sudah ada.
"""

import sys
from pathlib import Path

def test_files_exist():
    """Test apakah semua file yang dibutuhkan ada"""
    required_files = [
        "dashboard.py",
        "templates/index.html",
        "Dockerfile",
        "docker-compose.yml",
        "results/ringkasan_strong_scaling_awal.csv",
        "results/ringkasan_throughput.csv",
        "results/ringkasan_tahapan_awal.csv",
        "results/grafik_strong_scaling_awal.png",
        "results/grafik_throughput.png",
        "results/grafik_tahapan_awal.png",
    ]
    
    print("=" * 60)
    print("TEST: Checking Required Files")
    print("=" * 60)
    
    all_exist = True
    for filepath in required_files:
        path = Path(filepath)
        exists = path.exists()
        status = "✓" if exists else "✗"
        print(f"{status} {filepath}")
        if not exists:
            all_exist = False
    
    return all_exist


def test_csv_data():
    """Test apakah CSV bisa dibaca"""
    import csv
    
    print("\n" + "=" * 60)
    print("TEST: Reading CSV Data")
    print("=" * 60)
    
    csv_files = [
        "results/ringkasan_strong_scaling_awal.csv",
        "results/ringkasan_throughput.csv",
    ]
    
    all_ok = True
    for filepath in csv_files:
        try:
            with open(filepath, newline="", encoding="utf-8") as f:
                data = list(csv.DictReader(f))
                print(f"✓ {filepath}: {len(data)} rows")
        except Exception as e:
            print(f"✗ {filepath}: {e}")
            all_ok = False
    
    return all_ok


def test_checkpoint_status():
    """Test status checkpoint"""
    print("\n" + "=" * 60)
    print("TEST: Checkpoint Status")
    print("=" * 60)
    
    checkpoint_dir = Path("shared_storage/checkpoints_4096_final")
    
    if not checkpoint_dir.exists():
        print("⚠ Checkpoint directory tidak ada (belum ada checkpoint)")
        return True
    
    folders = list(checkpoint_dir.iterdir())
    if not folders:
        print("⚠ Checkpoint directory kosong")
        return True
    
    for folder in folders:
        if folder.is_dir():
            blocks = list(folder.glob("*.npz"))
            print(f"✓ {folder.name[:16]}... : {len(blocks)} blocks")
    
    return True


def main():
    print("\n🧪 DASHBOARD COMPONENT TESTS\n")
    
    results = {
        "Files": test_files_exist(),
        "CSV Data": test_csv_data(),
        "Checkpoint": test_checkpoint_status(),
    }
    
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status} - {test_name}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ ALL TESTS PASSED")
        print("\nDashboard siap dijalankan!")
        print("\nCara menjalankan:")
        print("  1. Install Flask: pip3 install flask")
        print("  2. Run dashboard: python3 dashboard.py")
        print("  3. Buka browser: http://localhost:5000")
        print("\nAtau dengan Docker:")
        print("  docker-compose up dashboard")
    else:
        print("✗ SOME TESTS FAILED")
        print("\nPeriksa file yang missing di atas.")
    print("=" * 60)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
