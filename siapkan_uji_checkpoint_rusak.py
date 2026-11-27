from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent

IDENTITY = (
    "524b2d950165e87e95347ec97d7ea1b7"
    "f5c4a96be423d2512d71fe297765bc7b"
)

source_script = BASE / "parallel_checkpoint_4096_final.py"
test_script = BASE / "uji_checkpoint_rusak_final.py"

source_folder = BASE / "checkpoints_4096_final" / IDENTITY
test_root = BASE / "checkpoints_4096_uji_rusak"
test_folder = test_root / IDENTITY
test_output = BASE / "results" / "C_uji_checkpoint_rusak_final.npy"

names = [
    "blok_000000_002048.npz",
    "blok_002048_004096.npz",
]

if test_root.exists() or test_script.exists() or test_output.exists():
    raise FileExistsError(
        "Berkas/folder uji sudah ada. Tidak ditimpa. "
        "Kirim pesan ini sebelum melanjutkan."
    )

for name in names:
    path = source_folder / name
    if not path.is_file():
        raise FileNotFoundError(path)

text = source_script.read_text(encoding="utf-8")

replacements = {
    'CKPT_DIR = BASE / "checkpoints_4096_final"':
        'CKPT_DIR = BASE / "checkpoints_4096_uji_rusak"',
    'C_OUT = BASE / "results" / "C_parallel_checkpoint_4096_final.npy"':
        'C_OUT = BASE / "results" / "C_uji_checkpoint_rusak_final.npy"',
}

for old, new in replacements.items():
    if text.count(old) != 1:
        raise ValueError(
            f"Baris konfigurasi tidak sesuai: {old}"
        )
    text = text.replace(old, new, 1)

test_folder.mkdir(parents=True)

for name in names:
    shutil.copy2(source_folder / name, test_folder / name)

damaged_copy = test_folder / names[1]
damaged_copy.write_bytes(b"CHECKPOINT_RUSAK_KHUSUS_PENGUJIAN")

with test_script.open("x", encoding="utf-8") as f:
    f.write(text)

print("Persiapan uji selesai.")
print("Checkpoint asli tidak diubah.")
print("Salinan rank 0: tetap valid.")
print("Salinan rank 1: sengaja dirusak.")
print(f"Skrip uji: {test_script.name}")
print(f"Folder uji: {test_root.name}")
print(f"Output uji: {test_output.name}")