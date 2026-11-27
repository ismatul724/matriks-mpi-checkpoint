from pathlib import Path

import numpy as np

FOLDER_PROYEK = Path(__file__).resolve().parent
FOLDER_CHECKPOINT = FOLDER_PROYEK / "checkpoints_demo"
FOLDER_CHECKPOINT.mkdir(exist_ok=True)

C = np.load(
    FOLDER_PROYEK / "results" / "C_sequential_512.npy",
    allow_pickle=False
)

awal = 0
akhir = 64
blok_asli = C[awal:akhir, :].copy()

file_checkpoint = FOLDER_CHECKPOINT / "blok_0000_0064.npz"
file_sementara = FOLDER_CHECKPOINT / "blok_0000_0064.tmp"

with file_sementara.open("wb") as berkas:
    np.savez(
        berkas,
        awal=np.int64(awal),
        akhir=np.int64(akhir),
        hasil=blok_asli
    )

file_sementara.replace(file_checkpoint)

with np.load(file_checkpoint, allow_pickle=False) as data:
    awal_dibaca = int(data["awal"].item())
    akhir_dibaca = int(data["akhir"].item())
    blok_dibaca = data["hasil"].copy()

metadata_valid = (
    awal_dibaca == awal
    and akhir_dibaca == akhir
)

hasil_valid = np.array_equal(blok_asli, blok_dibaca)
valid = metadata_valid and hasil_valid

print("=== TES CHECKPOINT SATU BLOK ===")
print("Baris awal                 :", awal_dibaca)
print("Baris akhir, tidak termasuk :", akhir_dibaca)
print("Ukuran blok                :", blok_dibaca.shape)
print("Checkpoint tersimpan       :", file_checkpoint.name)
print("Metadata sesuai            :", metadata_valid)
print("Hasil dibaca sama persis   :", hasil_valid)

if not valid:
    raise AssertionError("Tes checkpoint belum berhasil.")

print("\nTES CHECKPOINT BERHASIL")