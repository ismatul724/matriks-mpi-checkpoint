from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FOLDER_PROYEK = Path(__file__).resolve().parent
FOLDER_DATA = FOLDER_PROYEK / "data"

INPUT = FOLDER_DATA / "foto aku.JPG"
OUTPUT_GAMBAR = FOLDER_DATA / "grayscale_512.png"
OUTPUT_MATRIKS = FOLDER_DATA / "matriks_A_512.npy"

UKURAN = 512

if not INPUT.is_file():
    raise FileNotFoundError(f"Gambar tidak ditemukan: {INPUT}")

with Image.open(INPUT) as gambar:
    gambar = ImageOps.exif_transpose(gambar)
    ukuran_asli = gambar.size

    grayscale = gambar.convert("L")
    grayscale = grayscale.resize(
        (UKURAN, UKURAN),
        resample=Image.Resampling.LANCZOS
    )

    matriks_A = np.array(grayscale, dtype=np.float64)
    grayscale.save(OUTPUT_GAMBAR)

np.save(OUTPUT_MATRIKS, matriks_A, allow_pickle=False)

print("=== PERSIAPAN CITRA BERHASIL ===")
print("Ukuran gambar asli (lebar, tinggi):", ukuran_asli)
print("Ukuran matriks (baris, kolom)     :", matriks_A.shape)
print("Tipe data                        :", matriks_A.dtype)
print("Nilai piksel minimum             :", matriks_A.min())
print("Nilai piksel maksimum            :", matriks_A.max())
print(f"Ukuran data matriks               : {matriks_A.nbytes / (1024 ** 2):.2f} MiB")
print("Gambar grayscale disimpan        :", OUTPUT_GAMBAR.name)
print("Matriks disimpan                 :", OUTPUT_MATRIKS.name)