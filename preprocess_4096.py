import numpy as np
from PIL import Image
import os

Image.MAX_IMAGE_PIXELS = None

IMG_SRC = os.path.join("data", "foto aku.JPG")
IMG_OUT = os.path.join("data", "grayscale_4096.png")
A_OUT = os.path.join("data", "matriks_A_4096.npy")

N = 4096

img = Image.open(IMG_SRC).convert("L")
img = img.resize((N, N), Image.LANCZOS)
img.save(IMG_OUT)

A = np.asarray(img, dtype=np.float64)
np.save(A_OUT, A)

print(f"Grayscale {N}x{N} disimpan: {IMG_OUT}")
print(f"Matriks A {A.shape} disimpan: {A_OUT}")