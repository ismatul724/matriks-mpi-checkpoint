import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
], dtype=np.float64)

B = np.array([
    [5, 6],
    [7, 8]
], dtype=np.float64)

C = A @ B

hasil_referensi = np.array([
    [19, 22],
    [43, 50]
], dtype=np.float64)

print("Matriks A:")
print(A)

print("\nMatriks B:")
print(B)

print("\nHasil perkalian C = A @ B:")
print(C)

valid = np.allclose(C, hasil_referensi)
print("\nHasil sesuai referensi:", valid)

if not valid:
    raise AssertionError("Hasil perkalian belum sesuai referensi.")