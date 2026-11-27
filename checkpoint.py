from pathlib import Path
from zipfile import BadZipFile

import numpy as np


def simpan_checkpoint(folder, identitas, awal, akhir, hasil):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    tujuan = folder / f"blok_{awal:06d}_{akhir:06d}.npz"
    sementara = tujuan.with_suffix(".tmp")

    with sementara.open("wb") as berkas:
        np.savez(
            berkas,
            identitas=np.array(identitas),
            awal=np.int64(awal),
            akhir=np.int64(akhir),
            hasil=hasil
        )

    sementara.replace(tujuan)
    return tujuan


def muat_checkpoint(folder, identitas, awal, akhir, jumlah_kolom):
    lokasi = Path(folder) / f"blok_{awal:06d}_{akhir:06d}.npz"

    try:
        with np.load(lokasi, allow_pickle=False) as data:
            if str(data["identitas"].item()) != identitas:
                return None

            if int(data["awal"].item()) != awal:
                return None

            if int(data["akhir"].item()) != akhir:
                return None

            hasil = data["hasil"].copy()

        if hasil.shape != (akhir - awal, jumlah_kolom):
            return None

        if hasil.dtype != np.float64:
            return None

        if not np.isfinite(hasil).all():
            return None

        return hasil

    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return None


if __name__ == "__main__":
    folder_tes = (
        Path(__file__).resolve().parent
        / "checkpoints_demo"
        / "uji_modul"
    )

    contoh = np.arange(12, dtype=np.float64).reshape(3, 4)

    simpan_checkpoint(
        folder_tes, "eksperimen-tes-v1", 0, 3, contoh
    )

    dibaca = muat_checkpoint(
        folder_tes, "eksperimen-tes-v1", 0, 3, 4
    )

    salah_identitas = muat_checkpoint(
        folder_tes, "eksperimen-lain", 0, 3, 4
    )

    salah_ukuran = muat_checkpoint(
        folder_tes, "eksperimen-tes-v1", 0, 3, 5
    )

    pemulihan_valid = (
        dibaca is not None
        and np.array_equal(contoh, dibaca)
    )

    print("=== TES MODUL CHECKPOINT ===")
    print("Data dipulihkan sama persis :", pemulihan_valid)
    print("Identitas berbeda ditolak  :", salah_identitas is None)
    print("Ukuran berbeda ditolak     :", salah_ukuran is None)

    assert pemulihan_valid
    assert salah_identitas is None
    assert salah_ukuran is None

    print("\nSEMUA TES MODUL BERHASIL")