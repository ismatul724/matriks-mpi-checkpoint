import os
from pathlib import Path


SHARED_STORAGE_DIR = Path(
    os.environ.get(
        "SHARED_STORAGE_DIR",
        "shared_storage"
    )
)


def siapkan_shared_storage():
    SHARED_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    return SHARED_STORAGE_DIR


def path_shared(nama_file):
    siapkan_shared_storage()
    return SHARED_STORAGE_DIR / nama_file


def simpan_file_shared(nama_file, data):
    target = path_shared(nama_file)
    file_sementara = target.with_suffix(target.suffix + ".tmp")

    with file_sementara.open("wb") as f:
        f.write(data)

    file_sementara.replace(target)
    return target


def baca_file_shared(nama_file):
    target = path_shared(nama_file)

    if not target.exists():
        raise FileNotFoundError(
            f"File shared storage tidak ditemukan: {target}"
        )

    with target.open("rb") as f:
        return f.read()


def cek_file_shared(nama_file):
    return path_shared(nama_file).exists()