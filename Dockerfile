# ============================================================
# Dockerfile
# Implementasi Komputasi Paralel Berbasis Python MPI (mpi4py)
# dengan Mekanisme Checkpoint Recovery
# Perkalian Matriks 4096×4096
# ============================================================

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV OMPI_ALLOW_RUN_AS_ROOT=1
ENV OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

# Install Python, OpenMPI, tools
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    openmpi-bin \
    openmpi-common \
    libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python packages
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy semua file project
COPY . .

# Buat folder yang dibutuhkan
RUN mkdir -p data results shared_storage/checkpoints_4096_final shared_storage/results

# Expose port dashboard
EXPOSE 5001

# Default: jalankan dashboard
CMD ["python3", "dashboard.py"]
