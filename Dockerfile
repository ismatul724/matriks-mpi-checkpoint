# Dockerfile untuk MPI Matrix Multiplication dengan Checkpoint Recovery
# Base image: Ubuntu dengan Python dan MPI

FROM ubuntu:22.04

# Prevent interactive prompts during installation
ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    openmpi-bin \
    openmpi-common \
    libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements dan install Python packages
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Install Flask untuk dashboard
RUN pip3 install --no-cache-dir flask

# Copy semua file project
COPY . .

# Expose port untuk dashboard
EXPOSE 5000

# Default command: jalankan dashboard
CMD ["python3", "dashboard.py"]

# Untuk menjalankan MPI program, override command saat docker run:
# docker run <image> mpiexec -n 2 python3 -u parallel_checkpoint_4096_final.py
