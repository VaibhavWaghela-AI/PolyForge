# Start with the official NVIDIA CUDA image (Ubuntu based)
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# Set environment variables to prevent Python from buffering logs (good for Celery)
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies, Python 3.10, and Blender
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    blender \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Map python3 to python
RUN ln -s /usr/bin/python3.10 /usr/bin/python

# Copy your requirements (we will create this file next)
COPY requirements.txt .

# Install Python packages (Forcing the CUDA version of PyTorch so xformers stops complaining!)
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
RUN pip install --no-cache-dir -r requirements.txt

# Copy all your engine code into the container
COPY . /app/