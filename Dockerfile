FROM docker.io/nvidia/cuda:12.0.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Installation of Miniconda
ENV CONDA_DIR=/opt/conda
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p $CONDA_DIR && \
    rm /tmp/miniconda.sh

ENV PATH=$CONDA_DIR/bin:$PATH
RUN conda init bash

RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# Configure Work Folder
WORKDIR /app

# 1. COPY the file environment.yaml from your PC to the container
# Note: the file must be in the same folder as the Dockerfile on your PC
COPY environment.yaml .


# 2. CREATE the Conda environment from YAML file
# Add "Clean-afy Conda" to finally remove temporary packages and reduce image size
RUN conda env create -f environment.yaml -n meshpad && conda clean -afy
RUN /opt/conda/envs/meshpad/bin/pip install --no-cache-dir \
    --default-timeout=1000 torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --extra-index-url https://download.pytorch.org/whl/cu124 --trusted-host download.pytorch.org \
    ninja scipy pyrender scikit-image omegaconf datasets timm wandb opencv-python peft
# 3. Automatic activation of the environment at each terminal opening
RUN echo "conda activate meshpad" >> ~/.bashrc

CMD ["bash"]