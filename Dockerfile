# Start your image with a node base image
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive


RUN mkdir /workspace

#here create the folders you need inside the container


#RUN apt-get update && apt-get install -y openssh-server


# Install base utilities
RUN apt-get update \
    && apt-get install -y build-essential \
    && apt-get install -y wget \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update
RUN apt-get install ffmpeg -y
RUN apt-get install libsm6 -y
RUN apt-get install libxext6  -y


# Install miniconda
ENV CONDA_DIR /opt/conda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && /bin/bash ~/miniconda.sh -b -p /opt/conda

# Put conda in path so we can use conda activate
ENV PATH=$CONDA_DIR/bin:$PATH


#ARG root_password
#RUN apt-get update || echo "OK" && apt-get install -y openssh-server
#RUN mkdir /var/run/sshd
#RUN echo "root:${root_password}" | chpasswd
#RUN sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config
#RUN sed -i 's/#PasswordAuthentication yes/PasswordAuthentication yes/' /etc/ssh/sshd_config

#EXPOSE 22

# create non-root user
ARG USERNAME=clameto
ARG USER_UID=1000
ARG USER_GID=$USER_UID

RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME \
    #
    # [Optional] Add sudo support. Omit if you don't need to install software after connecting.
    && apt-get update \
    && apt-get install -y sudo \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME

# ********************************************************
# * Anything else you want to do like clean up goes here *
# ********************************************************

# [Optional] Set the default user. Omit if you want to keep the default as root.
#USER $USERNAME
#virtual display
RUN apt-get update && apt-get install -y xvfb x11-utils
ENV DISPLAY_PORT=1001



ADD environment.yaml /tmp/environment.yml
RUN /bin/bash --login

RUN /bin/bash -c " \
    /opt/conda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main ; \
    /opt/conda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r ; \
    /opt/conda/bin/conda env create -f /tmp/environment.yml "

RUN /opt/conda/bin/conda clean --all -f -y
RUN apt-get update && apt-get install -y ca-certificates \
    && update-ca-certificates \
    && rm -rf /var/lib/apt/lists/*


RUN conda info --envs
RUN conda install -n meshpad git
SHELL ["conda", "update", "-n", "base", "-c", "defaults", "conda"]
SHELL ["conda", "run", "-n", "meshpad", "/bin/bash", "-c"]
ENV CUDA_HOME=/usr/local/cuda
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"
RUN pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --extra-index-url https://download.pytorch.org/whl/cu124 --trusted-host download.pytorch.org
ADD MeshInPainting/requirements.txt /tmp/requirements.txt
#RUN pip install -r /tmp/requirements.txt
#ADD MeshInPainting/SpargeAttn /tmp/sparge_attn_install/

#WORKDIR /tmp/sparge_attn_install
#RUN python setup.py install


RUN cp sudo /opt/conda/envs/meshpad/lib/libstdc++.so.6 /lib/x86_64-linux-gnu


# set permissions for each folder created before




#delete sudo
RUN sudo chown -R $USER_UID:$USER_GID /workspace

COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 755 /usr/local/bin/entrypoint.sh

# 2. Definisci l'ENTRYPOINT
# Questo avvierà il tuo script
ENTRYPOINT ["/bin/bash", "/usr/local/bin/entrypoint.sh"]

#repeat for each folder created before

WORKDIR /workspace
#SHELL ["conda", "run", "--no-capture-output", "-n", "meshpad", "/bin/bash", "-c"]
#CMD ["/bin/bash"]


#commands on terminal to use everytime you start the docker container:
#"""
# #create the base env of conda
# eval "$(conda shell.bash hook)"
# #activate your env
# conda activate neuralblox
#"""





# ********************************************************
# python train.py configs/pointcloud/shapenet/shapenet_dynamic_3plane_final.yaml
# ********************************************************
#tensorboard
#check what PID is running on port 6006-> lsof -i:6006
#kill <PID>
#pycharm ->  tensorboard --bind_all --logdir out/pointcloud/shapenet_dynamic_3plane_final/logs
#locaalhost -> http://192.168.1.74:8083/
# ********************************************************
