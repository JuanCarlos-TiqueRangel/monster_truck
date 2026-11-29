# Jetson Orin (GPU compute capability 8.7, JetPack 6 / L4T R36.4).
# The PyTorch CUDA wheels from download.pytorch.org for arm64 are built for server GPUs (8.0, 9.0) and fail on
# Orin with "no kernel image is available for execution on the device". So the base image is a jetson-containers
# image: Ubuntu 24.04 (Python 3.12) + CUDA 12.8 + PyTorch 2.7 built for Jetson, made for JetPack 6 (L4T R36.4).
# ROS 2 Jazzy (Ubuntu 24.04) is installed on top. Run the container with:  docker run --runtime nvidia ...
# The base keeps its Python packages in a virtual environment, /opt/venv, which is first on PATH: "python3"
# and "pip" are that venv. Everything pip-installed below goes there, next to the Jetson PyTorch.
FROM dustynv/pytorch:2.7-r36.4.0-cu128-24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8
ENV ROS_DISTRO=jazzy

# jetson-containers images point pip at pypi.jetson-ai-lab.dev, which moved; use PyPI for everything else
ENV PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_EXTRA_INDEX_URL=

# Prevent JAX from preallocating most GPU memory.
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Ubuntu packages and ESP-IDF prerequisites
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gnupg \
    software-properties-common \
    python3-pip \
    python3-venv \
    nano \
    git \
    wget \
    flex \
    bison \
    gperf \
    cmake \
    ninja-build \
    ccache \
    libffi-dev \
    libssl-dev \
    dfu-util \
    libusb-1.0-0 \
    libglfw3 \
    libglew2.2 \
    libgl1 \
    libglx-mesa0 \
    libosmesa6 \
    && rm -rf /var/lib/apt/lists/*

# Install ROS 2 Jazzy Desktop (official ROS method: ros2-apt-source package sets up the repository and key)
RUN add-apt-repository -y universe \
    && ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
        | grep -F "tag_name" | awk -F\" '{print $4}') \
    && curl -L -o /tmp/ros2-apt-source.deb \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb" \
    && dpkg -i /tmp/ros2-apt-source.deb \
    && rm /tmp/ros2-apt-source.deb \
    && apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-desktop \
    ros-dev-tools \
    && rm -rf /var/lib/apt/lists/*

# Add the Espressif EIM repository BEFORE installing eim-cli
RUN echo "deb [trusted=yes] https://dl.espressif.com/dl/eim/apt/ stable main" \
        > /etc/apt/sources.list.d/espressif.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends eim-cli \
    && rm -rf /var/lib/apt/lists/*


# The base venv also sees the system Python packages, so pip would skip anything apt already installed for ROS
# (e.g. Ubuntu's matplotlib, built for numpy 1.x, which then crashes with the venv's numpy 2). Hide them from
# the venv while installing, so every package below lands in the venv; they are added back at the end.
RUN cfg="$(python3 -c 'import sys; print(sys.prefix)')/pyvenv.cfg" \
    && sed -i 's/^include-system-site-packages *= *true/include-system-site-packages = false/' "$cfg" \
    && grep -i "include-system-site-packages" "$cfg" || true

# Keep the Jetson PyTorch: pin torch (and the numpy it was built with) so no later pip install replaces them
RUN python3 -c "import importlib.metadata as m; print('torch==' + m.version('torch')); print('numpy==' + m.version('numpy'))" \
        > /etc/pip-constraints.txt \
    && cat /etc/pip-constraints.txt
ENV PIP_CONSTRAINT=/etc/pip-constraints.txt



# JAX: "jax[cuda12]" brings its own CUDA 12 libraries from pip, newer than the Jetson driver and not built for
# Jetson either. CPU JAX here; put [cuda12] back only if you need JAX on the GPU and it works.
RUN python3 -m pip install --no-cache-dir \
    jax

# psutil keeps --ignore-installed (it can clash with the Debian copy), and only psutil
RUN python3 -m pip install --no-cache-dir --ignore-installed psutil

# Install other Python packages (no --ignore-installed here: it would reinstall torch from PyPI)
RUN python3 -m pip install --no-cache-dir \
    gpytorch \
    matplotlib \
    ipympl \
    ipywidgets \
    pyserial \
    casadi \
    pymavlink \
    mujoco \
    gymnasium \
    "stable_baselines3[extra]" \
    tensorboard \
    numba \
    numba-cuda \
    pandas

# Stop the build if anything replaced the Jetson PyTorch, or if matplotlib did not land in the venv
RUN python3 -c "import importlib.metadata as m; v = 'torch==' + m.version('torch'); print(v); \
assert v in open('/etc/pip-constraints.txt').read(), 'torch was replaced by a non-Jetson build'" \
    && python3 -c "import sys, matplotlib; print(matplotlib.__file__); \
assert matplotlib.__file__.startswith(sys.prefix), 'matplotlib is not the venv copy'"

# Let the venv Python also find the Python packages ROS installed with apt (rclpy needs some of them).
# They come after the venv's own packages, so torch, numpy and matplotlib stay the venv's.
RUN echo "/usr/lib/python3/dist-packages" \
        > "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/ros_system_packages.pth"


        
# ROS workspace
WORKDIR /ros_ws

RUN echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc

CMD ["/bin/bash"]