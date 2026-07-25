FROM pytorch/pytorch:2.2.1-cuda12.1-cudnn8-runtime

# Use Tsinghua apt mirror
RUN sed -i 's@//.*archive.ubuntu.com@//mirrors.tuna.tsinghua.edu.cn@g' /etc/apt/sources.list && \
    apt-get clean && apt-get update && apt-get install -y \
    curl \
    vim \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Use Tsinghua PyPI mirror
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# Copy qlib source (pre-cloned from Gitee with correct commit)
COPY qlib /workspace/qlib

WORKDIR /workspace/qlib

RUN python -m pip install --upgrade cython
RUN SETUPTOOLS_SCM_PRETEND_VERSION=0.9.8 python -m pip install -e .

RUN pip install catboost
RUN pip install xgboost
RUN pip install tables
