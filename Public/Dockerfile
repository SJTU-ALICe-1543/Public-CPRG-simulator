FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

# The CPU PyTorch wheel links to the system C++ runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt ./
RUN python -m pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements-docker.txt \
    && python -c "import numpy, torch, matplotlib; assert torch.version.cuda is None, 'CPU PyTorch is required'"

COPY __init__.py env.py gnn.py mechanisms.py policies.py simulate.py ./
COPY example.py example_observation.npz replay_paper_dynamics.py plot_paper_figures.py plot_results.py environment.json ./
COPY models/ ./models/
COPY paper_data/ ./paper_data/
COPY paper_figures/ ./paper_figures/
COPY sample_data/ ./sample_data/
COPY tests/ ./tests/

RUN python simulate.py --policy all --topology all --steps 1 --output-dir /tmp/spgg-build-check \
    && rm -rf /tmp/spgg-build-check \
    && mkdir -p /app/results

ENTRYPOINT ["python", "simulate.py", "--policy", "all", "--topology", "all", "--steps", "5"]
CMD []
