FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

COPY requirements-docker.txt ./
RUN python -m pip install --no-cache-dir -r requirements-docker.txt

COPY plot_paper_figures.py ./
COPY paper_data/ ./paper_data/
COPY paper_figures/ ./paper_figures/

RUN python plot_paper_figures.py --figure m1 --output-dir /tmp/spgg-build-check \
    && rm -rf /tmp/spgg-build-check \
    && mkdir -p /app/results

ENTRYPOINT ["python", "plot_paper_figures.py"]
CMD ["--figure", "all"]
