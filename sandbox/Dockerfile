# Image used to run a repository's tests in isolation (no network, limited CPU and memory).
# Week 1 only needs pytest. Later you'll install each repo's own dependencies here.
FROM python:3.12-slim
RUN pip install --no-cache-dir "pytest>=8,<9"
ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
