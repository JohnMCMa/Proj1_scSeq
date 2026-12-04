FROM python:3.11-slim

# System deps for scientific Python
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Nextflow
ENV NEXTFLOW_HOME=/opt/nextflow
RUN curl -s https://get.nextflow.io | bash && mv nextflow /usr/local/bin/

WORKDIR /app

# Copy package metadata first for layer caching
COPY pyproject.toml setup.cfg README.md ./
COPY src/ src/

# Install the package in editable mode
RUN pip install --no-cache-dir -e .

# Copy tests and golden data
COPY tests/ tests/
COPY scripts/ scripts/

# Default command: run the golden test suite
CMD ["pytest", "tests/", "-v", "--tb=short"]