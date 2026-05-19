FROM python:3.12-slim

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps directly via pip (no lockfile needed)
COPY pyproject.toml ./
RUN pip install --no-cache-dir \
    aiohttp>=3.9 \
    solana>=0.34 \
    solders>=0.21 \
    websockets>=12.0 \
    valkey>=6.0 \
    pydantic>=2.5 \
    pydantic-settings>=2.1 \
    pyyaml>=6.0 \
    python-dotenv>=1.0 \
    tenacity>=8.2 \
    yfinance>=0.2 \
    structlog>=24.1 \
    prometheus-client>=0.20

COPY . .

CMD ["python3", "-m", "src.main"]

# Note: src/main.py uses if __name__ == "__main__" guard.
# python3 -m src.main sets __name__ = "__main__" so this works correctly.
