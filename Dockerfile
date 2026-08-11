FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY --from=ghcr.io/astral-sh/uv:0.12.1 /uv /uvx /bin/
RUN uv sync --frozen --no-install-project

COPY . .
RUN uv sync --frozen

RUN uv run python scripts/generate_fixtures.py

CMD ["uv", "run", "python", "cli.py", \
     "--dossier", "fixtures/dossier.txt", \
     "--train",   "fixtures/train.csv", \
     "--test",    "fixtures/test.csv", \
     "--output",  "results/", \
     "--model",   "best", \
     "--cv",      "5", \
     "--plot", \
     "--verbose"]
