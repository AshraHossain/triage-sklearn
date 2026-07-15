FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python scripts/generate_fixtures.py

CMD ["python", "cli.py", \
     "--dossier", "fixtures/dossier.txt", \
     "--train",   "fixtures/train.csv", \
     "--test",    "fixtures/test.csv", \
     "--output",  "results/", \
     "--model",   "best", \
     "--cv",      "5", \
     "--plot", \
     "--verbose"]
