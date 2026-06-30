FROM python:3.11-slim

WORKDIR /app

# libpq-dev + gcc are needed to compile psycopg2 from source
# (psycopg2-binary bundles its own libpq, but the explicit dep is safer on ARM)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libpq-dev gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p logs

# Interactive CLI - run with: docker compose run --rm app
CMD ["python", "main.py"]
