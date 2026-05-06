# Dockerfile
# Prakshepan NL2SQL Intelligence Engine v3.1
# Internet-enabled dependency installation
# Model hosted separately on GPU server using vLLM

FROM python:3.11-slim

# --------------------------------------------------
# Python runtime settings
# --------------------------------------------------
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# --------------------------------------------------
# System dependencies
# --------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# --------------------------------------------------
# Install Python dependencies from internet
# --------------------------------------------------
COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# --------------------------------------------------
# App source code
# (full source code will also be mounted by compose)
# --------------------------------------------------
COPY . .

EXPOSE 8000

# Replace main:app if your FastAPI entrypoint differs
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]