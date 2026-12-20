FROM python:3.10-slim

# Installieren wir die Systemabhängigkeiten für die Arbeit mit Bildern (falls Pillow benötigt wird).
RUN apt-get update && apt-get install -y --no-install-recommends \
build-essential \
&& rm -rf /var/lib/apt/lists/*

# Einrichten eines Arbeitsverzeichnisses innerhalb des Containers
WORKDIR /app

# Wir kopieren und installieren nur die Caching-Abhängigkeiten für diese Docker-Schicht.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Wir kopieren die Serverdatei und das kompilierte INT8-Modell selbst.
COPY server.py .
COPY onnx_models/fractal_net_int8.onnx ./onnx_models/fractal_net_int8.onnx

# Optimierung der Python-Performance in Docker (Deaktivierung der Protokollpufferung)
ENV PYTHONUNBUFFERED=1

# Wir öffnen den Port, auf dem unser Webserver laufen soll.
EXPOSE 8000

# Anleitung zum Starten des uvicorn-Servers
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
