#!/bin/bash

# Fehler sofort abfangen und Skript stoppen
set -e

PROJECT_DIR="/var/www/fractalnet"
VENV_DIR="$PROJECT_DIR/.venv"

echo "Starte Deployment..."
cd $PROJECT_DIR

# 1. Neuesten Code aus dem Git-Repository holen
echo "Ziehe aktuellen Code von Git..."
git pull origin main

# 2. Virtuelle Umgebung aktivieren & Abhängigkeiten aktualisieren
echo "Aktualisiere Python-Pakete..."
source $VENV_DIR/bin/activate
pip install -r requirements.txt

# 3. Uvicorn-Service neu starten
echo "Starte Uvicorn-Service neu..."
sudo systemctl restart fractalnet

echo "Deployment erfolgreich abgeschlossen!"
