import io
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, File, UploadFile, HTTPException
import numpy as np
import onnxruntime as ort
from PIL import Image

app = FastAPI(title="Adaptiver Fractal-Server", description="Hochleistungsfähige API für das INT8-Modell mit Multithreading auf der CPU")

# Globale Variablen für Sitzung und Thread-Pool
ort_session = None
thread_pool = None

MODEL_PATH = "onnx_models/fractal_net_int8.onnx"

@app.on_event("startup")
async def startup_event():
    global ort_session, thread_pool

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Für den Pfad {MODEL_PATH} wurde kein quantisiertes Modell gefunden")

    # ONNX Runtime Asynchrone Multithreading-Konfiguration für CPU
    opts = ort.SessionOptions()

    # 1. Wir legen die Anzahl der Threads für parallele Berechnungen innerhalb einer Schicht fest.
    # Optimal: Stellen Sie den Wert gleich der Anzahl der physischen Kerne Ihres Prozessors ein.
    opts.intra_op_num_threads = os.cpu_count()

    # 2. Wir legen die Anzahl der Threads für die gleichzeitige Ausführung unabhängiger Schichten fest.
    opts.inter_op_num_threads = 2

    # Intensiver Graphoptimierungsmodus
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # Die Sitzung wird ausschließlich auf der CPU initialisiert.
    ort_session = ort.InferenceSession(
        MODEL_PATH,
        sess_options=opts,
        providers=['CPUExecutionProvider']
    )

    # Erstellen Sie einen Thread-Pool, um synchrone CPU-Berechnungen aus der asynchronen FastAPI-Hauptschleife auszulagern.
    thread_pool = ThreadPoolExecutor(max_workers=os.cpu_count())
    print(f"Server gestartet. ONNX CPU-Thread-Konfiguration: {opts.intra_op_num_threads}")


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Synchrone Bildvorverarbeitung mit Pillow und NumPy."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img = img.resize((128, 128))

        # Wir wandeln es in ein Array um und normalisieren es (genau wie beim Training).
        img_array = np.array(img).astype(np.float32) / 255.0

        # ImageNet-Standardisierung: (X - mean) / std
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_array = (img_array - mean) / std

        # Ändern wir die Dimension von [H, W, C] in [C, H, W] und fügen Sie die Chargengröße [1, C, H, W] hinzu.
        img_array = np.transpose(img_array, (2, 0, 1))
        img_array = np.expand_dims(img_array, axis=0)
        return img_array
    except Exception as e:
        raise ValueError(f"Fehler bei der Bilddekoration: {str(e)}")


def run_inference(input_tensor: np.ndarray):
    """Synchrone Ausführung von Berechnungen in ONNX Runtime."""
    input_name = ort_session.get_inputs()[0].name
    outputs = ort_session.run(None, {input_name: input_tensor})
    return outputs


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Asynchroner Endpunkt zur Verarbeitung eingehender Dateien."""
    # Dateiformatvalidierung
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(status_code=400, detail="Zulässig sind nur die Dateiformate JPEG und PNG.")

    # Asynchrones Lesen von Bytes aus dem Netzwerk
    image_bytes = await file.read()

    loop = asyncio.get_event_loop()
    try:
        # Wir verlagern aufwändige Vorverarbeitungsprozesse in einen separaten Thread, um die asynchrone Schleife nicht zu blockieren.
        input_tensor = await loop.run_in_executor(thread_pool, preprocess_image, image_bytes)

        # Wir verlagern die mathematische Inferenz des Modells in den Thread-Pool.
        outputs = await loop.run_in_executor(thread_pool, run_inference, input_tensor)

        logits, fractal_weights = outputs[0], outputs[1]

        # Berechnung der endgültigen Klasse und Wahrscheinlichkeiten mit Softmax in NumPy
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probabilities = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        predicted_class = int(np.argmax(probabilities, axis=1)[0])

        # Eine strukturierte Antwort zurückgeben
        return {
            "status": "success",
            "predicted_class": predicted_class,
            "probabilities": probabilities[0].tolist(),
            "fractal_router_weights": fractal_weights[0].tolist()
        }

    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Interner Serverfehler beim Ableiten: {str(e)}")


@app.on_event("shutdown")
async def shutdown_event():
    # Den Thread-Pool beim Serverstopp ordnungsgemäß schließen.
    global thread_pool
    if thread_pool:
        thread_pool.shutdown()
        print("Der Server-Threadpool wurde erfolgreich geschlossen.")
