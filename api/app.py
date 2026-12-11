"""API pública del clasificador de grietas usando LiteRT.

Ejecución local desde esta carpeta:
    uvicorn app:app --reload
"""

from __future__ import annotations

import io
import threading
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError


IMG_SIZE = (128, 128)
UMBRAL = 0.5
# Vercel acepta 4.5 MB por petición; dejamos margen para multipart/form-data.
MAX_IMAGE_BYTES = 4 * 1024 * 1024
TIPOS_PERMITIDOS = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
MODELO_PATH = Path(__file__).resolve().parent / "modelo" / "modelo_grietas.tflite"


if not MODELO_PATH.exists():
    raise RuntimeError(f"No se encontró el modelo: {MODELO_PATH}")

# El intérprete se crea una sola vez por instancia del servicio.
interprete = Interpreter(model_path=str(MODELO_PATH), num_threads=2)
interprete.allocate_tensors()
entrada = interprete.get_input_details()[0]
salida = interprete.get_output_details()[0]

# Un intérprete no debe ser invocado simultáneamente desde varios hilos.
bloqueo_inferencia = threading.Lock()


app = FastAPI(
    title="API de detección preliminar de grietas",
    description=(
        "Clasifica un acercamiento de una superficie de concreto como "
        "SIN_GRIETA o CON_GRIETA. No reemplaza una inspección profesional."
    ),
    version="1.0.0",
)


def preparar_imagen(contenido: bytes) -> np.ndarray:
    """Convierte una imagen al mismo formato utilizado durante el entrenamiento."""
    try:
        with Image.open(io.BytesIO(contenido)) as imagen:
            imagen = ImageOps.exif_transpose(imagen).convert("RGB")
            imagen = imagen.resize(
                (IMG_SIZE[1], IMG_SIZE[0]),
                resample=Image.Resampling.BILINEAR,
            )
            arreglo = np.asarray(imagen, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="El archivo no es una imagen válida.") from exc

    return np.expand_dims(arreglo, axis=0).astype(np.float32)


def ejecutar_inferencia(lote: np.ndarray) -> float:
    """Ejecuta LiteRT de forma segura y devuelve la probabilidad de grieta."""
    if tuple(lote.shape) != tuple(entrada["shape"]):
        raise RuntimeError(
            f"Forma de entrada inválida: {lote.shape}; se esperaba {entrada['shape']}"
        )

    with bloqueo_inferencia:
        interprete.set_tensor(entrada["index"], lote)
        interprete.invoke()
        resultado = interprete.get_tensor(salida["index"])
    return float(resultado.reshape(-1)[0])


@app.get("/")
def inicio() -> dict[str, str]:
    return {
        "servicio": "Detector preliminar de grietas en concreto",
        "estado": "activo",
        "documentacion": "/docs",
        "endpoint": "POST /predict",
    }


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "estado": "ok",
        "modelo": MODELO_PATH.name,
        "entrada": [int(valor) for valor in entrada["shape"]],
        "salida": [int(valor) for valor in salida["shape"]],
    }


@app.post("/predict")
async def predecir(archivo: UploadFile = File(...)) -> dict[str, object]:
    """Recibe una imagen y devuelve clase, confianza y probabilidad de grieta."""
    if archivo.content_type not in TIPOS_PERMITIDOS:
        raise HTTPException(
            status_code=415,
            detail="Formato no permitido. Use una imagen JPG, PNG, WEBP o BMP.",
        )

    contenido = await archivo.read()
    if not contenido:
        raise HTTPException(status_code=400, detail="El archivo está vacío.")
    if len(contenido) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="La imagen supera el límite permitido de 4 MB.",
        )

    probabilidad_grieta = ejecutar_inferencia(preparar_imagen(contenido))

    if probabilidad_grieta >= UMBRAL:
        clase = "CON_GRIETA"
        confianza = probabilidad_grieta
        recomendacion = "Se recomienda una inspección técnica de la superficie."
    else:
        clase = "SIN_GRIETA"
        confianza = 1.0 - probabilidad_grieta
        recomendacion = "No se detectó una grieta visible en este acercamiento."

    return {
        "archivo": archivo.filename,
        "clase": clase,
        "confianza": round(confianza, 4),
        "probabilidad_grieta": round(probabilidad_grieta, 4),
        "umbral": UMBRAL,
        "recomendacion": recomendacion,
        "advertencia": "Resultado preliminar; no reemplaza una inspección profesional.",
    }

