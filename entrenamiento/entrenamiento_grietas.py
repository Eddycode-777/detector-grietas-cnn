"""Entrenamiento y evaluación de una CNN para detectar grietas en concreto.

Uso en Google Colab o local:
    python entrenamiento_grietas.py

Si el dataset ya está descargado:
    python entrenamiento_grietas.py --dataset-dir /ruta/al/dataset

El dataset esperado contiene dos carpetas: Negative (sin grieta) y
Positive (con grieta). Si no se indica una ruta, se descarga desde Kaggle.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models


SEED = 42
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 30
UMBRAL = 0.5
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp"}
NOMBRES_CLASES = ["SIN_GRIETA", "CON_GRIETA"]


def configurar_reproducibilidad(seed: int = SEED) -> None:
    """Fija semillas para que los resultados sean reproducibles."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def descargar_dataset() -> Path:
    """Descarga el dataset público Surface Crack Detection desde Kaggle."""
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "Falta kagglehub. Instálelo con: pip install kagglehub"
        ) from exc

    ruta = kagglehub.dataset_download("arunrk7/surface-crack-detection")
    return Path(ruta)


def localizar_carpeta_clases(ruta_base: Path) -> Path:
    """Encuentra la carpeta que contiene directamente Positive y Negative."""
    ruta_base = ruta_base.expanduser().resolve()
    if not ruta_base.exists():
        raise FileNotFoundError(f"No existe la ruta del dataset: {ruta_base}")

    # os.walk permite detener la búsqueda apenas encuentra ambas carpetas.
    # Evitamos rglob("*"), que enumeraría primero las 40.000 imágenes.
    for raiz, directorios, _ in os.walk(ruta_base):
        nombres = {nombre.lower() for nombre in directorios}
        if {"positive", "negative"}.issubset(nombres):
            return Path(raiz)

    raise FileNotFoundError(
        "No se encontraron las carpetas Positive y Negative dentro de "
        f"{ruta_base}"
    )


def cargar_rutas_y_etiquetas(carpeta_datos: Path) -> tuple[np.ndarray, np.ndarray]:
    """Crea arreglos de rutas y etiquetas: Negative=0, Positive=1."""
    rutas: list[str] = []
    etiquetas: list[int] = []

    for nombre_carpeta, etiqueta in (("Negative", 0), ("Positive", 1)):
        carpeta = carpeta_datos / nombre_carpeta
        if not carpeta.exists():
            # Admite variantes en minúsculas/mayúsculas.
            coincidencias = [
                p for p in carpeta_datos.iterdir()
                if p.is_dir() and p.name.lower() == nombre_carpeta.lower()
            ]
            if not coincidencias:
                raise FileNotFoundError(f"Falta la carpeta {nombre_carpeta}")
            carpeta = coincidencias[0]

        # En este dataset las imágenes están directamente en cada carpeta.
        # Solo usamos una búsqueda recursiva como respaldo.
        imagenes = sorted(
            str(p) for p in carpeta.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONES
        )
        if not imagenes:
            imagenes = sorted(
                str(p) for p in carpeta.rglob("*")
                if p.is_file() and p.suffix.lower() in EXTENSIONES
            )
        rutas.extend(imagenes)
        etiquetas.extend([etiqueta] * len(imagenes))

    if not rutas:
        raise RuntimeError("No se encontraron imágenes válidas en el dataset.")

    return np.asarray(rutas), np.asarray(etiquetas, dtype=np.int32)


def dividir_datos(
    rutas: np.ndarray,
    etiquetas: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Divide de forma estratificada en 70 % train, 15 % val y 15 % test."""
    x_train, x_temp, y_train, y_temp = train_test_split(
        rutas,
        etiquetas,
        test_size=0.30,
        stratify=etiquetas,
        random_state=SEED,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=SEED,
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def decodificar_imagen(ruta: tf.Tensor, etiqueta: tf.Tensor):
    """Lee, convierte a RGB, redimensiona y normaliza una imagen."""
    contenido = tf.io.read_file(ruta)
    imagen = tf.io.decode_image(contenido, channels=3, expand_animations=False)
    imagen.set_shape([None, None, 3])
    imagen = tf.image.resize(imagen, IMG_SIZE)
    imagen = tf.cast(imagen, tf.float32) / 255.0
    return imagen, tf.cast(etiqueta, tf.float32)


def crear_dataset_tf(
    rutas: np.ndarray,
    etiquetas: np.ndarray,
    entrenamiento: bool,
) -> tf.data.Dataset:
    """Construye un pipeline tf.data eficiente sin cargar todo en memoria."""
    dataset = tf.data.Dataset.from_tensor_slices((rutas, etiquetas))
    if entrenamiento:
        dataset = dataset.shuffle(
            buffer_size=min(len(rutas), 5000),
            seed=SEED,
            reshuffle_each_iteration=True,
        )
    dataset = dataset.map(decodificar_imagen, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    return dataset.prefetch(tf.data.AUTOTUNE)


def construir_modelo() -> tf.keras.Model:
    """Crea una CNN propia para clasificación binaria."""
    aumento_datos = models.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
        ],
        name="aumento_datos",
    )

    modelo = models.Sequential(
        [
            layers.Input(shape=(*IMG_SIZE, 3)),
            aumento_datos,
            layers.Conv2D(32, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.10),
            layers.Conv2D(64, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.15),
            layers.Conv2D(128, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.20),
            layers.Conv2D(128, 3, padding="same", use_bias=False),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.50),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="cnn_detector_grietas",
    )
    return modelo


def compilar_modelo(modelo: tf.keras.Model) -> None:
    """Configura optimizador, pérdida y métricas del problema binario."""
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )


def crear_callbacks(salida: Path) -> list[tf.keras.callbacks.Callback]:
    """Evita sobreajuste, ajusta el learning rate y guarda el mejor modelo."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=salida / "mejor_modelo_grietas.keras",
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]


def graficar_historial(historial: tf.keras.callbacks.History, salida: Path) -> None:
    """Grafica y guarda las curvas de accuracy y loss."""
    epocas = range(1, len(historial.history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epocas, historial.history["accuracy"], label="Entrenamiento")
    axes[0].plot(epocas, historial.history["val_accuracy"], label="Validación")
    axes[0].set_title("Precisión durante el entrenamiento")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epocas, historial.history["loss"], label="Entrenamiento")
    axes[1].plot(epocas, historial.history["val_loss"], label="Validación")
    axes[1].set_title("Pérdida durante el entrenamiento")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Binary crossentropy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(salida / "curvas_aprendizaje.png", dpi=150, bbox_inches="tight")
    plt.show()


def evaluar_modelo(
    modelo: tf.keras.Model,
    test_ds: tf.data.Dataset,
    salida: Path,
) -> dict[str, float]:
    """Evalúa una sola vez sobre test y guarda métricas y matriz de confusión."""
    resultados_keras = modelo.evaluate(test_ds, verbose=1, return_dict=True)
    y_true = np.concatenate([y.numpy() for _, y in test_ds]).astype(int)
    y_prob = modelo.predict(test_ds, verbose=1).ravel()
    y_pred = (y_prob >= UMBRAL).astype(int)

    matriz = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matriz.ravel()
    especificidad = tn / (tn + fp) if (tn + fp) else 0.0

    metricas = {
        "loss": float(resultados_keras["loss"]),
        "accuracy": float(resultados_keras["accuracy"]),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_prob)),
        "especificidad": float(especificidad),
        "umbral": UMBRAL,
        "imagenes_test": int(len(y_true)),
    }

    print("\nREPORTE DE CLASIFICACIÓN - CONJUNTO DE PRUEBA")
    print("=" * 60)
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=NOMBRES_CLASES,
            digits=4,
            zero_division=0,
        )
    )
    print(f"Verdaderos negativos: {tn}")
    print(f"Falsos positivos:     {fp}")
    print(f"Falsos negativos:     {fn}")
    print(f"Verdaderos positivos: {tp}")
    print(f"Especificidad:         {especificidad:.4f}")

    with (salida / "metricas_test.json").open("w", encoding="utf-8") as archivo:
        json.dump(metricas, archivo, indent=2, ensure_ascii=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=NOMBRES_CLASES,
        yticklabels=NOMBRES_CLASES,
        ax=axes[0],
    )
    axes[0].set_title("Matriz de confusión (cantidades)")
    axes[0].set_xlabel("Predicción")
    axes[0].set_ylabel("Clase real")

    matriz_norm = confusion_matrix(y_true, y_pred, labels=[0, 1], normalize="true")
    sns.heatmap(
        matriz_norm,
        annot=True,
        fmt=".1%",
        cmap="Blues",
        cbar=False,
        xticklabels=NOMBRES_CLASES,
        yticklabels=NOMBRES_CLASES,
        ax=axes[1],
    )
    axes[1].set_title("Matriz de confusión (% por clase real)")
    axes[1].set_xlabel("Predicción")
    axes[1].set_ylabel("Clase real")

    plt.tight_layout()
    fig.savefig(salida / "matriz_confusion.png", dpi=150, bbox_inches="tight")
    plt.show()
    return metricas


def leer_argumentos() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Ruta al dataset. Si se omite, se descarga desde Kaggle.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("resultados"),
        help="Carpeta donde se guardarán el modelo, gráficas y métricas.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Número máximo de épocas (por defecto: {EPOCHS}).",
    )
    return parser.parse_args()


def main() -> None:
    args = leer_argumentos()
    configurar_reproducibilidad()

    salida = args.output_dir.expanduser().resolve()
    salida.mkdir(parents=True, exist_ok=True)

    ruta_base = args.dataset_dir if args.dataset_dir else descargar_dataset()
    carpeta_datos = localizar_carpeta_clases(Path(ruta_base))
    rutas, etiquetas = cargar_rutas_y_etiquetas(carpeta_datos)

    print(f"Dataset localizado en: {carpeta_datos}")
    print(f"Total de imágenes: {len(rutas)}")
    print(f"SIN_GRIETA: {(etiquetas == 0).sum()}")
    print(f"CON_GRIETA: {(etiquetas == 1).sum()}")

    train, val, test = dividir_datos(rutas, etiquetas)
    print(f"Entrenamiento: {len(train[0])}")
    print(f"Validación:    {len(val[0])}")
    print(f"Prueba:        {len(test[0])}")

    train_ds = crear_dataset_tf(*train, entrenamiento=True)
    val_ds = crear_dataset_tf(*val, entrenamiento=False)
    test_ds = crear_dataset_tf(*test, entrenamiento=False)

    modelo = construir_modelo()
    compilar_modelo(modelo)
    modelo.summary()

    historial = modelo.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=crear_callbacks(salida),
        verbose=1,
    )

    graficar_historial(historial, salida)
    metricas = evaluar_modelo(modelo, test_ds, salida)

    ruta_modelo = salida / "modelo_grietas.keras"
    modelo.save(ruta_modelo)
    with (salida / "clases.json").open("w", encoding="utf-8") as archivo:
        json.dump({"0": NOMBRES_CLASES[0], "1": NOMBRES_CLASES[1]}, archivo, indent=2)

    print("\nEntrenamiento terminado correctamente.")
    print(f"Modelo guardado en: {ruta_modelo}")
    print(f"Recall de grietas en test: {metricas['recall']:.2%}")
    print(f"F1-score de grietas en test: {metricas['f1_score']:.2%}")


if __name__ == "__main__":
    main()
