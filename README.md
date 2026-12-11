# Detector preliminar de grietas en concreto

Proyecto académico de clasificación binaria con una CNN propia. Analiza un
acercamiento de una superficie de concreto y devuelve `SIN_GRIETA` o
`CON_GRIETA`. Es una herramienta de apoyo y no sustituye una inspección
estructural profesional.

## Organización

```text
practico_redes_neuronales/
├── entrenamiento/
│   ├── entrenamiento_grietas.ipynb
│   ├── entrenamiento_grietas.py
│   └── requirements.txt
├── api/
│   ├── modelo/
│   │   └── modelo_grietas.tflite
│   ├── app.py
│   ├── requirements.txt
│   └── vercel.json
├── modelos/
│   └── modelo_grietas.keras
├── despliegue/
│   └── cloudrun/
│       └── Dockerfile
└── README.md
```

### `entrenamiento/`

Contiene el notebook explicado para Google Colab y el archivo `.py` solicitado
para la entrega. El entrenamiento usa una división estratificada de 70 % para
entrenamiento, 15 % para validación y 15 % para prueba.

### `api/`

Es el servicio que se publicará. Usa el modelo LiteRT de 4,93 MB y expone:

- `GET /`: información básica.
- `GET /health`: estado y dimensiones del modelo.
- `POST /predict`: predicción a partir de una imagen.
- `GET /docs`: documentación interactiva de FastAPI.

### `modelos/`

Conserva el modelo Keras original como respaldo académico. La API no necesita
TensorFlow completo; utiliza la copia convertida a `.tflite` que está en
`api/modelo/`.

## Resultados obtenidos

La evaluación final se realizó sobre 6.000 imágenes no utilizadas para el
entrenamiento:

- Accuracy: 99,88 %.
- Precision de `CON_GRIETA`: 99,90 %.
- Recall de `CON_GRIETA`: 99,87 %.
- F1-score: 99,88 %.
- Errores: 7 de 6.000 imágenes.

Estas métricas corresponden a imágenes del mismo dominio del dataset. En
fotografías externas se recomienda usar acercamientos bien enfocados de la
superficie; las grietas muy finas o lejanas pueden perderse al redimensionar.

## Entrenamiento

La forma recomendada es abrir
`entrenamiento/entrenamiento_grietas.ipynb` en Google Colab y ejecutar las
celdas en orden con GPU T4.

Para ejecutar el archivo obligatorio desde terminal:

```bash
cd entrenamiento
pip install -r requirements.txt
python entrenamiento_grietas.py
```

## API local

La API de producción requiere Python 3.12:

```bash
cd api
python -m venv .venv
pip install -r requirements.txt
uvicorn app:app --reload
```

Después se puede abrir `http://127.0.0.1:8000/docs`.

## API publicada

El servicio está desplegado en Vercel:

- API: <https://detector-grietas-cnn.vercel.app/>
- Estado: <https://detector-grietas-cnn.vercel.app/health>
- Documentación: <https://detector-grietas-cnn.vercel.app/docs>
- Predicción: `POST https://detector-grietas-cnn.vercel.app/predict`

### Petición en Postman

1. Método `POST`.
2. URL: `https://detector-grietas-cnn.vercel.app/predict`.
3. En **Body**, seleccionar **form-data**.
4. Crear la clave `archivo`, cambiar el tipo a **File** y elegir una imagen.
5. Enviar la petición.

Ejemplo de respuesta:

```json
{
  "archivo": "superficie.jpg",
  "clase": "CON_GRIETA",
  "confianza": 0.9742,
  "probabilidad_grieta": 0.9742,
  "umbral": 0.5,
  "recomendacion": "Se recomienda una inspección técnica de la superficie.",
  "advertencia": "Resultado preliminar; no reemplaza una inspección profesional."
}
```

Las imágenes enviadas deben pesar menos de 4 MB.

## Despliegue en Vercel

La carpeta `api/` es un proyecto FastAPI independiente preparado para Vercel.
Al importar el repositorio, se debe configurar **Root Directory** como `api`.
Vercel detectará `app.py`, instalará `requirements.txt` e incluirá el modelo de
`api/modelo/` mediante `vercel.json`.

El proyecto se encuentra desplegado y el endpoint `/health` confirma que el
modelo LiteRT está cargado con entrada `[1, 128, 128, 3]` y salida `[1, 1]`.

## Alternativa en Cloud Run

Si Vercel no acepta el binario de LiteRT, se conserva un Dockerfile como plan
alternativo:

```bash
docker build -f despliegue/cloudrun/Dockerfile -t api-grietas .
```

