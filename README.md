# Clasificación de imágenes de aviones con una red neuronal

Trabajo de redes neuronales: se adapta el ejercicio de MNIST visto en clase a un
conjunto propio de **imágenes de aviones**, usando TensorFlow y Keras.

Todo el código está en un solo archivo: **[clasificador_aviones.ipynb](clasificador_aviones.ipynb)**

---

## Pasos para ejecutarlo

### 1. Poner las imágenes en la carpeta `data`

Una subcarpeta por cada tipo de avión. **El nombre de la subcarpeta es la
etiqueta** que aprenderá la red:

```
data/
    boeing_737/     foto1.jpg   foto2.jpg   ...
    airbus_a320/    foto1.jpg   foto2.jpg   ...
    cessna_172/     foto1.jpg   foto2.jpg   ...
```

Esas tres carpetas ya están creadas como ejemplo: se pueden renombrar o borrar y
crear las que se necesiten. Funciona con cualquier número de clases (mínimo 2) y
las imágenes pueden tener cualquier tamaño, porque el notebook las ajusta solo.

**Cuántas imágenes hacen falta:** al menos 100 por clase. Con menos de ~50 la red
memoriza las fotos en vez de aprender, y los resultados no significan nada.
Conviene que todas las clases tengan una cantidad parecida de imágenes.

**Dónde conseguirlas:** en Kaggle buscando *"aircraft classification"* o
*"military aircraft detection"*, o el conjunto **FGVC-Aircraft** de la
Universidad de Oxford (10 000 imágenes de 100 modelos de avión).

### 2. Abrir y ejecutar el notebook

Desde VS Code se abre directamente. Desde la terminal:

```bash
jupyter notebook clasificador_aviones.ipynb
```

Después se ejecutan todas las celdas en orden, de arriba abajo.

---

## Qué hace el notebook

| Celda | Tarea del enunciado |
|---|---|
| 1 | Cargar el conjunto de datos |
| 2 | Mostrar 10 imágenes de entrenamiento con su etiqueta |
| 3 | Preprocesar: normalizar los píxeles y convertir las etiquetas a one-hot |
| 4 | Construir la red: capa de entrada, capas ocultas y salida con `softmax` |
| 5 | Entrenar el modelo durante 20 épocas |
| 6 | Evaluar con el conjunto de prueba y mostrar *Accuracy* y *Loss* |
| 7 | Mostrar 20 imágenes aleatorias con el valor real y el predicho |
| 8 | Calcular y mostrar la matriz de confusión |

Las figuras se guardan automáticamente en la carpeta `resultados`:

- `1_imagenes_entrenamiento.png`
- `2_graficas_entrenamiento.png`
- `3_predicciones.png`
- `4_matriz_confusion.png`

Sirven directamente como las capturas que pide la entrega.

---

## Configuración

En la segunda celda del notebook se pueden cambiar estos valores:

```python
CARPETA_DATOS = "data"    # carpeta donde estan las imagenes
ANCHO = 96                # ancho al que se ajustan todas las imagenes
ALTO = 96                 # alto al que se ajustan todas las imagenes
EPOCAS = 20               # cuantas veces la red repasa todas las imagenes
BATCH_SIZE = 32           # cuantas imagenes procesa a la vez
```

Si el *accuracy* sale bajo, lo que más ayuda es conseguir más fotos de cada
clase. También se puede subir `EPOCAS` o aumentar `ANCHO` y `ALTO` a 128.

---

## Requisitos

Ya están instalados en este equipo:

```bash
sudo pacman -S python-tensorflow python-numpy python-matplotlib python-pillow
```

En otra máquina, con Python 3.10–3.13: `pip install -r requirements.txt`

---

## Nota sobre un detalle importante del código

Al pasar las imágenes a NumPy hay que guardar la imagen y su etiqueta **dentro
del mismo bucle**:

```python
for lote_imagenes, lote_etiquetas in datos_entrenamiento:
    lista_imagenes.append(lote_imagenes.numpy())
    lista_etiquetas.append(lote_etiquetas.numpy())
```

Si se recorren los datos dos veces por separado (una para las imágenes y otra
para las etiquetas), Keras los baraja de nuevo en cada recorrido y las etiquetas
acaban asignadas a imágenes distintas. La red entrena "bien" pero nunca supera
el porcentaje del azar. Es un error fácil de cometer y difícil de detectar,
porque el programa no da ningún error.

---

## Archivo extra (no forma parte de la entrega)

`generar_demo.py` crea imágenes sintéticas de tres tipos de avión para poder
probar el notebook sin tener fotos reales todavía:

```bash
python generar_demo.py           # crea la carpeta data_demo/
```

Después hay que cambiar `CARPETA_DATOS = "data_demo"` en el notebook. Con estas
imágenes de prueba el modelo llega al 100 % de acierto, lo que confirma que todo
el proceso funciona correctamente.
