# ¿Es un avión o no? Detector de aviones con una red neuronal

Trabajo de redes neuronales: se adapta el ejercicio de MNIST visto en clase a un
problema propio. En vez de reconocer dígitos, la red decide si una fotografía
**es un avión o no lo es**, usando TensorFlow y Keras.

Todo el código está en un solo archivo: **[clasificador_aviones.ipynb](clasificador_aviones.ipynb)**

---

## Pasos para ejecutarlo

### 1. Poner las imágenes en la carpeta `data`

Solo dos carpetas, y ya están creadas:

```
data/
    avion/       fotos de aviones de cualquier tipo
    no_avion/    fotos de cualquier otra cosa (carros, gatos, casas, personas...)
```

**Las dos reglas que importan:**

1. **Misma cantidad en las dos carpetas.** Si pones 500 aviones y 50 de otras
   cosas, la red aprende a contestar "avión" siempre y aun así acierta el 90 %.
   El *accuracy* sale altísimo y el modelo no sirve. El notebook te avisa si una
   carpeta tiene más del doble que la otra.
2. **Que `no_avion` sea variado.** Si solo pones gatos, la red aprende a
   distinguir avión de gato. Con un carro no sabrá qué hacer. Mezcla vehículos,
   animales, edificios, personas, objetos.

Al menos 100 imágenes por carpeta. Con menos de ~50 la red memoriza en vez de
aprender. Cualquier tamaño y formato: el notebook las ajusta solas.

Más detalles en [data/LEEME.txt](data/LEEME.txt).

### 2. Abrir y ejecutar el notebook

Desde VS Code se abre directamente. Necesitas el kernel de Python:

```bash
sudo pacman -S python-ipykernel
```

Después se ejecutan todas las celdas en orden, de arriba abajo.

---

## Qué hace el notebook

| Sección | Tarea del enunciado |
|---|---|
| 1 | Cargar el conjunto de datos |
| 2 | Mostrar 10 imágenes de entrenamiento con su etiqueta |
| 3 | Preprocesar: normalizar los píxeles y convertir las etiquetas a one-hot |
| 4 | Construir la red: capa de entrada, capas ocultas y salida con `softmax` |
| 5 | Entrenar el modelo durante 20 épocas |
| 6 | Evaluar con el conjunto de prueba y mostrar *Accuracy* y *Loss* |
| 7 | Mostrar 20 imágenes aleatorias con el valor real y el predicho |
| 8 | Calcular y mostrar la matriz de confusión |
| 9 | Probar el modelo con una foto nueva |

Las figuras se guardan solas en `resultados`:

- `1_imagenes_entrenamiento.png`
- `2_graficas_entrenamiento.png`
- `3_predicciones.png`
- `4_matriz_confusion.png`

Sirven directamente como las capturas que pide la entrega.

### La sección 9: probar con una foto cualquiera

Es la parte que mejor demuestra que el modelo funciona. Copias una foto junto al
notebook, pones su nombre en `RUTA_IMAGEN` y te dice **SÍ ES UN AVIÓN** o
**NO ES UN AVIÓN** con el porcentaje de seguridad. Ideal para probar con un
gato, un carro o lo que sea.

---

## Configuración

En la celda de configuración se pueden cambiar estos valores:

```python
CARPETA_DATOS = "data"    # carpeta donde estan las imagenes
ANCHO = 96                # ancho al que se ajustan todas las imagenes
ALTO = 96                 # alto al que se ajustan todas las imagenes
EPOCAS = 20               # cuantas veces la red repasa todas las imagenes
BATCH_SIZE = 32           # cuantas imagenes procesa a la vez
```

Si el *accuracy* sale bajo, lo que más ayuda es conseguir más fotos y más
variadas en `no_avion`. También se puede subir `EPOCAS` o poner `ANCHO` y `ALTO`
en 128.

---

## Usarlo en Google Colab

El mismo notebook funciona en Colab sin cambios. La primera celda detecta sola
dónde se está ejecutando.

1. Comprime la carpeta de imágenes: `zip -r data.zip data`
2. Sube el notebook a [colab.research.google.com](https://colab.research.google.com)
3. Activa la GPU: `Entorno de ejecución` → `Cambiar tipo de entorno de ejecución` → **GPU**
4. Ejecuta la primera celda y elige el `data.zip`
5. Ejecuta el resto

Para bajar las figuras: panel izquierdo → icono de carpeta → `resultados` →
clic derecho → `Descargar`.

---

## Requisitos

Ya instalados en este equipo, salvo el kernel:

```bash
sudo pacman -S python-tensorflow python-numpy python-matplotlib python-pillow python-ipykernel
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

## Contenido del repositorio

| Archivo | Qué es |
|---|---|
| `clasificador_aviones.ipynb` | Todo el trabajo: código, explicaciones y resultados |
| `data/avion/` y `data/no_avion/` | Las imágenes |
| `resultados/` | Figuras que genera el notebook, para las capturas |
| `README.md` | Este archivo |
| `requirements.txt` | Dependencias, por si se ejecuta en otra máquina |
