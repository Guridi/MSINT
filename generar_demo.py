#!/usr/bin/env python3
"""
Generador de datos de DEMOSTRACION.

Crea siluetas sinteticas de tres tipos de aeronave dentro de 'data_demo/' para
poder probar el pipeline completo (carga, entrenamiento, evaluacion, matriz de
confusion) ANTES de tener las fotografias reales.

    python generar_demo.py
    python clasificador_aviones.py --datos data_demo --epocas 15

Cuando ya tengas tus imagenes reales, copialas en 'data/' y ejecuta
'python clasificador_aviones.py' sin argumentos. Este script no es necesario
para la entrega; solo sirve para verificar que todo funciona.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

TAMANO = 128            # lado de las imagenes generadas, en pixeles
CLASES = ("avion_comercial", "avion_caza", "avioneta_helice")


# ---------------------------------------------------------------------------
# Siluetas: cada funcion devuelve poligonos en coordenadas normalizadas [-1, 1]
# ---------------------------------------------------------------------------

def _silueta_comercial(rng):
    """Fuselaje largo, alas en flecha y cola alta: avion de linea."""
    largo = rng.uniform(0.75, 0.95)
    envergadura = rng.uniform(0.55, 0.75)
    return [
        # fuselaje
        [(-largo, 0.0), (-largo * 0.72, -0.10), (largo * 0.80, -0.09),
         (largo, 0.0), (largo * 0.80, 0.09), (-largo * 0.72, 0.10)],
        # ala izquierda (en flecha hacia atras)
        [(0.10, -0.05), (-0.32, -envergadura), (-0.52, -envergadura), (-0.05, -0.05)],
        # ala derecha
        [(0.10, 0.05), (-0.32, envergadura), (-0.52, envergadura), (-0.05, 0.05)],
        # estabilizadores horizontales
        [(-largo * 0.80, -0.04), (-largo, -0.26), (-largo * 1.02, -0.26), (-largo * 0.92, -0.04)],
        [(-largo * 0.80, 0.04), (-largo, 0.26), (-largo * 1.02, 0.26), (-largo * 0.92, 0.04)],
        # deriva vertical vista en planta
        [(-largo * 0.78, -0.03), (-largo * 1.05, -0.03), (-largo * 1.05, 0.03), (-largo * 0.78, 0.03)],
    ]


def _silueta_caza(rng):
    """Fuselaje corto y ala en delta: caza militar."""
    largo = rng.uniform(0.70, 0.88)
    delta = rng.uniform(0.42, 0.58)
    return [
        # fuselaje afilado
        [(largo, 0.0), (0.15, -0.11), (-largo, -0.13), (-largo, 0.13), (0.15, 0.11)],
        # ala delta izquierda
        [(0.30, -0.07), (-0.62, -delta), (-largo, -delta * 0.92), (-0.55, -0.09)],
        # ala delta derecha
        [(0.30, 0.07), (-0.62, delta), (-largo, delta * 0.92), (-0.55, 0.09)],
        # canards
        [(0.55, -0.08), (0.28, -0.30), (0.14, -0.28), (0.42, -0.08)],
        [(0.55, 0.08), (0.28, 0.30), (0.14, 0.28), (0.42, 0.08)],
    ]


def _silueta_avioneta(rng):
    """Fuselaje corto, ala recta ancha y helice frontal: avioneta ligera."""
    largo = rng.uniform(0.60, 0.78)
    envergadura = rng.uniform(0.68, 0.88)
    return [
        # fuselaje
        [(largo, 0.0), (largo * 0.85, -0.11), (-largo, -0.07), (-largo, 0.07), (largo * 0.85, 0.11)],
        # ala recta (sin flecha), rasgo distintivo frente a las otras clases
        [(0.34, -0.06), (0.34, -envergadura), (0.10, -envergadura), (0.10, -0.06)],
        [(0.34, 0.06), (0.34, envergadura), (0.10, envergadura), (0.10, 0.06)],
        # empenaje
        [(-largo * 0.78, -0.05), (-largo * 1.02, -0.30), (-largo * 1.14, -0.30), (-largo * 0.96, -0.05)],
        [(-largo * 0.78, 0.05), (-largo * 1.02, 0.30), (-largo * 1.14, 0.30), (-largo * 0.96, 0.05)],
        # disco de la helice
        [(largo * 1.02, -0.34), (largo * 1.10, -0.34), (largo * 1.10, 0.34), (largo * 1.02, 0.34)],
    ]


GENERADORES = {
    "avion_comercial": _silueta_comercial,
    "avion_caza": _silueta_caza,
    "avioneta_helice": _silueta_avioneta,
}


# ---------------------------------------------------------------------------
# Composicion de la imagen
# ---------------------------------------------------------------------------

def _fondo(rng) -> Image.Image:
    """Cielo con degradado vertical, tono aleatorio y algo de ruido."""
    arriba = np.array([rng.integers(70, 130), rng.integers(130, 180), rng.integers(190, 240)])
    abajo = np.array([rng.integers(180, 235), rng.integers(200, 240), rng.integers(225, 255)])

    mezcla = np.linspace(0.0, 1.0, TAMANO)[:, None, None]
    lienzo = arriba[None, None, :] * (1 - mezcla) + abajo[None, None, :] * mezcla
    lienzo = np.repeat(lienzo, TAMANO, axis=1)
    lienzo += rng.normal(0, 7, size=lienzo.shape)

    return Image.fromarray(np.clip(lienzo, 0, 255).astype("uint8"), "RGB")


def _transformar(punto, escala, angulo, centro):
    """Escala, rota y traslada un punto normalizado a coordenadas de pixel."""
    x, y = punto[0] * escala, punto[1] * escala
    cos_a, sin_a = math.cos(angulo), math.sin(angulo)
    return (centro[0] + x * cos_a - y * sin_a, centro[1] + x * sin_a + y * cos_a)


def generar_imagen(clase: str, rng) -> Image.Image:
    """Dibuja una aeronave de la clase indicada sobre un fondo de cielo."""
    imagen = _fondo(rng)
    dibujo = ImageDraw.Draw(imagen)

    escala = TAMANO * rng.uniform(0.27, 0.36)
    angulo = rng.uniform(-0.45, 0.45)
    centro = (TAMANO / 2 + rng.uniform(-9, 9), TAMANO / 2 + rng.uniform(-9, 9))

    gris = int(rng.integers(25, 105))
    color = (gris + int(rng.integers(-12, 13)),
             gris + int(rng.integers(-12, 13)),
             gris + int(rng.integers(-8, 22)))
    color = tuple(int(np.clip(c, 0, 255)) for c in color)

    for poligono in GENERADORES[clase](rng):
        dibujo.polygon([_transformar(p, escala, angulo, centro) for p in poligono],
                       fill=color)

    if rng.random() < 0.5:
        imagen = imagen.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    return imagen


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera imagenes sinteticas de aviones.")
    parser.add_argument("--salida", default="data_demo", help="carpeta de destino")
    parser.add_argument("--por-clase", type=int, default=250,
                        help="numero de imagenes por clase")
    parser.add_argument("--semilla", type=int, default=7)
    args = parser.parse_args()

    raiz = Path(args.salida)
    rng = np.random.default_rng(args.semilla)

    print(f"Generando {args.por_clase} imagenes por clase en '{raiz}/'...")
    for clase in CLASES:
        destino = raiz / clase
        destino.mkdir(parents=True, exist_ok=True)
        for i in range(args.por_clase):
            generar_imagen(clase, rng).save(destino / f"{clase}_{i:04d}.jpg", quality=92)
        print(f"  {clase:<20} -> {args.por_clase} imagenes en {destino}/")

    print(f"\nListo. Total: {args.por_clase * len(CLASES)} imagenes.")
    print(f"Prueba el pipeline con:\n    python clasificador_aviones.py --datos {raiz} --epocas 15")


if __name__ == "__main__":
    main()
