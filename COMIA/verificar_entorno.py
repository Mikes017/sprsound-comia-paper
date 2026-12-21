"""Comprueba, antes de una corrida larga en otra computadora, que el entorno da exactamente los mismos números que la
caché ya calculada. Si no, los pliegues nuevos no serían comparables con los guardados.

    python verificar_entorno.py

1. Versiones de las librerías contra requirements-comia.txt.
2. Que el dataset esté donde comia.py lo busca.
3. Regresión logística, pliegue externo 1 del paso D: búsqueda completa (11 valores de C) y probabilidades.
4. Gradient Boosting, pliegue externo 1 del paso D: la combinación elegida, con los mismos 3 pliegues internos.

Tarda uno o dos minutos.
"""
import os, sys, time
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

import comia as C

problemas = []

print("1. Versiones")
req = Path(__file__).resolve().parent.parent / "requirements-comia.txt"
for linea in req.read_text(encoding="utf-8").splitlines():
    if "==" not in linea or linea.startswith("#"):
        continue
    paquete, esperada = linea.split("#")[0].strip().split("==")
    try:
        actual = version(paquete)
    except Exception:
        actual = "no instalado"
    marca = "ok" if actual == esperada else "DISTINTA"
    print(f"   {paquete:14s} esperada {esperada:10s} instalada {actual:12s} {marca}")
    if actual != esperada:
        problemas.append(f"{paquete} {actual} (se esperaba {esperada})")
print(f"   python {sys.version.split()[0]} (se usó 3.11.7)")

print("2. Dataset")
ok_datos = all((C.DATOS / carpeta).exists() for par in C.CONJUNTOS.values() for carpeta in par)
print(f"   {C.DATOS} -> {'encontrado' if ok_datos else 'NO ENCONTRADO'}")
if not ok_datos:
    problemas.append("no se encontró el dataset: define SPRSOUND_DATOS con la ruta de SPRSound-main")

tabla = pd.read_csv(C.RESULTADOS / "particiones_entrenamiento.csv")
y = tabla.clase.map({c: i for i, c in enumerate(C.CLASES)}).values
externos, internos, _, _ = C.leer_particiones(tabla, tabla)
X = C.guardado("X_corregida_entrenamiento", None)
X = X.values if hasattr(X, "values") else X
a, b = externos[0]

print("3. Regresión logística, búsqueda completa en el pliegue 1")
t0 = time.time()
bus = C.buscar("Regresión logística", X[a], y[a], internos[0], semilla=0)
P, _ = C.probabilidades(bus, X[b])
ref = C.guardado("cv_D_Regresión logística_pliegue0", None)
dif = float(np.abs(P - ref[0]).max())
print(f"   diferencia máxima en probabilidades: {dif:.2e}  ({time.time() - t0:.0f} s)")
if dif > 1e-9:
    problemas.append(f"regresión logística: diferencia {dif:.2e}")

print("4. Gradient Boosting, combinación elegida en el pliegue 1")
t0 = time.time()
ref = C.guardado("cv_D_Gradient Boosting_pliegue0", None)
m = clone(C.modelo_base("Gradient Boosting")).set_params(**ref[1])
f1 = cross_val_score(m, X[a], y[a], cv=internos[0], scoring=C.F1_MACRO).mean()
print(f"   F1 interno: {100 * f1:.4f}  guardado: {100 * ref[2]:.4f}  ({time.time() - t0:.0f} s)")
if abs(f1 - ref[2]) > 1e-9:
    problemas.append(f"gradient boosting: F1 {100 * f1:.4f} contra {100 * ref[2]:.4f}")

print()
if problemas:
    print("HAY DIFERENCIAS. No correr los experimentos hasta resolverlas:")
    for p in problemas:
        print("  -", p)
    sys.exit(1)
print("ENTORNO IDÉNTICO: se puede continuar con la caché.")
