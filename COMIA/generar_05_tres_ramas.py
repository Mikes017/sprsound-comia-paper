"""Genera COMIA_05_Tres_ramas.ipynb (Experimento 5: método propuesto con las tres ramas fusionadas)."""
import nbformat as nbf

CELDAS = []
def md(s): CELDAS.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): CELDAS.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# COMIA 05 · Método propuesto: fusión de las tres ramas

**Pregunta de investigación.** ¿La incorporación de características acústicas multiescala, diseñadas para representar
fenómenos tonales y transitorios, mejora la clasificación de sonidos respiratorios pediátricos respecto a las
características espectrales y temporales convencionales?

Este notebook la responde con el método completo: las **tres ramas de extracción** del pipeline propuesto, fusionadas en
un solo vector y evaluadas con el mismo protocolo independiente por paciente.

| Rama | Contenido | De dónde sale la configuración |
|---|---|---|
| 1. Espectral (trabajo previo) | 62 variables corregidas, o su versión robusta | Experimento 4: resumen elegido en la CV |
| 2. Temporal multiescala | 7 variables en cuadros de 4, 8, 16 y 32 ms | Experimento 4: resumen elegido en la CV |
| 3. Wavelet | DWT de 5 niveles, 5 variables por sub-banda | Experimento 3: wavelet elegida en la CV |

Ninguna de estas elecciones usó la prueba oficial: todas salieron de la validación cruzada con reglas declaradas antes
de correr. La duración real entra una sola vez (va dentro de la rama 1).

### Comparación principal (declarada antes de correr)

**`tres ramas − base62` en F1 Discontinuo de la prueba inter**, donde `base62` es la línea base del Experimento 1
(Gradient Boosting, paso D). Se habla de mejora solo si el IC 95 % por paciente excluye el 0 y el valor p de
permutación es ≤ 0.05. Es una sola comparación, así que no lleva corrección.

**Comparaciones exploratorias** (con corrección de Holm, no se interpretan como hallazgos): cada rama sola y cada
fusión de dos ramas contra `base62`. Sirven para ver de dónde viene un efecto, no para afirmarlo.

Todo lo demás es idéntico a los Experimentos 1 a 4: particiones, exclusiones, Gradient Boosting con la misma rejilla,
CV anidada 5 × 3 por paciente y métricas.
''')

code(r'''
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
import comia as C
warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
AZUL, VERDE, NARANJA, GRIS = "#2a5caa", "#3a8a3f", "#f47230", "#8a8a8a"   # azul y verde como en el formato de la doctora

grabaciones, todos = C.cargar_tablas()
todos = C.marcar_exclusiones(grabaciones, todos)
def seleccion(conj):
    return todos[(todos.conjunto == conj) & todos.clase.isin(C.CLASES) & (todos.motivo_exclusion == "")].reset_index(drop=True)
eventos = seleccion("entrenamiento")
y = np.searchsorted(C.CLASES, eventos.clase.values)
pacientes = eventos.paciente.values

tabla_part = pd.read_csv(C.RESULTADOS / "particiones_entrenamiento.csv")      # las del Experimento 1
EXTERNOS, INTERNOS, FINAL, REGLA = C.leer_particiones(tabla_part, eventos)
print(len(eventos), "eventos de entrenamiento; particiones leídas del Experimento 1;",
      "pacientes compartidos:", C.verificar_particiones(tabla_part) or "ninguno")
''')

md(r'''
## 1. Configuración de cada rama (elegida en los Experimentos 3 y 4)
''')
code(r'''
el_w = pd.read_csv(C.RESULTADOS / "wavelets_eleccion.csv", index_col=0)
WAVELET = el_w.index[el_w["elegida"]].item()
el_a = pd.read_csv(C.RESULTADOS / "agregacion_eleccion.csv").set_index("rama")["resumen elegido"]
RESUMEN = {"base": el_a["base"], "multiescala": el_a["multiescala"]}
display(Markdown(f"- Rama 1: resumen **{RESUMEN['base']}**\n- Rama 2: resumen **{RESUMEN['multiescala']}**\n"
                 f"- Rama 3: wavelet **{WAVELET}**"))
''')

md(r'''
## 2. Variables

Todas vienen de la caché de los experimentos anteriores; aquí no se calcula ninguna variable nueva.
''')
code(r'''
CONJ_WAV = {"entrenamiento": "train_wav", "inter": "test_wav", "intra": "test_wav"}
EV = {conj: seleccion(conj) for conj in CONJ_WAV}
DUR = C.NOMBRES.index("duracion_s")
def cache(nombre):
    X_ = C.leer_guardado(nombre)
    if X_ is None:
        raise RuntimeError(f"Falta {nombre}.pkl: corre antes el experimento que lo calcula")
    return X_

def rama1(conj):
    return cache(f"X_corregida_{conj}") if RESUMEN["base"] == "clásica" else cache(f"R_base_{conj}")
def rama2(conj):      # sin duración
    if RESUMEN["multiescala"] == "clásica":
        return np.hstack([cache(f"T{ms}_{conj}") for ms in C.ESCALAS_CORTAS_MS])
    return cache(f"R_multi_{conj}")
def rama3(conj):      # sin duración
    i = C.WAVELETS.index(WAVELET)
    return cache(f"W_todas_{conj}")[:, 30 * i: 30 * (i + 1)]
def duracion(conj):
    return cache(f"X_corregida_{conj}")[:, [DUR]]

def variante(nombre, conj):
    return {"base62": lambda: cache(f"X_corregida_{conj}"),
            "multiescala": lambda: np.hstack([cache(f"T{ms}_{conj}") for ms in C.ESCALAS_CORTAS_MS] + [duracion(conj)]),
            "wavelet": lambda: np.hstack([rama3(conj), duracion(conj)]),
            "tres ramas": lambda: np.hstack([rama1(conj), rama2(conj), rama3(conj)])}[nombre]()

filas = []
for v in ["base62", "multiescala", "wavelet", "tres ramas"]:
    for conj in CONJ_WAV:
        X_ = variante(v, conj)
        filas.append({"variante": v, "conjunto": conj, "eventos": X_.shape[0], "columnas": X_.shape[1],
                      "NaN": int(np.isnan(X_).sum()), "infinitos": int(np.isinf(X_).sum())})
finitos = pd.DataFrame(filas).set_index(["variante", "conjunto"])
display(finitos.unstack("conjunto"))
if finitos[["NaN", "infinitos"]].values.sum():
    raise RuntimeError("Hay valores no finitos")
''')

md(r'''
## 3. Validación cruzada anidada por paciente

Solo `tres ramas` se calcula aquí. Las demás filas se leen de los experimentos anteriores (mismas particiones y misma
rejilla), para ponerlas en una sola tabla. Las fusiones de dos ramas usan el resumen clásico de la rama 1, que es como se
definieron en los Experimentos 2 y 3.
''')
code(r'''
CLAVES = {"ms04": "cv_E2_ms04", "ms08": "cv_E2_ms08", "ms16": "cv_E2_ms16", "ms32": "cv_E2_ms32",
          "base62": "cv_D_Gradient Boosting", "multiescala": "cv_E2_multiescala", "wavelet": f"cv_E3_{WAVELET}",
          "base62 + multiescala": "cv_E2_base62 + multiescala", f"base62 + wavelet": f"cv_E3_base62+{WAVELET}",
          "tres ramas": f"cv_E5_tres_ramas_{RESUMEN['base']}_{RESUMEN['multiescala']}_{WAVELET}"}
CLAVES = {k: v.replace("clásica", "clasica") for k, v in CLAVES.items()}

def leer_cv(clave):
    filas = [C.leer_guardado(f"{clave}_pliegue{k}") for k in range(len(EXTERNOS))]
    if any(f is None for f in filas):
        raise RuntimeError(f"Faltan pliegues de {clave}: corre antes el experimento que los calcula")
    P = np.zeros((len(y), 3))
    for (a, b), f in zip(EXTERNOS, filas):
        P[b] = f[0]
    return P, [f[1] for f in filas]

t0 = time.time()
CV = {"tres ramas": C.validacion_anidada("Gradient Boosting", variante("tres ramas", "entrenamiento"), y, EXTERNOS, INTERNOS,
                                         CLAVES["tres ramas"])}
print(f"tres ramas: {time.time() - t0:.0f} s")
for v, clave in CLAVES.items():
    if v != "tres ramas":
        CV[v] = leer_cv(clave)

ORDEN = ["ms04", "ms08", "ms16", "ms32", "base62", "multiescala", "wavelet", "base62 + multiescala", "base62 + wavelet", "tres ramas"]
filas = []
for v in ORDEN:
    P = CV[v][0]
    m = C.metricas(y, P)
    filas.append({"variante": v, **C.resumen_con_ic(y, P.argmax(1), pacientes),
                  **{k: m[k] for k in ["Sensibilidad Discontinuo", "Precisión Discontinuo", "AUPRC Discontinuo", "F1 Continuo", "F1 Normal"]}})
tabla_cv = pd.DataFrame(filas).set_index("variante")
tabla_cv.to_csv(C.RESULTADOS / "tres_ramas_cv.csv")
tabla_cv.round(1)
''')
code(r'''
filas = []
for f in C.revisar_bordes("Gradient Boosting", CV["tres ramas"][1]):
    filas.append(f)
bordes = pd.DataFrame(filas).set_index("parámetro").drop(columns=["modelo", "rejilla"])
display(bordes)
if bordes["¿ampliar?"].str.startswith("sí").any():
    res = [C.guardado(f"{CLAVES['tres ramas']}_pliegue{k}", None)[4] for k in range(5)]
    mas_alla = pd.DataFrame(C.guardado(f"mas_alla_{CLAVES['tres ramas']}", lambda: C.probar_mas_alla(
        "Gradient Boosting", CV["tres ramas"][1], res, variante("tres ramas", "entrenamiento"), y, EXTERNOS, INTERNOS)))
    print(f"Casos en que salir del borde mejora más de 1 EE: {(mas_alla['diferencia'] > mas_alla['EE']).sum()} de {len(mas_alla)}")
    mas_alla.to_csv(C.RESULTADOS / "tres_ramas_mas_alla_del_borde.csv", index=False)
''')

md(r'''
## 4. Prueba oficial
''')
code(r'''
CLAVE_FINAL = {"ms04": "final_E2_ms04", "ms08": "final_E2_ms08", "ms16": "final_E2_ms16", "ms32": "final_E2_ms32",
               "base62": "final_D_Gradient Boosting", "multiescala": "final_E2_multiescala", "wavelet": f"final_E3_{WAVELET}",
               "base62 + multiescala": "final_E2_base62 + multiescala", "base62 + wavelet": f"final_E3_base62+{WAVELET}",
               "tres ramas": CLAVES["tres ramas"].replace("cv_", "final_", 1)}

def X_prueba(v, conj):
    if v.startswith("ms"):
        return np.hstack([cache(f"T{int(v[2:])}_{conj}"), duracion(conj)])
    if v == "base62 + multiescala":
        return np.hstack([cache(f"X_corregida_{conj}")] + [cache(f"T{ms}_{conj}") for ms in C.ESCALAS_CORTAS_MS])
    if v == "base62 + wavelet":
        return np.hstack([cache(f"X_corregida_{conj}"), rama3(conj)])
    return variante(v, conj)

FINALES = {}
for v in ORDEN:
    if v == "tres ramas":
        FINALES[v] = C.modelo_final("Gradient Boosting", variante(v, "entrenamiento"), y, FINAL, CLAVE_FINAL[v])
    else:
        FINALES[v] = C.leer_guardado(CLAVE_FINAL[v])
        if FINALES[v] is None:
            raise RuntimeError(f"Falta el modelo final {CLAVE_FINAL[v]}: corre antes el experimento que lo calcula")

PRED, filas = {}, []
for conj in ["inter", "intra"]:
    yt = np.searchsorted(C.CLASES, EV[conj].clase.values)
    pac_t = EV[conj].paciente.values
    for v in ORDEN:
        P = FINALES[v][0].predict_proba(X_prueba(v, conj))
        PRED[(conj, v)] = P.argmax(1)
        m = C.metricas(yt, P)
        filas.append({"conjunto": conj, "variante": v, **C.resumen_con_ic(yt, P.argmax(1), pac_t),
                      **{k: m[k] for k in ["Sensibilidad Discontinuo", "Precisión Discontinuo", "AUPRC Discontinuo"]}})
tabla_prueba = pd.DataFrame(filas).set_index(["conjunto", "variante"])
tabla_prueba.to_csv(C.RESULTADOS / "tres_ramas_prueba_oficial.csv")
tabla_prueba.round(1)
''')

md(r'''
### 4.1 Comparación principal y exploratorias
''')
code(r'''
yt = np.searchsorted(C.CLASES, EV["inter"].clase.values)
pac_t = EV["inter"].paciente.values
filas = []
for v in ORDEN:
    if v == "base62":
        continue
    papel = "principal" if v == "tres ramas" else "exploratoria"
    for metrica, nm in [("disc", "F1 Discontinuo"), ("macro", "F1 macro")]:
        filas.append({"comparación": f"{v} − base62", "papel": papel, "métrica": nm,
                      **C.diferencia_pareada(yt, PRED[("inter", v)], PRED[("inter", "base62")], pac_t, metrica=metrica)})
dif = pd.DataFrame(filas)
dif["p (Holm, exploratorias)"] = np.nan
for nm in ["F1 Discontinuo", "F1 macro"]:
    sel = (dif["papel"] == "exploratoria") & (dif["métrica"] == nm)
    dif.loc[sel, "p (Holm, exploratorias)"] = C.holm(dif.loc[sel, "p (permutación)"].values)
dif = dif.set_index(["comparación", "métrica"])
dif.to_csv(C.RESULTADOS / "tres_ramas_inter_diferencias.csv")
dif.round(3)
''')
code(r'''
principal = dif.loc[("tres ramas − base62", "F1 Discontinuo")]
lo, hi = map(float, principal["IC 95 %"].split(" a "))
p = principal["p (permutación)"]
if lo > 0 and p <= 0.05:
    veredicto = "MEJORA: el método de tres ramas supera a la línea base en F1 Discontinuo con pacientes nuevos."
elif hi < 0 and p <= 0.05:
    veredicto = "EMPEORA: el método de tres ramas queda por debajo de la línea base en F1 Discontinuo con pacientes nuevos."
else:
    veredicto = ("NO CONCLUYENTE: los datos no distinguen el método de tres ramas de la línea base en F1 Discontinuo "
                 "con pacientes nuevos (lo cual no significa que sean equivalentes).")
display(Markdown(f"**Comparación principal:** diferencia {principal['diferencia']:.1f} puntos, IC 95 % {principal['IC 95 %']}, "
                 f"p = {p:.4f}.\n\n**{veredicto}**"))
''')

md(r'''
## 5. Figura principal del artículo

Mismo formato que el ejemplo de la doctora (F1 macro en azul, F1 Discontinuo en verde), con intervalos de confianza por
paciente y las dos evaluaciones lado a lado.
''')
code(r'''
orden_fig = ["ms04", "ms08", "ms16", "ms32", "base62", "multiescala", "wavelet", "tres ramas"]
etiquetas = ["4 ms", "8 ms", "16 ms", "32 ms", "Baseline", "Multiescala", f"Wavelet\n({WAVELET})", "Tres ramas"]
def rango(s):
    lo, hi = zip(*[map(float, t.split("–")) for t in s])
    return np.array(lo), np.array(hi)

fig, axs = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
x = np.arange(len(orden_fig))
for ax, (titulo, tabla) in zip(axs, [("Validación cruzada anidada por paciente", tabla_cv.loc[orden_fig]),
                                     ("Prueba inter (pacientes nuevos)", tabla_prueba.loc["inter"].loc[orden_fig])]):
    for j, (met, col) in enumerate([("F1 macro", AZUL), ("F1 Discontinuo", VERDE)]):
        v = tabla[met].values
        lo, hi = rango(tabla[f"IC {met}"].values)
        pos = x + (j - 0.5) * 0.38
        ax.bar(pos, v, 0.36, color=col, label=met, edgecolor="white", linewidth=1)
        ax.errorbar(pos, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#444", elinewidth=0.8, capsize=2)
        for p_, val in zip(pos, v):
            ax.text(p_, 2, f"{val:.0f}", ha="center", va="bottom", fontsize=7, color="white")
    ax.axvspan(3.5, 4.5, color="#f2f2f2", zorder=-1)
    ax.set_xticks(x, etiquetas); ax.set(title=titulo, ylim=(0, 100)); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
axs[0].set_ylabel("%"); axs[0].legend(loc="upper left", frameon=False)
fig.suptitle("Gradient Boosting con las mismas particiones y la misma rejilla; barras = IC 95 % por paciente", fontsize=10)
fig.tight_layout(); fig.savefig(C.FIG / "figura_principal.png", dpi=200, bbox_inches="tight"); plt.show()
''')
md(r'''
## 6. Conclusiones

*(Se redactan con los resultados de la corrida.)*
''')

nb = nbf.v4.new_notebook()
nb["cells"] = CELDAS
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "COMIA_05_Tres_ramas.ipynb")
print("COMIA_05_Tres_ramas.ipynb:", len(CELDAS), "celdas")
