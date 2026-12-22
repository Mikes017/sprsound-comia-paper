"""Genera COMIA_04_Agregacion.ipynb (Experimento 4: agregación estadística robusta)."""
import nbformat as nbf

CELDAS = []
def md(s): CELDAS.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): CELDAS.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# COMIA 04 · Agregación estadística robusta

**Pregunta.** ¿Resumir los cuadros de cada evento con estadísticos robustos (mediana, rango intercuartil y percentil
90) en lugar de los clásicos (media y desviación, más el máximo) mejora la clasificación de los crepitantes en pacientes
nuevos?

**Motivación.** Las ramas 1 y 2 calculan variables en cada cuadro y luego las resumen sobre todo el evento. La media y
el máximo se dejan arrastrar por un solo cuadro atípico: un golpe del estetoscopio, un roce o una voz producen un pico
aislado que se parece a un transitorio. Los crepitantes, en cambio, suelen repetirse a lo largo del evento. El
percentil 90 ignora un pico en un solo cuadro pero conserva una cola alta que ocupa al menos ~10 % de los cuadros; la
mediana y el rango intercuartil describen el centro y la dispersión sin depender de los extremos.

| Resumen clásico | Análogo robusto |
|---|---|
| media | mediana |
| desviación | rango intercuartil (p75 − p25) |
| máximo (rama 2) / `curtosis_max` (rama 1) | percentil 90 |

### Diseño

| Variante | Rama | Resumen | Columnas |
|---|---|---|---|
| `base62` | 1 (62 variables espectrales) | clásico: media, desviación, duración, `curtosis_max` | 62 |
| `base robusta` | 1 | mediana, IQR y p90 de las 30 variables por cuadro, + duración | 91 |
| `multiescala` | 2 (cuadros de 4–32 ms) | clásico: media, desviación y máximo, + duración | 85 |
| `multiescala robusta` | 2 | mediana, IQR y p90, + duración | 85 |

`base62` y `multiescala` son exactamente las de los Experimentos 1 y 2: se reutilizan sus resultados guardados. Los
cuadros, las variables por cuadro, las particiones, el modelo (Gradient Boosting con la misma rejilla) y las métricas
son idénticos; **lo único que cambia es el resumen**. La rama 3 (wavelet) no entra: la DWT se aplica al evento completo
y no tiene cuadros que resumir.

### Regla de elección (declarada antes de correr)

Para cada rama, se compara el F1 Discontinuo por pliegue externo de la CV anidada con la misma regla del Experimento 3:
gana la de mayor media, salvo que la otra quede a menos de 1 EE, y en el empate gana la **clásica** (es la que ya se
usaba; la robusta tiene que ganarse el cambio). La prueba oficial no participa en la elección. El resultado se guarda en
`resultados/agregacion_eleccion.csv` y lo usa el Experimento 5.

**Comparaciones en inter:** `base robusta − base62` y `multiescala robusta − multiescala` (las dos preespecificadas, con
corrección de Holm por ser dos).

### Decisiones y su justificación

| Decisión | Justificación |
|---|---|
| Tres estadísticos robustos, uno por cada clásico | Mismo número de "papeles" (centro, dispersión, cola), así la comparación no la decide la cantidad de columnas. En la rama 2 las dos variantes tienen exactamente 85 columnas |
| p90 y no p95 o p99 | Con un evento de ~1 s en cuadros de 64 ms hay ~30 cuadros: p95 y p99 caen casi en el máximo y dejarían de ser robustos |
| Sin la variante "clásico + robusto" | Duplicaría las columnas y el tiempo de cómputo; queda para la etapa de ablación |
| MAD no se incluye | Mide lo mismo que el IQR (dispersión robusta); incluir los dos solo agrega columnas correlacionadas |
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
AZUL, NARANJA, GRIS = "#257de0", "#f47230", "#8a8a8a"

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
## 1. Validación con un ejemplo de valor conocido

Una variable que vale 1 en todos los cuadros salvo en algunos, donde vale 100. Lo esperado: con un pico aislado, la
media y el máximo se mueven y los robustos no; con picos repetidos en el 20 % de los cuadros, el p90 los conserva.
''')
code(r'''
filas = []
for nombre, picos in [("sin picos", []), ("1 pico aislado (5 %)", [7]), ("4 picos repartidos (20 %)", [2, 7, 11, 15])]:
    F = np.ones((20, 1)); F[picos] = 100
    med, iqr, p90 = C.resumen_robusto(F)
    filas.append({"caso (20 cuadros)": nombre, "media": F.mean(), "desviación": F.std(), "máximo": F.max(),
                  "mediana": med, "IQR": iqr, "p90": p90})
pd.DataFrame(filas).set_index("caso (20 cuadros)").round(2)
''')

md(r'''
## 2. Variables de todos los eventos
''')
code(r'''
CONJ_WAV = {"entrenamiento": "train_wav", "inter": "test_wav", "intra": "test_wav"}
EV = {conj: seleccion(conj) for conj in CONJ_WAV}
B62, T, RB, RM = {}, {}, {}, {}
t0 = time.time()
for conj, ev in EV.items():
    B62[conj] = C.guardado(f"X_corregida_{conj}", lambda: C.variables_eventos(ev, CONJ_WAV[conj], C.describir_evento, 62))
    for ms in C.ESCALAS_CORTAS_MS:
        T[(conj, ms)] = C.guardado(f"T{ms}_{conj}", lambda: C.variables_eventos(ev, CONJ_WAV[conj], lambda s: C.describir_escala(s, ms), 21))
    RB[conj] = C.guardado(f"R_base_{conj}", lambda: C.variables_eventos(ev, CONJ_WAV[conj], C.describir_evento_robusto, 91))
    RM[conj] = C.guardado(f"R_multi_{conj}", lambda: C.variables_eventos(ev, CONJ_WAV[conj], C.multiescala_robusta, 84))
print(f"({time.time() - t0:.0f} s)")

DUR = C.NOMBRES.index("duracion_s")
if not all(np.array_equal(RB[c][:, -1], B62[c][:, DUR]) for c in CONJ_WAV):
    raise RuntimeError("La duración de la base robusta no coincide con la de las 62 variables")

def variante(nombre, conj):
    dur = B62[conj][:, [DUR]]
    if nombre == "base62":
        return B62[conj]
    if nombre == "base robusta":
        return RB[conj]
    if nombre == "multiescala":
        return np.hstack([T[(conj, ms)] for ms in C.ESCALAS_CORTAS_MS] + [dur])
    if nombre == "multiescala robusta":
        return np.hstack([RM[conj], dur])
    raise KeyError(nombre)

VARIANTES = ["base62", "base robusta", "multiescala", "multiescala robusta"]
filas = []
for v in VARIANTES:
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
### 2.1 ¿Cuánto difieren los dos resúmenes? Un vistazo antes de modelar

Correlación (Spearman, entrenamiento) entre cada estadístico clásico y su análogo robusto, para la misma variable por
cuadro. Si fuera ~1 en todo, los dos resúmenes darían la misma información y no habría nada que probar. Es solo
descriptivo.
''')
code(r'''
from scipy.stats import spearmanr
n = len(C.NOMBRES_CUADRO)
filas = []
for i, var in enumerate(C.NOMBRES_CUADRO):
    filas.append({"variable": var,
                  "media vs mediana": spearmanr(B62["entrenamiento"][:, i], RB["entrenamiento"][:, i])[0],
                  "desviación vs IQR": spearmanr(B62["entrenamiento"][:, n + i], RB["entrenamiento"][:, n + i])[0]})
corr = pd.DataFrame(filas).set_index("variable")
print("curtosis_max vs curtosis_p90:", round(spearmanr(B62["entrenamiento"][:, -1], RB["entrenamiento"][:, 2 * n + C.NOMBRES_CUADRO.index("curtosis")])[0], 3))
corr.describe().round(3)
''')

md(r'''
## 3. Validación cruzada anidada por paciente
''')
code(r'''
CV = {}
CLAVE_CV = {"base62": "cv_D_Gradient Boosting", "multiescala": "cv_E2_multiescala",
            "base robusta": "cv_E4_base_robusta", "multiescala robusta": "cv_E4_multiescala_robusta"}
for v in VARIANTES:
    t0 = time.time()
    CV[v] = C.validacion_anidada("Gradient Boosting", variante(v, "entrenamiento"), y, EXTERNOS, INTERNOS, CLAVE_CV[v])
    print(f"{v}: {time.time() - t0:.0f} s")

def f1_disc_por_pliegue(P):
    pred = P.argmax(1)
    return np.array([C.f1_clase(y[b], pred[b]) for _, b in EXTERNOS])

filas = []
for v in VARIANTES:
    P = CV[v][0]
    m = C.metricas(y, P)
    filas.append({"variante": v, "columnas": variante(v, "entrenamiento").shape[1], **C.resumen_con_ic(y, P.argmax(1), pacientes),
                  **{k: m[k] for k in ["Sensibilidad Discontinuo", "Precisión Discontinuo", "AUPRC Discontinuo", "F1 Continuo", "F1 Normal"]}})
tabla_cv = pd.DataFrame(filas).set_index("variante")
tabla_cv.to_csv(C.RESULTADOS / "agregacion_cv.csv")
tabla_cv.round(1)
''')
md(r'''
### 3.1 Elección del resumen en cada rama (regla de 1 EE; en empate, el clásico)
''')
code(r'''
ELECCION, filas = {}, []
for rama, clasica, robusta in [("base", "base62", "base robusta"), ("multiescala", "multiescala", "multiescala robusta")]:
    elegida, t = C.elegir_por_1ee({clasica: f1_disc_por_pliegue(CV[clasica][0]), robusta: f1_disc_por_pliegue(CV[robusta][0])},
                                  (clasica, robusta))
    ELECCION[rama] = "robusta" if elegida == robusta else "clásica"
    filas.append(t.assign(rama=rama).reset_index())
tabla_eleccion = pd.concat(filas).set_index(["rama", "candidata"])
display(tabla_eleccion.round(2))
pd.DataFrame({"rama": list(ELECCION), "resumen elegido": list(ELECCION.values())}).to_csv(
    C.RESULTADOS / "agregacion_eleccion.csv", index=False)
display(Markdown("**Resumen elegido:** " + "; ".join(f"rama {r}: {e}" for r, e in ELECCION.items())))
''')
md(r'''
### 3.2 Diferencias pareadas robusta − clásica en la validación cruzada
''')
code(r'''
PARES = [("base robusta", "base62"), ("multiescala robusta", "multiescala")]
filas = []
for a, b in PARES:
    for metrica, nm in [("disc", "F1 Discontinuo"), ("macro", "F1 macro")]:
        filas.append({"comparación": f"{a} − {b}", "métrica": nm,
                      **C.diferencia_pareada(y, CV[a][0].argmax(1), CV[b][0].argmax(1), pacientes, metrica=metrica)})
dif_cv = pd.DataFrame(filas).set_index(["comparación", "métrica"])
dif_cv.to_csv(C.RESULTADOS / "agregacion_cv_diferencias.csv")
dif_cv.round(3)
''')
md(r'''
### 3.3 Comprobación de la rejilla
''')
code(r'''
filas = []
for v in ["base robusta", "multiescala robusta"]:
    for f in C.revisar_bordes("Gradient Boosting", CV[v][1]):
        filas.append({"variante": v, **f})
bordes = pd.DataFrame(filas).set_index(["variante", "parámetro"]).drop(columns=["modelo", "rejilla"])
display(bordes)
filas = []
for v in ["base robusta", "multiescala robusta"]:
    if not bordes.loc[v, "¿ampliar?"].str.startswith("sí").any():
        continue
    clave = CLAVE_CV[v]
    res = [C.guardado(f"{clave}_pliegue{k}", None)[4] for k in range(5)]
    filas += [{"variante": v, **f} for f in C.guardado(f"mas_alla_{clave}", lambda: C.probar_mas_alla(
        "Gradient Boosting", CV[v][1], res, variante(v, "entrenamiento"), y, EXTERNOS, INTERNOS))]
mas_alla = pd.DataFrame(filas)
if len(mas_alla):
    print(f"Casos en que salir del borde mejora más de 1 EE: {(mas_alla['diferencia'] > mas_alla['EE']).sum()} de {len(mas_alla)}")
    mas_alla.to_csv(C.RESULTADOS / "agregacion_mas_alla_del_borde.csv", index=False)
else:
    print("Ninguna variante tiene un parámetro en el mismo extremo ampliable en la mayoría de los pliegues.")
''')

md(r'''
## 4. Prueba oficial
''')
code(r'''
CLAVE_FINAL = {"base62": "final_D_Gradient Boosting", "multiescala": "final_E2_multiescala",
               "base robusta": "final_E4_base_robusta", "multiescala robusta": "final_E4_multiescala_robusta"}
FINALES = {v: C.modelo_final("Gradient Boosting", variante(v, "entrenamiento"), y, FINAL, CLAVE_FINAL[v]) for v in VARIANTES}

PRED, filas = {}, []
for conj in ["inter", "intra"]:
    yt = np.searchsorted(C.CLASES, EV[conj].clase.values)
    pac_t = EV[conj].paciente.values
    for v in VARIANTES:
        P = FINALES[v][0].predict_proba(variante(v, conj))
        PRED[(conj, v)] = P.argmax(1)
        m = C.metricas(yt, P)
        filas.append({"conjunto": conj, "variante": v, **C.resumen_con_ic(yt, P.argmax(1), pac_t),
                      **{k: m[k] for k in ["Sensibilidad Discontinuo", "Precisión Discontinuo", "AUPRC Discontinuo"]}})
tabla_prueba = pd.DataFrame(filas).set_index(["conjunto", "variante"])
tabla_prueba.to_csv(C.RESULTADOS / "agregacion_prueba_oficial.csv")
tabla_prueba.round(1)
''')
code(r'''
yt = np.searchsorted(C.CLASES, EV["inter"].clase.values)
pac_t = EV["inter"].paciente.values
filas = []
for a, b in PARES:
    for metrica, nm in [("disc", "F1 Discontinuo"), ("macro", "F1 macro")]:
        filas.append({"comparación": f"{a} − {b}", "métrica": nm,
                      **C.diferencia_pareada(yt, PRED[("inter", a)], PRED[("inter", b)], pac_t, metrica=metrica)})
dif_inter = pd.DataFrame(filas).set_index(["comparación", "métrica"])
for nm in ["F1 Discontinuo", "F1 macro"]:
    sel = dif_inter.index.get_level_values("métrica") == nm
    dif_inter.loc[sel, "p (Holm, 2 comparaciones)"] = C.holm(dif_inter.loc[sel, "p (permutación)"].values)
dif_inter.to_csv(C.RESULTADOS / "agregacion_inter_diferencias.csv")
dif_inter.round(3)
''')
md(r'''
**Regla de lectura.** **Mejora** solo si el límite inferior del IC 95 % de la diferencia es mayor que 0 **y** el valor
p ajustado por Holm es ≤ 0.05; **empeoramiento** en el caso simétrico; en otro caso, **no concluyente**.

## 5. Figura
''')
code(r'''
def rango(s):
    lo, hi = zip(*[map(float, t.split("–")) for t in s])
    return np.array(lo), np.array(hi)
etiquetas = ["Baseline\nclásica", "Baseline\nrobusta", "Multiescala\nclásica", "Multiescala\nrobusta"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
x = np.arange(len(VARIANTES))
for ax, (titulo, tabla) in zip(axs, [("Validación cruzada anidada por paciente", tabla_cv.loc[VARIANTES]),
                                     ("Prueba inter (pacientes nuevos)", tabla_prueba.loc["inter"].loc[VARIANTES])]):
    for j, (met, col) in enumerate([("F1 macro", AZUL), ("F1 Discontinuo", NARANJA)]):
        v = tabla[met].values
        lo, hi = rango(tabla[f"IC {met}"].values)
        pos = x + (j - 0.5) * 0.38
        ax.bar(pos, v, 0.36, color=col, label=met, edgecolor="white", linewidth=1)
        ax.errorbar(pos, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#444", elinewidth=0.8, capsize=2)
        for p_, val in zip(pos, v):
            ax.text(p_, 2, f"{val:.0f}", ha="center", va="bottom", fontsize=7, color="white")
    ax.set_xticks(x, etiquetas); ax.set(title=titulo, ylim=(0, 100)); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
axs[0].set_ylabel("%"); axs[0].legend(loc="upper left", frameon=False)
fig.suptitle("Gradient Boosting; mismos cuadros, variables, particiones y rejilla: solo cambia el resumen; barras = IC 95 % por paciente", fontsize=10)
fig.tight_layout(); fig.savefig(C.FIG / "agregacion_resultados.png", dpi=200, bbox_inches="tight"); plt.show()
''')
md(r'''
## 6. Conclusiones

*(Se redactan con los resultados de la corrida.)*
''')

nb = nbf.v4.new_notebook()
nb["cells"] = CELDAS
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "COMIA_04_Agregacion.ipynb")
print("COMIA_04_Agregacion.ipynb:", len(CELDAS), "celdas")
