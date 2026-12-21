"""Genera COMIA_02_Multiscale.ipynb (Experimento 2: características temporales multiescala)."""
import nbformat as nbf

CELDAS = []
def md(s): CELDAS.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): CELDAS.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# COMIA 02 · Características temporales multiescala

**Pregunta.** ¿Las características temporales de corta duración representan mejor los fenómenos transitorios de los
crepitantes y mejoran su clasificación en pacientes nuevos, frente a las 62 variables espectrales de la línea base?

**Motivación física.** Un crepitante fino dura ~5 ms. Las 62 variables usan cuadros de 64 ms y promedian cada variable
sobre todo el evento (~1 s). Un pico de 5 ms dentro de un cuadro de 64 ms pesa ~8 % de la energía del cuadro, y el
promedio sobre ~30 cuadros lo diluye todavía más. Con cuadros de 4 a 32 ms, el pico ocupa una fracción mayor del cuadro.
Las variables de forma de onda (curtosis, factor de cresta, picos) lo detectan directamente, sin pasar por el espectro.

### Diseño

| Variante | Variables | Columnas |
|---|---|---|
| `ms04`, `ms08`, `ms16`, `ms32` | 7 variables por cuadro en una escala; resumen media, desviación y máximo; + duración | 22 cada una |
| `multiescala` | las cuatro escalas cortas concatenadas + duración | 85 |
| `base62` | las 62 variables corregidas del Experimento 1 (paso D) | 62 |
| `base62 + multiescala` | fusión de la rama 1 con la rama 2 | 146 |

Todo lo demás es **idéntico al Experimento 1** y viene del mismo módulo `comia.py`:
- las mismas particiones, leídas de `resultados/particiones_entrenamiento.csv`;
- las mismas exclusiones;
- el mismo modelo (Gradient Boosting) con la misma rejilla de 81 combinaciones y CV anidada por paciente (5 × 3);
- las mismas métricas: F1 Discontinuo en inter como principal y F1 macro como secundaria, con IC por bootstrap de
  pacientes y diferencias pareadas contra `base62`.

### Decisiones y su justificación

| Decisión | Justificación |
|---|---|
| Resumen por evento: **media, desviación y máximo** | La media y la desviación son el resumen de las 62 variables. El **máximo** conserva un pico breve que la media diluye: es la hipótesis que se quiere probar. Ya existe un precedente en la línea base (`curtosis_max`) |
| Cada variante incluye la **duración real** una sola vez | Las 62 variables la contienen. Sin ella, una derrota de las multiescala podría deberse solo a perder la duración y no a las escalas |
| Cuadro degenerado (`max == min`, silencio o constante): curtosis = 0 y cresta = 0 | Ahí no hay forma de onda que medir y el cociente sería 0/0. Se cuentan cuántos cuadros afecta |
| Variables en escala lineal, float64, curtosis sin restar 3 | Igual que la curtosis de las 62 variables. Los árboles no dependen de transformaciones monótonas |
| Se agrega la variante de **fusión** | El objetivo habla de extracción **y fusión**; sin ella no se puede saber si las multiescala complementan a las 62 o solo las sustituyen |
| Ninguna variante se elige con la prueba oficial | Todas se evalúan y se reportan |

**Lo que no se afirmará:** que el efecto se debe a "ver" crepitantes de 5 ms (es la explicación motivadora, no algo que
este diseño pruebe), ni que una escala es "la mejor" sin un intervalo que lo respalde.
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
## 1. Cuadros en seis escalas

`C.obtener_cuadros_ms(seg, ventana_ms)` es la función propuesta: `n = ventana_ms · fs / 1000` muestras, paso `n // 2`
(50 % de traslape), relleno con ceros si el evento es más corto que `n` y último cuadro anclado al final.
''')
code(r'''
rng = np.random.default_rng(0)
seg = rng.normal(size=7_777).astype(np.float32)        # ~0.97 s, largo que no es múltiplo de ningún paso
filas = []
for ms in C.ESCALAS_MS:
    W = C.obtener_cuadros_ms(seg, ms)
    n = int(ms * C.FS / 1000)
    filas.append({"escala (ms)": ms, "muestras por cuadro": n, "paso (50 %)": n // 2, "cuadros": len(W),
                  "todos de n muestras": W.shape[1] == n, "primer cuadro = inicio": np.array_equal(W[0], seg[:n]),
                  "último cuadro = final": np.array_equal(W[-1], seg[-n:]),
                  "muestras que el original habría perdido": C.muestras_descartadas(len(seg), n, n // 2)})
display(pd.DataFrame(filas).set_index("escala (ms)"))

largos = ((eventos.fin_ms * C.FS / 1000).astype(int) - (eventos.inicio_ms * C.FS / 1000).astype(int))
print("Eventos de entrenamiento más cortos que el cuadro, por escala:",
      {ms: int((largos < int(ms * C.FS / 1000)).sum()) for ms in C.ESCALAS_MS})
''')

md(r'''
## 2. Las siete variables por cuadro: validación con señales de valor conocido

Para que cada variable mida lo que dice medir, se calcula sobre señales cuyo valor teórico se conoce:

| Señal | Valor esperado |
|---|---|
| Senoidal de amplitud A y frecuencia f | RMS = A/√2; pico = A; curtosis = 1.5; cresta = √2; cruces por cero = 2f/fs por muestra |
| Ruido gaussiano blanco | curtosis ≈ 3; cruces por cero ≈ 0.5 |
| Un impulso aislado en silencio (modelo de crepitante) | curtosis y cresta muy altas (en un cuadro de n muestras, curtosis ≈ n) |
| Constante | cuadro degenerado: curtosis = 0 y cresta = 0 por definición |
''')
code(r'''
fs, n = C.FS, 256
t = np.arange(n) / fs
A, f = 0.4, 250.0
senal = {"senoidal 250 Hz, A = 0.4": A * np.sin(2 * np.pi * f * t),
         "ruido gaussiano": np.random.default_rng(1).normal(size=n),
         "impulso aislado": np.r_[np.zeros(100), 1.0, np.zeros(n - 101)],
         "constante 0.3": np.full(n, 0.3)}
V = C.variables_temporales(np.stack(list(senal.values())))
obs = pd.DataFrame(V, index=list(senal), columns=C.NOMBRES_TEMPORALES)
esperado = pd.DataFrame({"rms": [A / np.sqrt(2), 1, np.sqrt(1 / n), 0.3], "pico": [A, np.nan, 1, 0.3],
                         "curtosis": [1.5, 3, np.nan, 0], "cresta": [np.sqrt(2), np.nan, np.sqrt(n), 0],
                         "cruces_cero": [2 * f / fs, 0.5, np.nan, 0]}, index=list(senal))
display(Markdown("**Calculado**")); display(obs.round(4))
display(Markdown("**Esperado** (NaN = sin valor teórico exacto)")); display(esperado.round(4))
''')
md(r'''
**Cómo leerlo:** la senoidal da exactamente los valores teóricos (salvo el redondeo de los cruces por cero en un cuadro
finito). En el ruido, la curtosis y los cruces por cero quedan cerca de 3 y 0.5. El impulso, que es el modelo más simple
de un crepitante, dispara la curtosis y la cresta. La constante cae en la regla de cuadro degenerado.

### 2.1 Por qué importa la escala: un crepitante real visto a 4 ms y a 64 ms
''')
code(r'''
def curtosis_en_el_tiempo(seg, ms):
    W = C.obtener_cuadros_ms(seg, ms)
    paso = int(ms * C.FS / 1000) // 2
    inicios = np.r_[np.arange(len(W) - 1) * paso, len(seg) - int(ms * C.FS / 1000)]
    return (inicios + int(ms * C.FS / 1000) / 2) / C.FS, C.variables_temporales(W)[:, 2]

ejemplos = {}
for tipo in ["Fine Crackle", "Normal"]:
    e = eventos[(eventos.tipo == tipo) & eventos.duracion_s.between(0.8, 1.2)].iloc[0]
    ejemplos[tipo] = C.segmento(C.leer_wav(e.grabacion), e)

fig, axs = plt.subplots(2, 2, figsize=(13, 5), sharex="col", gridspec_kw={"height_ratios": [1, 1.2]})
for j, (tipo, s) in enumerate(ejemplos.items()):
    tt = np.arange(len(s)) / C.FS
    axs[0, j].plot(tt, s, color="#444", lw=0.5); axs[0, j].set_title(f"{tipo}: forma de onda")
    for ms, col in [(4, NARANJA), (64, AZUL)]:
        tc, k = curtosis_en_el_tiempo(s, ms)
        axs[1, j].plot(tc, k, color=col, lw=1.2 if ms == 64 else 0.8, label=f"cuadros de {ms} ms")
    axs[1, j].axhline(3, color=GRIS, ls="--", lw=0.8)
    axs[1, j].set(xlabel="tiempo (s)", ylabel="curtosis por cuadro", yscale="log")
axs[1, 0].legend(frameon=False)
fig.tight_layout(); fig.savefig(C.FIG / "multiescala_curtosis_en_el_tiempo.png", dpi=200, bbox_inches="tight"); plt.show()
''')
md(r'''
**Cómo leerla:** la línea punteada es la curtosis de un ruido gaussiano (3). En el crepitante, los cuadros de 4 ms
tienen picos de curtosis muy por encima de 3 justo donde están los chasquidos. Con 64 ms los picos se aplanan, porque
cada chasquido queda mezclado con el resto del cuadro. En el evento normal, las dos escalas se quedan cerca de 3.

## 3. Variables de todos los eventos
''')
code(r'''
CONJ_WAV = {"entrenamiento": "train_wav", "inter": "test_wav", "intra": "test_wav"}
EV = {conj: seleccion(conj) for conj in CONJ_WAV}
T, B62 = {}, {}
t0 = time.time()
for conj, ev in EV.items():
    B62[conj] = C.guardado(f"X_corregida_{conj}", lambda: C.variables_eventos(ev, CONJ_WAV[conj], C.describir_evento, 62))
    for ms in C.ESCALAS_CORTAS_MS:
        T[(conj, ms)] = C.guardado(f"T{ms}_{conj}", lambda: C.variables_eventos(ev, CONJ_WAV[conj], lambda s: C.describir_escala(s, ms), 21))
print(f"({time.time() - t0:.0f} s)")

DUR = C.NOMBRES.index("duracion_s")
def variante(nombre, conj):
    dur = B62[conj][:, [DUR]]
    if nombre.startswith("ms"):
        return np.hstack([T[(conj, int(nombre[2:]))], dur])
    if nombre == "multiescala":
        return np.hstack([T[(conj, ms)] for ms in C.ESCALAS_CORTAS_MS] + [dur])
    if nombre == "base62":
        return B62[conj]
    if nombre == "base62 + multiescala":
        return np.hstack([B62[conj]] + [T[(conj, ms)] for ms in C.ESCALAS_CORTAS_MS])
    raise KeyError(nombre)

VARIANTES = ["ms04", "ms08", "ms16", "ms32", "multiescala", "base62", "base62 + multiescala"]
NOMBRES_VAR = {"multiescala": sum((C.nombres_escala(ms) for ms in C.ESCALAS_CORTAS_MS), []) + ["duracion_s"],
               "base62 + multiescala": C.NOMBRES + sum((C.nombres_escala(ms) for ms in C.ESCALAS_CORTAS_MS), [])}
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
code(r'''
# Cuadros degenerados por escala (regla curtosis = cresta = 0) en entrenamiento
filas = []
for ms in C.ESCALAS_CORTAS_MS:
    total = degen = 0
    for grab, evs in EV["entrenamiento"].groupby("grabacion", sort=False):
        x = C.leer_wav(grab)
        for _, e in evs.iterrows():
            W = C.obtener_cuadros_ms(C.segmento(x, e), ms)
            total += len(W); degen += int((W.max(1) == W.min(1)).sum())
    filas.append({"escala (ms)": ms, "cuadros": total, "degenerados": degen, "%": 100 * degen / total})
pd.DataFrame(filas).set_index("escala (ms)")
''')
md(r'''
### 3.1 ¿Separan las clases? Un vistazo antes de modelar

Mediana por clase de algunas variables clave en entrenamiento. Es solo descriptivo: no se elige nada con esto.
''')
code(r'''
clave = [f"t{ms}_{v}_{r}" for ms in C.ESCALAS_CORTAS_MS for v, r in [("curtosis", "max"), ("cresta", "max"), ("curtosis", "media")]]
Xm = variante("multiescala", "entrenamiento")
df = pd.DataFrame(Xm, columns=NOMBRES_VAR["multiescala"])[clave].assign(clase=eventos.clase.values)
df.groupby("clase").median().T.round(2)
''')

md(r'''
## 4. Validación cruzada anidada por paciente: Gradient Boosting en cada variante

La variante `base62` es exactamente el Gradient Boosting del paso D del Experimento 1: mismas variables, mismas
particiones y misma rejilla. Por eso se reutiliza su resultado guardado en lugar de recalcularlo.
''')
code(r'''
CV = {}
CLAVE_CV = {v: "cv_D_Gradient Boosting" if v == "base62" else f"cv_E2_{v}" for v in VARIANTES}
for v in VARIANTES:
    clave = CLAVE_CV[v]
    t0 = time.time()
    CV[v] = C.validacion_anidada("Gradient Boosting", variante(v, "entrenamiento"), y, EXTERNOS, INTERNOS, clave)
    print(f"{v}: {time.time() - t0:.0f} s")

filas = []
for v in VARIANTES:
    P = CV[v][0]
    m = C.metricas(y, P)
    filas.append({"variante": v, "columnas": variante(v, "entrenamiento").shape[1], **C.resumen_con_ic(y, P.argmax(1), pacientes),
                  **{k: m[k] for k in ["Sensibilidad Discontinuo", "Precisión Discontinuo", "AUPRC Discontinuo", "F1 Continuo", "F1 Normal"]}})
tabla_cv = pd.DataFrame(filas).set_index("variante")
tabla_cv.to_csv(C.RESULTADOS / "multiescala_cv.csv")
tabla_cv.round(1)
''')
md(r'''
### 4.1 Diferencias pareadas contra `base62` en la validación cruzada
''')
code(r'''
filas = []
for v in VARIANTES:
    if v == "base62":
        continue
    for metrica, nm in [("disc", "F1 Discontinuo"), ("macro", "F1 macro")]:
        filas.append({"variante": v, "métrica": nm, **C.diferencia_pareada(y, CV[v][0].argmax(1), CV["base62"][0].argmax(1), pacientes, metrica=metrica)})
dif_cv = pd.DataFrame(filas).set_index(["variante", "métrica"])
dif_cv.to_csv(C.RESULTADOS / "multiescala_cv_diferencias.csv")
dif_cv.round(3)
''')
md(r'''
### 4.2 Comprobación de la rejilla en cada variante
''')
code(r'''
filas = []
for v in VARIANTES:
    for f in C.revisar_bordes("Gradient Boosting", CV[v][1]):
        filas.append({"variante": v, **f})
bordes = pd.DataFrame(filas).set_index(["variante", "parámetro"]).drop(columns=["modelo", "rejilla"])
bordes
''')
md(r'''
Si alguna variante queda marcada con "ampliar", se prueba un paso más allá del borde con la misma regla del
Experimento 1 (sección 7.1.1): la rejilla basta si salir de ella no mejora el F1 interno en más de 1 EE.
''')
code(r'''
filas = []
for v in VARIANTES:
    if not bordes.loc[v, "¿ampliar?"].str.startswith("sí").any():
        continue
    clave = CLAVE_CV[v]
    res = [C.guardado(f"{clave}_pliegue{k}", None)[4] for k in range(5)]
    filas += [{"variante": v, **f} for f in C.guardado(f"mas_alla_{clave}", lambda: C.probar_mas_alla(
        "Gradient Boosting", CV[v][1], res, variante(v, "entrenamiento"), y, EXTERNOS, INTERNOS))]
mas_alla = pd.DataFrame(filas)
if len(mas_alla):
    mejora = mas_alla["diferencia"] > mas_alla["EE"]
    print(f"Casos en que salir del borde mejora más de 1 EE: {mejora.sum()} de {len(mas_alla)}")
    mas_alla.to_csv(C.RESULTADOS / "multiescala_mas_alla_del_borde.csv", index=False)
else:
    print("Ninguna variante tiene un parámetro en el mismo extremo ampliable en la mayoría de los pliegues.")
mas_alla.round(2)
''')

md(r'''
## 5. Prueba oficial

Modelo final de cada variante: búsqueda en rejilla con todo el entrenamiento (pliegues `final`) y reajuste. Se evalúan
**todas** las variantes. La comparación principal es `multiescala` − `base62` en F1 Discontinuo de inter; `base62 +
multiescala` − `base62` es la segunda comparación preespecificada. Las escalas individuales son exploratorias.
''')
code(r'''
FINALES = {}
for v in VARIANTES:
    clave = "final_D_Gradient Boosting" if v == "base62" else f"final_E2_{v}"
    FINALES[v] = C.modelo_final("Gradient Boosting", variante(v, "entrenamiento"), y, FINAL, clave)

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
tabla_prueba.to_csv(C.RESULTADOS / "multiescala_prueba_oficial.csv")
tabla_prueba.round(1)
''')
code(r'''
yt = np.searchsorted(C.CLASES, EV["inter"].clase.values)
pac_t = EV["inter"].paciente.values
filas = []
for v, papel in [("multiescala", "principal"), ("base62 + multiescala", "segunda preespecificada"),
                 ("ms04", "exploratoria"), ("ms08", "exploratoria"), ("ms16", "exploratoria"), ("ms32", "exploratoria")]:
    for metrica, nm in [("disc", "F1 Discontinuo"), ("macro", "F1 macro")]:
        filas.append({"comparación": f"{v} − base62", "papel": papel, "métrica": nm,
                      **C.diferencia_pareada(yt, PRED[("inter", v)], PRED[("inter", "base62")], pac_t, metrica=metrica)})
dif_inter = pd.DataFrame(filas).set_index(["comparación", "métrica"])
dif_inter.to_csv(C.RESULTADOS / "multiescala_inter_diferencias.csv")
dif_inter.round(3)
''')
md(r'''
**Regla de lectura.** Se habla de **mejora** solo si el límite inferior del IC 95 % de la diferencia es mayor que 0
**y** el valor p de permutación es ≤ 0.05; de **empeoramiento**, en el caso simétrico. En cualquier otro caso el resultado
es **no concluyente**: los datos no distinguen los métodos, lo cual **no** significa que sean equivalentes. Con solo 13
pacientes con crepitantes en inter, la prueba solo puede detectar diferencias grandes.

## 6. Figura principal
''')
code(r'''
orden = ["ms04", "ms08", "ms16", "ms32", "base62", "multiescala", "base62 + multiescala"]
etiquetas = ["4 ms", "8 ms", "16 ms", "32 ms", "Baseline\n(62 variables)", "Multiescala", "Baseline +\nmultiescala"]
def rango(s):
    lo, hi = zip(*[map(float, t.split("–")) for t in s])
    return np.array(lo), np.array(hi)

fig, axs = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
x = np.arange(len(orden))
for ax, (titulo, tabla) in zip(axs, [("Validación cruzada anidada por paciente", tabla_cv.loc[orden]),
                                     ("Prueba inter (pacientes nuevos)", tabla_prueba.loc["inter"].loc[orden])]):
    for j, (met, col) in enumerate([("F1 macro", AZUL), ("F1 Discontinuo", NARANJA)]):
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
fig.tight_layout(); fig.savefig(C.FIG / "multiescala_resultados.png", dpi=200, bbox_inches="tight"); plt.show()
''')
md(r'''
## 7. Conclusiones

*(Se redactan con los resultados de la corrida.)*
''')

nb = nbf.v4.new_notebook()
nb["cells"] = CELDAS
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "COMIA_02_Multiscale.ipynb")
print("COMIA_02_Multiscale.ipynb:", len(CELDAS), "celdas")
