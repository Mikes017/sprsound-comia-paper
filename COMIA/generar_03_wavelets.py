"""Genera COMIA_03_Wavelets.ipynb (Experimento 3: rama wavelet)."""
import nbformat as nbf

CELDAS = []
def md(s): CELDAS.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): CELDAS.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# COMIA 03 · Rama wavelet

**Pregunta.** ¿Las variables de la transformada wavelet discreta (DWT) representan mejor los fenómenos transitorios de
los crepitantes y mejoran su clasificación en pacientes nuevos, frente a las 62 variables espectrales de la línea base?
¿Y qué wavelet madre conviene usar?

**Motivación física.** La transformada de Fourier, base de las 62 variables, describe la señal con senos y cosenos que
duran todo el cuadro; un chasquido de ~5 ms se reparte entre todas las frecuencias. La DWT compara la señal con una
onda corta (la wavelet madre) a varias escalas, y cada sub-banda conserva **cuándo** ocurre la energía. Un crepitante
debería verse como pocos coeficientes muy grandes en las sub-bandas donde está su energía: curtosis alta y entropía baja.

### Por qué se comparan cinco wavelets en lugar de elegir una

No existe en la literatura un criterio objetivo para elegir la wavelet madre ni el número de sub-bandas para
crepitantes. El estudio más directo que encontramos (Revista Brasileira de Engenharia Biomédica,
https://scielo.br/j/reng/a/Gy8MYyRMYJZPMyvRR4WJchj/) comparó 30 wavelets y encontró que db7 y sym7 eran las más
adecuadas para caracterizar crepitantes; otros trabajos usaron db8 eligiéndola por el desempeño del clasificador, y
otros db4 o Haar. Cada uno usó otro conjunto de datos y otro clasificador, así que sus resultados no se pueden
trasladar a SPRSound. *(Pendiente antes del artículo: verificar estas afirmaciones en el texto completo.)*

Por eso aquí la wavelet **no se supone: se elige con los datos**, dentro de la validación cruzada y con una regla
declarada antes de ver los resultados.

| Candidata | Largo del filtro | Por qué entra |
|---|---|---|
| `haar` (db1) | 2 | Referencia más simple |
| `db4` | 8 | La más usada en procesamiento de señales en general |
| `db7` | 14 | La más adecuada para crepitantes en el estudio citado |
| `sym7` | 14 | Empatada con db7 en ese estudio |
| `db8` | 16 | Elegida por desempeño del clasificador en otro trabajo |

### Diseño

| Variante | Variables | Columnas |
|---|---|---|
| `haar`, `db4`, `db7`, `sym7`, `db8` | DWT del evento completo, 5 niveles; 5 variables por sub-banda × 6 sub-bandas; + duración | 31 cada una |
| `base62` | las 62 variables corregidas del Experimento 1 (paso D) | 62 |
| `base62 + wavelet` | fusión de la rama 1 con la wavelet elegida | 92 |

Variables por sub-banda: **energía relativa** (dónde está el sonido en frecuencia), **entropía** normalizada de la
energía de los coeficientes (baja = energía concentrada en pocos instantes), **desviación**, **curtosis** (alta = picos
aislados) y **máximo absoluto**.

Todo lo demás es **idéntico a los Experimentos 1 y 2** y viene de `comia.py`: mismas particiones, mismas exclusiones,
Gradient Boosting con la misma rejilla y CV anidada por paciente (5 × 3), y las mismas métricas.

### Regla de selección (declarada antes de correr)

1. Para cada wavelet se calcula el **F1 Discontinuo** (la métrica principal) en cada uno de los 5 pliegues externos de
   la CV anidada.
2. Se toma la de mayor media. Cuentan como **empate** las que quedan a menos de **1 error estándar** de ella
   (EE = desviación entre pliegues / √5).
3. Entre las empatadas gana **la más simple** (filtro más corto, orden de la tabla). Así no se elige por una décima de
   ruido.
4. La prueba oficial **no participa** en la elección. Las cinco wavelets se evalúan en la prueba y se reportan todas.

**Comparaciones preespecificadas en inter:** la principal es `wavelet elegida − base62` en F1 Discontinuo; la segunda,
`base62 + wavelet − base62`. Las otras cuatro wavelets son exploratorias.

### Decisiones y su justificación

| Decisión | Justificación |
|---|---|
| DWT del **evento completo**, no por cuadros | Es la forma estándar en la literatura de crepitantes y cada sub-banda ya conserva el tiempo; la variante por cuadros queda para una segunda etapa si esta rama aporta |
| **5 niveles** | A 8 kHz deja seis sub-bandas de una octava, de 0–125 Hz a 2–4 kHz, y cubre la zona < 1 kHz donde el análisis espectral encontró la energía. Todos los eventos (el más corto tiene 1,008 muestras) alcanzan 5 niveles con todas las candidatas |
| Extensión de bordes `symmetric` | La de PyWavelets por omisión; el estudio citado advierte que el borde afecta las variables, así que se fija y se declara |
| Cada variante incluye la **duración real** una vez | Igual que en el Experimento 2: una derrota no debe deberse solo a perder la duración |
| Sub-banda sin variación (desviación < 1e-9 × amplitud del evento): curtosis = 0; sin energía: entropía = 0 | Con una señal constante la DWT deja residuos de redondeo (~1e-17) cuya curtosis sería > 1000. Se cuentan cuántas sub-bandas afecta |
| Ablación (quitar sub-bandas o tipos de variable) y combinación de wavelets | **Fuera de este experimento.** Se harán después sobre la wavelet elegida, como análisis exploratorio |

**Lo que no se afirmará:** que una wavelet es "la mejor" si empata dentro de 1 EE con otras, ni que el efecto se debe
a "ver" crepitantes individuales (es la motivación, no algo que este diseño pruebe).
''')

code(r'''
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt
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
from importlib.metadata import version
print("PyWavelets", version("PyWavelets"))      # pywt.__version__ de la 1.9.0 dice 1.8.0 por error
''')

md(r'''
## 1. Sub-bandas a 8 kHz y alcance de los 5 niveles

Cada nivel parte la banda a la mitad, así que las frecuencias de cada sub-banda dependen de la frecuencia de muestreo:
las sub-bandas de un estudio con otro muestreo **no** son las mismas que aquí.
''')
code(r'''
bandas = pd.DataFrame(C.rango_bandas_dwt(), index=["desde (Hz)", "hasta (Hz)"]).T
display(bandas)

largos = ((eventos.fin_ms * C.FS / 1000).astype(int) - (eventos.inicio_ms * C.FS / 1000).astype(int))
filas = []
for w in C.WAVELETS:
    f = pywt.Wavelet(w).dec_len
    niveles = np.array([pywt.dwt_max_level(int(l), f) for l in largos])
    filas.append({"wavelet": w, "largo del filtro": f, "evento más corto (muestras)": int(largos.min()),
                  "eventos que no alcanzan 5 niveles": int((niveles < C.NIVELES_DWT).sum())})
pd.DataFrame(filas).set_index("wavelet")
''')

md(r'''
## 2. Validación con señales de valor conocido

**2.1 ¿Cada sub-banda capta su rango de frecuencias?** Se calcula la energía relativa de un seno puro centrado en cada
sub-banda. Lo esperado: la mayor parte de la energía en la sub-banda que le corresponde. Haar tiene filtros poco
selectivos, así que se espera que derrame más energía a las vecinas.
''')
code(r'''
fs, n = C.FS, 8000
t = np.arange(n) / fs
centros = {b: (lo + hi) / 2 if lo > 0 else 60.0 for b, (lo, hi) in C.rango_bandas_dwt().items()}
filas = []
for w in C.WAVELETS:
    for b, f in centros.items():
        e = C.variables_wavelet(np.sin(2 * np.pi * f * t), w)[0::5]
        filas.append({"wavelet": w, "seno (Hz)": f, "sub-banda esperada": b,
                      "energía en la esperada (%)": 100 * e[C.BANDAS_DWT.index(b)],
                      "sub-banda con más energía": C.BANDAS_DWT[int(e.argmax())]})
selectividad = pd.DataFrame(filas)
display(selectividad.pivot(index="sub-banda esperada", columns="wavelet", values="energía en la esperada (%)")
        .loc[C.BANDAS_DWT, list(C.WAVELETS)].round(1))
aciertos = (selectividad["sub-banda esperada"] == selectividad["sub-banda con más energía"])
print(f"La sub-banda con más energía es la esperada en {aciertos.sum()} de {len(aciertos)} casos")
''')
md(r'''
**2.2 Transitorios, ruido y casos límite.** Lo esperado: un impulso aislado (el modelo más simple de un crepitante)
da entropía baja y curtosis muy alta; el ruido blanco gaussiano da entropía alta, curtosis ≈ 3 y la energía
repartida por ancho de banda (≈ 50 % en D1, 25 % en D2…); una constante solo tiene energía en A5 y las sub-bandas de
detalle quedan en 0; el silencio da todo en 0.
''')
code(r'''
imp = np.zeros(n); imp[n // 2] = 1.0
casos = {"impulso aislado": imp, "ruido gaussiano": np.random.default_rng(1).normal(size=n),
         "constante 0.3": np.full(n, 0.3), "silencio": np.zeros(n)}
for nombre, s in casos.items():
    display(Markdown(f"**{nombre}** (db7)"))
    display(pd.DataFrame(C.variables_wavelet(s, "db7").reshape(6, 5), index=C.BANDAS_DWT, columns=C.NOMBRES_WAVELET).round(3))
''')

md(r'''
## 3. Variables de todos los eventos

Se calculan las 5 wavelets juntas (150 columnas) para leer cada grabación una sola vez; cada variante toma sus 30
columnas y la duración real de las 62 variables.
''')
code(r'''
CONJ_WAV = {"entrenamiento": "train_wav", "inter": "test_wav", "intra": "test_wav"}
EV = {conj: seleccion(conj) for conj in CONJ_WAV}
WT, B62 = {}, {}
t0 = time.time()
for conj, ev in EV.items():
    B62[conj] = C.guardado(f"X_corregida_{conj}", lambda: C.variables_eventos(ev, CONJ_WAV[conj], C.describir_evento, 62))
    WT[conj] = C.guardado(f"W_todas_{conj}", lambda: C.variables_eventos(ev, CONJ_WAV[conj], C.variables_wavelet_todas,
                                                                          30 * len(C.WAVELETS)))
print(f"({time.time() - t0:.0f} s)")

DUR = C.NOMBRES.index("duracion_s")
def columnas_wavelet(w, conj):
    i = C.WAVELETS.index(w)
    return WT[conj][:, 30 * i: 30 * (i + 1)]

def variante(nombre, conj):
    if nombre in C.WAVELETS:
        return np.hstack([columnas_wavelet(nombre, conj), B62[conj][:, [DUR]]])
    if nombre == "base62":
        return B62[conj]
    if nombre.startswith("base62 + "):
        return np.hstack([B62[conj], columnas_wavelet(nombre.split(" + ")[1], conj)])
    raise KeyError(nombre)

filas = []
for w in list(C.WAVELETS) + ["base62"]:
    for conj in CONJ_WAV:
        X_ = variante(w, conj)
        filas.append({"variante": w, "conjunto": conj, "eventos": X_.shape[0], "columnas": X_.shape[1],
                      "NaN": int(np.isnan(X_).sum()), "infinitos": int(np.isinf(X_).sum())})
finitos = pd.DataFrame(filas).set_index(["variante", "conjunto"])
display(finitos.unstack("conjunto"))
if finitos[["NaN", "infinitos"]].values.sum():
    raise RuntimeError("Hay valores no finitos")
''')
code(r'''
# Sub-bandas en que se aplicó la regla de degenerada (curtosis = 0), en entrenamiento
filas = []
for w in C.WAVELETS:
    cur = columnas_wavelet(w, "entrenamiento").reshape(-1, 6, 5)[:, :, C.NOMBRES_WAVELET.index("curtosis")]
    filas.append({"wavelet": w, "sub-bandas": cur.size, "degeneradas": int((cur == 0).sum()), "%": 100 * (cur == 0).mean()})
pd.DataFrame(filas).set_index("wavelet")
''')
md(r'''
### 3.1 ¿Separan las clases? Un vistazo antes de modelar

Mediana por clase de la energía relativa y de la curtosis en cada sub-banda (db7). Es solo descriptivo: no se elige
nada con esto.
''')
code(r'''
V = columnas_wavelet("db7", "entrenamiento").reshape(-1, 6, 5)
for j, nombre in [(C.NOMBRES_WAVELET.index("energia_rel"), "Energía relativa"), (C.NOMBRES_WAVELET.index("curtosis"), "Curtosis"),
                  (C.NOMBRES_WAVELET.index("entropia"), "Entropía")]:
    display(Markdown(f"**{nombre}** (mediana por clase)"))
    display(pd.DataFrame(V[:, :, j], columns=C.BANDAS_DWT).assign(clase=eventos.clase.values).groupby("clase").median().round(3))
''')

md(r'''
## 4. Validación cruzada anidada por paciente: Gradient Boosting con cada wavelet

`base62` es exactamente el Gradient Boosting del paso D del Experimento 1; se reutiliza su resultado guardado.
''')
code(r'''
CV = {}
CLAVE_CV = {"base62": "cv_D_Gradient Boosting", **{w: f"cv_E3_{w}" for w in C.WAVELETS}}
for v in list(C.WAVELETS) + ["base62"]:
    t0 = time.time()
    CV[v] = C.validacion_anidada("Gradient Boosting", variante(v, "entrenamiento"), y, EXTERNOS, INTERNOS, CLAVE_CV[v])
    print(f"{v}: {time.time() - t0:.0f} s")

def f1_disc_por_pliegue(P):
    pred = P.argmax(1)
    return np.array([C.f1_clase(y[b], pred[b]) for _, b in EXTERNOS])
''')

md(r'''
### 4.1 Elección de la wavelet (regla de 1 EE)
''')
code(r'''
ELEGIDA, tabla_eleccion = C.elegir_por_1ee({w: f1_disc_por_pliegue(CV[w][0]) for w in C.WAVELETS}, C.WAVELETS)
por_pliegue = pd.DataFrame({w: f1_disc_por_pliegue(CV[w][0]) for w in C.WAVELETS},
                           index=[f"pliegue {k}" for k in range(len(EXTERNOS))]).T
tabla_eleccion = tabla_eleccion.join(por_pliegue)
tabla_eleccion.to_csv(C.RESULTADOS / "wavelets_eleccion.csv")
display(tabla_eleccion.round(2))
display(Markdown(f"**Wavelet elegida: `{ELEGIDA}`**"))
''')

md(r'''
### 4.2 Fusión con la línea base y tabla de la validación cruzada
''')
code(r'''
FUSION = f"base62 + {ELEGIDA}"
CLAVE_CV[FUSION] = f"cv_E3_base62+{ELEGIDA}"
t0 = time.time()
CV[FUSION] = C.validacion_anidada("Gradient Boosting", variante(FUSION, "entrenamiento"), y, EXTERNOS, INTERNOS, CLAVE_CV[FUSION])
print(f"{FUSION}: {time.time() - t0:.0f} s")

VARIANTES = list(C.WAVELETS) + ["base62", FUSION]
filas = []
for v in VARIANTES:
    P = CV[v][0]
    m = C.metricas(y, P)
    filas.append({"variante": v, "columnas": variante(v, "entrenamiento").shape[1], **C.resumen_con_ic(y, P.argmax(1), pacientes),
                  **{k: m[k] for k in ["Sensibilidad Discontinuo", "Precisión Discontinuo", "AUPRC Discontinuo", "F1 Continuo", "F1 Normal"]}})
tabla_cv = pd.DataFrame(filas).set_index("variante")
tabla_cv.to_csv(C.RESULTADOS / "wavelets_cv.csv")
tabla_cv.round(1)
''')
md(r'''
### 4.3 Diferencias pareadas contra `base62` en la validación cruzada
''')
code(r'''
filas = []
for v in VARIANTES:
    if v == "base62":
        continue
    for metrica, nm in [("disc", "F1 Discontinuo"), ("macro", "F1 macro")]:
        filas.append({"variante": v, "métrica": nm, **C.diferencia_pareada(y, CV[v][0].argmax(1), CV["base62"][0].argmax(1), pacientes, metrica=metrica)})
dif_cv = pd.DataFrame(filas).set_index(["variante", "métrica"])
dif_cv.to_csv(C.RESULTADOS / "wavelets_cv_diferencias.csv")
dif_cv.round(3)
''')
md(r'''
### 4.4 Comprobación de la rejilla en cada variante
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
Experimento 1: la rejilla basta si salir de ella no mejora el F1 interno en más de 1 EE.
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
    mas_alla.to_csv(C.RESULTADOS / "wavelets_mas_alla_del_borde.csv", index=False)
else:
    print("Ninguna variante tiene un parámetro en el mismo extremo ampliable en la mayoría de los pliegues.")
mas_alla.round(2)
''')

md(r'''
## 5. Prueba oficial

Modelo final de cada variante: búsqueda en rejilla con todo el entrenamiento (pliegues `final`) y reajuste. Se evalúan
**todas** las variantes, también las wavelets que no se eligieron.
''')
code(r'''
FINALES = {}
for v in VARIANTES:
    clave = "final_D_Gradient Boosting" if v == "base62" else f"final_E3_{v.replace(' + ', '+')}"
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
tabla_prueba.to_csv(C.RESULTADOS / "wavelets_prueba_oficial.csv")
tabla_prueba.round(1)
''')
code(r'''
yt = np.searchsorted(C.CLASES, EV["inter"].clase.values)
pac_t = EV["inter"].paciente.values
comparaciones = [(ELEGIDA, "principal"), (FUSION, "segunda preespecificada")] + \
                [(w, "exploratoria") for w in C.WAVELETS if w != ELEGIDA]
filas = []
for v, papel in comparaciones:
    for metrica, nm in [("disc", "F1 Discontinuo"), ("macro", "F1 macro")]:
        filas.append({"comparación": f"{v} − base62", "papel": papel, "métrica": nm,
                      **C.diferencia_pareada(yt, PRED[("inter", v)], PRED[("inter", "base62")], pac_t, metrica=metrica)})
dif_inter = pd.DataFrame(filas).set_index(["comparación", "métrica"])
dif_inter.to_csv(C.RESULTADOS / "wavelets_inter_diferencias.csv")
dif_inter.round(3)
''')
md(r'''
**Regla de lectura.** Se habla de **mejora** solo si el límite inferior del IC 95 % de la diferencia es mayor que 0
**y** el valor p de permutación es ≤ 0.05; de **empeoramiento**, en el caso simétrico. En cualquier otro caso el resultado
es **no concluyente**: los datos no distinguen los métodos, lo cual **no** significa que sean equivalentes. Las
comparaciones exploratorias no se interpretan como hallazgos aunque pasen la regla.

## 6. Figura principal
''')
code(r'''
orden = list(C.WAVELETS) + ["base62", FUSION]
etiquetas = ["Haar", "db4", "db7", "sym7", "db8", "Baseline\n(62 variables)", f"Baseline +\n{ELEGIDA}"]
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
    ax.axvspan(C.WAVELETS.index(ELEGIDA) - 0.5, C.WAVELETS.index(ELEGIDA) + 0.5, color="#e8f0fb", zorder=-1)
    ax.axvspan(4.5, 5.5, color="#f2f2f2", zorder=-1)
    ax.set_xticks(x, etiquetas); ax.set(title=titulo, ylim=(0, 100)); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
axs[0].set_ylabel("%"); axs[0].legend(loc="upper left", frameon=False)
fig.suptitle(f"Gradient Boosting con las mismas particiones y la misma rejilla; sombreado azul = wavelet elegida en la CV ({ELEGIDA}); "
             "barras = IC 95 % por paciente", fontsize=10)
fig.tight_layout(); fig.savefig(C.FIG / "wavelets_resultados.png", dpi=200, bbox_inches="tight"); plt.show()
''')
md(r'''
## 7. Conclusiones

*(Se redactan con los resultados de la corrida.)*
''')

nb = nbf.v4.new_notebook()
nb["cells"] = CELDAS
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "COMIA_03_Wavelets.ipynb")
print("COMIA_03_Wavelets.ipynb:", len(CELDAS), "celdas")
