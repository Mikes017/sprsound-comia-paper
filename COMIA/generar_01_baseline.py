"""Genera COMIA_01_Baseline.ipynb (Experimento 1: reproducción y corrección de la línea base)."""
import nbformat as nbf

CELDAS = []
def md(s): CELDAS.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): CELDAS.append(nbf.v4.new_code_cell(s.strip("\n")))

# =====================================================================================================================
md(r'''
# COMIA 01 · Reproducción y corrección de la línea base

**Proyecto:** *Physics-Inspired Multiscale Acoustic Features for Pediatric Respiratory Sound Classification.*

**Para qué sirve este notebook.** Antes de proponer variables nuevas (Experimento 2), hay que garantizar dos cosas:
1. que los resultados del proyecto anterior (`SPRSound_proyecto.ipynb`) **se reproducen número por número**, y
2. que la línea base contra la que vamos a comparar está **corregida** y evaluada en las **mismas condiciones** que
   usarán todos los experimentos siguientes (mismas particiones por paciente, mismas exclusiones, mismo procedimiento).

**El problema científico** es el bajo desempeño en la clase **Discontinuo** (crepitantes) con pacientes nuevos. Por eso
la métrica principal es el **F1 de Discontinuo en la prueba inter**. El F1 macro es la secundaria. Las dos se reportan
con intervalos de confianza por **bootstrap agrupado por paciente**.

### Las instrucciones y dónde se cumple cada una

| # | Instrucción | Sección |
|---|---|---|
| 1 | Copia del notebook original con el nombre `COMIA_01_Baseline` | todo el notebook: la lectura, el preprocesamiento y las 62 variables se copiaron a `comia.py` sin cambios, salvo lo marcado como *CORRECCIÓN* |
| 2 | Conservar la lectura WAV/JSON, el preprocesamiento y las tres clases | 1 |
| 3 | Mantener las exclusiones de eventos mixtos y grabaciones de mala calidad | 1 |
| 4 | Duración de eventos cortos calculada antes del relleno con ceros | 2 |
| 5 | Último cuadro anclado al final del evento, comparado con el original | 2, 3 y 6 |
| 6 | Ninguna variable NaN o infinita | 3 |
| 7 | Pesos de XGBoost con las etiquetas de entrenamiento de cada pliegue interno | 6 (paso B) |
| 8 | Volver a ejecutar regresión logística, XGBoost y Gradient Boosting | 6 y 8 |
| 9 | Guardar las particiones por paciente para todos los experimentos | 4 |
| — | Validación cruzada anidada por paciente con búsqueda en rejilla, para los modelos clásicos, random forest y boosting (sin stacking ni metamodelos) | 5, 6 y 7 |

### Cómo se separan los efectos: una escalera de cambios

Cada paso cambia **una sola cosa** respecto al anterior. Así, cualquier diferencia se puede atribuir a su causa.

| Paso | Variables | Pesos de XGBoost | Búsqueda de hiperparámetros | Modelos |
|---|---|---|---|---|
| **A. Reproducción** | originales | originales (con fuga interna) | aleatoria, 15 configuraciones (como el original) | RL, RF, GB, XGB |
| **B. Pesos corregidos** | originales | dentro de cada ajuste | aleatoria | XGB (los demás no cambian: ya calculaban sus pesos dentro de `fit`) |
| **C. Variables corregidas** | duración real + último cuadro anclado | dentro de cada ajuste | aleatoria | RL, RF, GB, XGB |
| **D. Línea base nueva** | corregidas | dentro de cada ajuste | **rejilla completa**, justificada parámetro por parámetro | RL, árbol, SVM, k vecinos, RF, GB, XGB |

El **paso D** es la línea base del artículo. Los pasos A a C documentan de dónde viene cada cambio respecto a los
resultados anteriores, que se conservan como referencia histórica.

### Decisiones metodológicas y de dónde vienen

Revisamos la propuesta de protocolo de Edgar (`sprsound-multiscale/docs/statistical_plan.md`). Adoptamos lo que está
fundamentado y descartamos lo que solo agrega trámite:

| Adoptado | Por qué |
|---|---|
| Excluir de la evaluación la grabación de intra idéntica a una de entrenamiento | Es el mismo audio; evaluar con él mide memoria, no generalización. Aquí se detecta comparando la huella del audio, no con una lista a mano |
| Intra se reporta aparte, rotulada "pacientes ya vistos" | Sus 162 pacientes también están en entrenamiento; no dice nada sobre pacientes nuevos |
| Métrica principal F1 Discontinuo en inter; F1 macro secundaria | Es el problema científico que pide resolver la doctora |
| Bootstrap por paciente y diferencias **pareadas** (los mismos pacientes en cada remuestra), con prueba de permutación por paciente | El paciente es la unidad independiente; comparar variantes con los mismos pacientes reduce la varianza de la diferencia |
| Referencia trivial "siempre Discontinuo" | Superar a "siempre Normal" (F1 Discontinuo = 0) no dice nada |
| Ninguna variante se elige con la prueba oficial | Todas las variantes se evalúan y se reportan, salgan como salgan |

| Descartado o cambiado | Por qué |
|---|---|
| Semilla 42 para los pliegues | Rompe la reproducción de los números anteriores. Se conservan las semillas del original (0 y k + 1) |
| Puertas de aprobación, contratos de datos y capas bronze/silver/gold | Para 2,683 grabaciones no aportan validez; la validez la dan las comprobaciones ejecutables de este notebook |
| "La prueba oficial se abre una sola vez" | La prueba inter ya se usó en el proyecto anterior. Se declara en el artículo y se compensa sin elegir nada con ella |

**Tiempo de ejecución:** de una a dos horas la primera vez. Todo lo lento se guarda en `_cache/`; las corridas siguientes
tardan minutos.
''')

code(r'''
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")      # 4 búsquedas en paralelo x 4 hilos = 16 núcleos
import time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from sklearn.base import clone
import comia as C
warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
AZUL, NARANJA, GRIS = "#257de0", "#f47230", "#8a8a8a"
print("Datos en:", C.DATOS)
''')

# =====================================================================================================================
md(r'''
## 1. Datos, preprocesamiento y exclusiones

Lectura y preprocesamiento iguales al original. Cada grabación se lee en [-1, 1) y se le resta su media. Las tres clases
son Normal, Continuo (Wheeze, Rhonchi, Stridor) y Discontinuo (Fine y Coarse Crackle).

Exclusiones, que serán las mismas en todos los experimentos:
1. **Evento mixto** (Wheeze+Crackle): pertenece a dos clases a la vez. Ya se excluía en el original.
2. **Grabación de mala calidad** ("Poor Quality"): la regla se mantiene; se comprueba cuántos eventos afecta.
3. **Audio duplicado en entrenamiento**: un evento de prueba cuya grabación es idéntica, muestra por muestra, a una de
   entrenamiento.
''')
code(r'''
grabaciones, todos = C.cargar_tablas()
todos = C.marcar_exclusiones(grabaciones, todos)
print(f"{len(grabaciones):,} grabaciones, {len(todos):,} eventos, {grabaciones.paciente.nunique()} pacientes")

excl = (todos.assign(motivo=todos.motivo_exclusion.replace("", "incluido"))
        .pivot_table(index="motivo", columns="conjunto", values="id_evento", aggfunc="count", fill_value=0))
display(excl[["entrenamiento", "inter", "intra"]])

malas = grabaciones[grabaciones.etiqueta == "Poor Quality"]
print(f"Grabaciones 'Poor Quality': {len(malas)}; eventos que contienen: {malas.n_eventos.sum()}")
dup = grabaciones[grabaciones.huella.duplicated(keep=False)].sort_values("huella")
display(dup[["conjunto", "grabacion", "paciente", "duracion_s", "huella"]])
''')
md(r'''
**Lo que comprobamos:**
- Las grabaciones de mala calidad **no tienen eventos anotados**: la regla se mantiene, pero no cambia ningún dato.
- Hay **una** grabación de intra con el mismo audio que una de entrenamiento (misma huella MD5, nombres distintos). Sus
  eventos se excluyen de la evaluación. La copia de entrenamiento se conserva.
- El entrenamiento queda con los mismos **6,626 eventos** del original.
''')
code(r'''
def seleccion(conj, excluir_duplicado=True):
    """Eventos de un conjunto con clase válida. excluir_duplicado=False reproduce el conjunto del original."""
    m = (todos.conjunto == conj) & todos.clase.isin(C.CLASES)
    if excluir_duplicado:
        m &= todos.motivo_exclusion == ""
    return todos[m].reset_index(drop=True)

eventos = seleccion("entrenamiento")
y = np.searchsorted(C.CLASES, eventos.clase.values)
pacientes = eventos.paciente.values
if len(eventos) != 6626 or not (seleccion("entrenamiento", False).id_evento == eventos.id_evento).all():
    raise RuntimeError("El entrenamiento no coincide con el del original")
pd.crosstab(eventos.clase, "eventos").T
''')

# =====================================================================================================================
md(r'''
## 2. Revisión de `describir_evento()`

`describir_evento()` divide cada evento en cuadros de 512 muestras (64 ms) con paso de 256 (50 % de traslape), calcula
30 variables por cuadro y resume el evento en 62 números: la media y la desviación de las 30 variables, la duración y
la curtosis máxima.

Tenía dos problemas:

1. **La duración se medía después del relleno con ceros.** Un evento de menos de 512 muestras quedaba con duración de
   0.064 s, fuera cual fuera su duración real.
2. **Se descartaban las muestras finales.** `range(0, len(seg) - 512 + 1, 256)` solo crea los cuadros que caben
   completos. Si el evento no es múltiplo exacto del paso, se pierden hasta 255 muestras finales (32 ms). En ese hueco
   cabe más de un crepitante fino (~5 ms).

La versión corregida (`C.describir_evento`) mide la duración antes de rellenar y agrega un último cuadro que empieza en
`len(seg) - 512` cuando el último cuadro regular no llega al final. La versión original se conserva literal
(`C.describir_evento_original`) para reproducir y comparar.

### 2.1 Pruebas con señales sintéticas

Cada fila es una de las comprobaciones que pide la doctora, ejecutada sobre una señal construida a propósito.
''')
code(r'''
rng = np.random.default_rng(0)
casos = {
    "largo exacto (512 + 10×256)": rng.normal(size=512 + 10 * 256).astype(np.float32),
    "largo con sobrante (4,000)": rng.normal(size=4000).astype(np.float32),
    "corto (300 muestras)": rng.normal(size=300).astype(np.float32),
    "justo 512": rng.normal(size=512).astype(np.float32),
    "una muestra": np.array([0.3], dtype=np.float32),
    "silencio (ceros)": np.zeros(3000, dtype=np.float32),
    "constante 0.5": np.full(3000, 0.5, dtype=np.float32),
}
filas = []
for nombre, s in casos.items():
    W = C.obtener_cuadros(s, C.N_CUADRO, C.PASO, anclar=True)
    Wo = C.obtener_cuadros(s, C.N_CUADRO, C.PASO, anclar=False)
    F = C.variables_espectrales(W, C.HANN, C.FREQS, C.MEL)
    v, vo = C.describir_evento(s), C.describir_evento_original(s)
    inicios = [len(np.pad(s, (0, max(0, 512 - len(s))))) - 512]          # inicio esperado del último cuadro
    filas.append({"caso": nombre, "muestras": len(s),
                  "cuadros (orig → corr)": f"{len(Wo)} → {len(W)}",
                  "todos de 512": W.shape[1] == 512,
                  "cubre el final": len(s) <= 512 or np.array_equal(W[-1], s[-512:]),
                  "muestras perdidas en el original": C.muestras_descartadas(len(s), 512, 256),
                  "30 por cuadro": F.shape[1] == 30, "62 en total": len(v) == 62, "todo finito": bool(np.isfinite(v).all()),
                  "duración corregida (s)": v[60], "duración real (s)": len(s) / C.FS, "duración original (s)": vo[60]})
pruebas = pd.DataFrame(filas).set_index("caso")
display(pruebas)

try:
    C.describir_evento(np.array([], dtype=np.float32)); vacio = "NO lanzó error"
except ValueError as e:
    vacio = f"ValueError: {e}"
print("Evento sin muestras ->", vacio)

ok = (pruebas[["todos de 512", "cubre el final", "30 por cuadro", "62 en total", "todo finito"]].all().all()
      and np.allclose(pruebas["duración corregida (s)"], pruebas["duración real (s)"]) and vacio.startswith("ValueError"))
print("TODAS LAS PRUEBAS PASAN" if ok else "HAY PRUEBAS QUE FALLAN")
''')
md(r'''
**Cómo leer la tabla:**
- Con **largo exacto** el original ya cubría todo y el corregido no agrega cuadros: el ancla solo actúa cuando hace falta.
- Con **sobrante** (4,000 muestras) el original pierde las últimas 160 muestras (20 ms) y el corregido agrega un cuadro.
- En los **cortos** (300 muestras, una muestra) el original reportaba 0.064 s y el corregido la duración real.
- **Silencio y constante** dan valores finitos, gracias a los `+ 1e-12` y `+ 1e-9` que ya tenía `variables_espectrales`.
- El **evento vacío** se rechaza con un error explícito en lugar de producir un vector inventado.

### 2.2 ¿Cuánto importa en los datos reales?
''')
code(r'''
filas = []
for conj in ["entrenamiento", "inter", "intra"]:
    ev = seleccion(conj)
    largo = ((ev.fin_ms * C.FS / 1000).astype(int) - (ev.inicio_ms * C.FS / 1000).astype(int)).values
    perd = np.array([C.muestras_descartadas(n, 512, 256) for n in largo])
    filas.append({"conjunto": conj, "eventos": len(ev), "más cortos que 512": int((largo < 512).sum()),
                  "evento más corto (ms)": largo.min() / 8, "con muestras perdidas": int((perd > 0).sum()),
                  "pérdida media (ms)": perd.mean() / 8, "pérdida máxima (ms)": perd.max() / 8,
                  "% de la señal perdida": 100 * perd.sum() / largo.sum()})
display(pd.DataFrame(filas).set_index("conjunto").round(2))

ev = eventos.assign(largo=((eventos.fin_ms * C.FS / 1000).astype(int) - (eventos.inicio_ms * C.FS / 1000).astype(int)))
ev["perdida_ms"] = [C.muestras_descartadas(n, 512, 256) / 8 for n in ev.largo]
ev.groupby("clase").agg(eventos=("largo", "size"), duracion_mediana_ms=("largo", lambda s: s.median() / 8),
                        perdida_media_ms=("perdida_ms", "mean")).round(1)
''')
md(r'''
**Lo que vemos:**
- **Ningún evento dura menos de 512 muestras** en ninguno de los tres conjuntos. Corregir la duración **no cambia ningún
  valor** con estos datos. Es una corrección de robustez, y el artículo **no debe atribuirle mejoras**.
- El **último cuadro sí importa**: casi todos los eventos pierden muestras finales, en promedio unos 15 ms y hasta 31 ms
  (~1 % de la señal). La pérdida es parecida en las tres clases, así que no sesga a ninguna. Pero un crepitante dura
  ~5 ms: los que caen al final del evento no se veían.
''')

# =====================================================================================================================
md(r'''
## 3. Las 62 variables en los tres conjuntos, original y corregida
''')
code(r'''
CONJ_WAV = {"entrenamiento": "train_wav", "inter": "test_wav", "intra": "test_wav"}
def matriz(conj, version, excluir_duplicado=True):
    ev = seleccion(conj, excluir_duplicado)
    fn = C.describir_evento_original if version == "original" else C.describir_evento
    clave = f"X_{version}_{conj}" + ("" if excluir_duplicado else "_con_duplicado")
    return C.guardado(clave, lambda: C.variables_eventos(ev, CONJ_WAV[conj], fn, 62)), np.searchsorted(C.CLASES, ev.clase.values), ev

t0 = time.time()
D = {}
for version in ["original", "corregida"]:
    for conj in ["entrenamiento", "inter", "intra"]:
        D[(version, conj)] = matriz(conj, version)
D[("original", "intra_con_duplicado")] = matriz("intra", "original", excluir_duplicado=False)
print(f"({time.time() - t0:.0f} s)")

filas = []
for (version, conj), (Xc, yc, _) in D.items():
    filas.append({"versión": version, "conjunto": conj, "eventos": Xc.shape[0], "variables": Xc.shape[1],
                  "valores NaN": int(np.isnan(Xc).sum()), "valores infinitos": int(np.isinf(Xc).sum())})
tabla_finitos = pd.DataFrame(filas).set_index(["versión", "conjunto"])
display(tabla_finitos)
if tabla_finitos[["valores NaN", "valores infinitos"]].values.sum() > 0:
    raise RuntimeError("Hay valores no finitos")

Xo, Xc_ = D[("original", "entrenamiento")][0], D[("corregida", "entrenamiento")][0]
cambio = np.abs(Xc_ - Xo) / (np.abs(Xo).mean(0) + 1e-12)
familias = {"MFCC": [i for i, n in enumerate(C.NOMBRES) if n.startswith("mfcc")],
            "bandas": [i for i, n in enumerate(C.NOMBRES) if n.startswith("banda")],
            "físicas": [i for i, n in enumerate(C.NOMBRES) if not n.startswith(("mfcc", "banda")) and n not in ("duracion_s", "curtosis_max")],
            "curtosis máxima": [C.NOMBRES.index("curtosis_max")], "duración": [C.NOMBRES.index("duracion_s")]}
display(pd.DataFrame({f: {"eventos con algún cambio (%)": 100 * (cambio[:, ix].max(1) > 0).mean(),
                          "cambio relativo mediano (%)": 100 * np.median(cambio[:, ix][cambio[:, ix] > 0]) if (cambio[:, ix] > 0).any() else 0.0}
                      for f, ix in familias.items()}).T.round(2))
''')
md(r'''
**Lo que comprobamos:**
- **Ningún valor NaN ni infinito** en ningún conjunto ni versión. Además, la versión corregida lanza un error si alguna
  vez aparece uno.
- La **duración** no cambia en ningún evento, como se anticipó en 2.2.
- El último cuadro anclado cambia ligeramente casi todos los vectores: la media y la desviación ahora incluyen un cuadro
  más. La **curtosis máxima** cambia solo en los eventos cuyo cuadro final tiene un pico mayor que los anteriores.
''')

# =====================================================================================================================
md(r'''
## 4. Particiones por paciente: se crean una vez, se guardan y se reutilizan

- **Externas:** `StratifiedGroupKFold(5)` agrupado por paciente y estratificado por clase, con la semilla del original (0).
- **Internas:** dentro del entrenamiento de cada pliegue externo `k`, `StratifiedGroupKFold(3)` con semilla `k + 1`
  (como el original).
- **Finales:** 3 pliegues sobre todo el entrenamiento, para elegir los hiperparámetros del modelo que se evalúa en la
  prueba oficial (semilla 101, como el original).
- **Regla:** los pliegues internos (semilla 7) con que el original eligió la regla de decisión del 78.9 %.

Se guardan en `resultados/particiones_entrenamiento.csv`, una fila por evento con su `id_evento`. Todos los
experimentos las **leen de ese archivo**; si los eventos no coinciden, la lectura falla.
''')
code(r'''
RUTA_PART = C.RESULTADOS / "particiones_entrenamiento.csv"
tabla_part = C.crear_particiones(eventos, y)
if RUTA_PART.exists():
    # Se compara como texto (lo que queda escrito en el CSV) para que los tipos al leer no importen.
    guardada = pd.read_csv(RUTA_PART, dtype=str)
    nueva = tabla_part.reset_index(drop=True).astype(str)
    if not (guardada.shape == nueva.shape and guardada.columns.equals(nueva.columns) and (guardada.values == nueva.values).all()):
        raise RuntimeError("Las particiones guardadas no coinciden con las que se generan ahora")
    print("Las particiones generadas ahora son idénticas a las guardadas.")
else:
    tabla_part.to_csv(RUTA_PART, index=False)
tabla_part = pd.read_csv(RUTA_PART)
EXTERNOS, INTERNOS, FINAL, REGLA = C.leer_particiones(tabla_part, eventos)
problemas = C.verificar_particiones(tabla_part)
print("Pacientes compartidos entre entrenamiento y validación:", problemas if problemas else "ninguno, en ninguna división")

filas = []
for k, (a, b) in enumerate(EXTERNOS):
    fila = {"pliegue externo": k + 1, "eventos de validación": len(b), "pacientes de validación": len(set(pacientes[b]))}
    for c, nombre in enumerate(C.CLASES):
        fila[f"eventos {nombre}"] = int((y[b] == c).sum())
        fila[f"pacientes con {nombre}"] = len(set(pacientes[b][y[b] == c]))
    minimo = min(len(set(pacientes[a][ib][y[a][ib] == C.DISC])) for _, ib in INTERNOS[k])
    fila["mín. pacientes con Discontinuo en un pliegue interno"] = minimo
    filas.append(fila)
pd.DataFrame(filas).set_index("pliegue externo")
''')
md(r'''
**¿Por qué 5 externos y 3 internos?** La limitante es la clase Discontinuo: solo **76 pacientes** de entrenamiento
tienen al menos un crepitante, y pocos concentran la mayoría. Con 5 pliegues externos, cada validación tiene entre 10 y
20 pacientes con Discontinuo. Con 10 quedarían alrededor de 8, y el F1 de cada pliegue dependería de uno o dos niños. Con
3 internos, cada búsqueda valida sobre al menos el número de pacientes que muestra la última columna. La tabla lo
comprueba para estas particiones.
''')

# =====================================================================================================================
md(r'''
## 5. Registro de parámetros

Toda constante del procedimiento queda aquí con su origen y su justificación. Las que se pueden comprobar con datos se
comprueban en la sección 7.

### 5.1 Variables (sin cambios respecto al original)
''')
code(r'''
pd.DataFrame([
    ("Frecuencia de muestreo", "8,000 Hz", "SPRSound (Zhang et al. 2022, §III-B); leer_wav rechaza otro formato"),
    ("Cuadro", "512 muestras = 64 ms, ventana de Hann", "Resolución de 15.6 Hz, suficiente para separar tonos de sibilancias (>100 Hz); estándar en análisis espectral de corto plazo"),
    ("Paso", "256 muestras (50 % de traslape)", "Con Hann, 50 % de traslape hace que cada muestra pese igual en el promedio de cuadros"),
    ("Banco mel", "26 filtros, 50 a 4,000 Hz", "Configuración clásica de MFCC (Davis y Mermelstein 1980); 4 kHz es la frecuencia de Nyquist"),
    ("MFCC", "13 coeficientes", "Estándar en audio respiratorio y de voz"),
    ("Bandas", "8 bandas log-espaciadas, 50 a 4,000 Hz", "Resolución relativa constante; el EDA mostró que la energía útil está por debajo de ~1 kHz, donde las bandas son más finas"),
    ("Resumen por evento", "media y desviación de 30 variables + duración + curtosis máxima = 62", "Igual que el original; la curtosis máxima conserva el pico más impulsivo"),
], columns=["parámetro", "valor", "justificación"]).set_index("parámetro")
''')
md(r'''
### 5.2 Parámetros fijos de los modelos
''')
code(r'''
pd.DataFrame(C.PARAMETROS_FIJOS, columns=["modelo", "parámetro", "justificación / comprobación"])
''')
md(r'''
### 5.3 Rejillas de búsqueda (paso D)

Criterio de búsqueda: **F1 macro** en los pliegues internos, como el original. Se mantiene en lugar del F1 Discontinuo
porque usa las tres clases y no depende solo de los ~50 pacientes con crepitantes de cada pliegue interno. Además, así la
comparación con los resultados históricos es directa. Para reportar se usan las dos métricas.
''')
code(r'''
reg = pd.DataFrame(C.REGISTRO_REJILLAS, columns=["modelo", "parámetro", "valores", "justificación"])
reg["combinaciones del modelo"] = reg.modelo.map({m: int(np.prod([len(v) for v in r.values()])) for m, r in C.REJILLAS.items()})
reg.set_index(["modelo", "parámetro"])
''')

# =====================================================================================================================
md(r'''
## 6. Validación cruzada anidada por paciente: la escalera A → D

Todas las predicciones son **fuera de muestra**. Cada evento se predice con un modelo que no vio a su paciente, y cuyos
hiperparámetros se eligieron sin ver a ese paciente. Las métricas se calculan una vez sobre las 6,626 predicciones. El
intervalo es el percentil 2.5–97.5 de 2,000 remuestras de pacientes completos.
''')
code(r'''
Xo = D[("original", "entrenamiento")][0]
Xc = D[("corregida", "entrenamiento")][0]
PASOS = {
    "A": dict(X=Xo, pesos="originales", busqueda="aleatoria", modelos=["Regresión logística", "Random forest", "Gradient Boosting", "XGBoost"]),
    "B": dict(X=Xo, pesos="corregidos", busqueda="aleatoria", modelos=["XGBoost"]),
    "C": dict(X=Xc, pesos="corregidos", busqueda="aleatoria", modelos=["Regresión logística", "Random forest", "Gradient Boosting", "XGBoost"]),
    "D": dict(X=Xc, pesos="corregidos", busqueda="rejilla", modelos=C.MODELOS_REJILLA),
}
CV = {}
for paso, cfg in PASOS.items():
    for nombre in cfg["modelos"]:
        t0 = time.time()
        CV[(paso, nombre)] = C.validacion_anidada(nombre, cfg["X"], y, EXTERNOS, INTERNOS, f"cv_{paso}_{nombre}",
                                                  pesos_xgb=cfg["pesos"], busqueda=cfg["busqueda"])
        print(f"paso {paso} · {nombre}: {time.time() - t0:.0f} s")
''')
md(r'''
### 6.1 Paso A: ¿se reproducen los resultados anteriores?
''')
code(r'''
HISTORICO_CV = {"Regresión logística": 75.886, "Random forest": 76.365, "Gradient Boosting": 77.978, "XGBoost": 74.208}
filas = []
for nombre, h in HISTORICO_CV.items():
    P = CV[("A", nombre)][0]
    f = C.metricas(y, P)["F1 macro"]
    filas.append({"modelo": nombre, "F1 macro histórico": h, "F1 macro reproducido": round(f, 3), "diferencia": round(f - h, 3)})
repro = pd.DataFrame(filas).set_index("modelo")
display(repro)
print("REPRODUCCIÓN EXACTA" if (repro.diferencia.abs() < 0.001).all() else "LA REPRODUCCIÓN NO COINCIDE")
''')
md(r'''
### 6.2 Resultados de los cuatro pasos
''')
code(r'''
filas = []
for (paso, nombre), (P, params, internos_f1, con_proba) in CV.items():
    m = C.metricas(y, P, con_proba=con_proba)
    filas.append({"paso": paso, "modelo": nombre, **C.resumen_con_ic(y, P.argmax(1), pacientes),
                  "F1 interno medio": 100 * np.mean(internos_f1),
                  **{k: m[k] for k in ["Exactitud balanceada", "F1 Continuo", "F1 Normal", "Sensibilidad Discontinuo",
                                       "Precisión Discontinuo", "AUPRC Discontinuo"]}})
tabla_cv = pd.DataFrame(filas).set_index(["paso", "modelo"])
tabla_cv.to_csv(C.RESULTADOS / "baseline_cv_escalera.csv")
tabla_cv.round(1)
''')
md(r'''
### 6.3 ¿Cuánto aporta cada cambio?

Diferencia **pareada** entre pasos consecutivos para el mismo modelo, con IC 95 % por bootstrap de pacientes y valor p
de una prueba de permutación por paciente (10,000 permutaciones). Cada fila aísla un solo cambio.
''')
code(r'''
def comparar(clave_a, clave_b, etiqueta):
    pa, pb = CV[clave_a][0].argmax(1), CV[clave_b][0].argmax(1)
    filas = []
    for metrica, nombre_m in [("disc", "F1 Discontinuo"), ("macro", "F1 macro")]:
        r = C.diferencia_pareada(y, pa, pb, pacientes, metrica=metrica)
        filas.append({"cambio": etiqueta, "modelo": clave_a[1], "métrica": nombre_m, **r})
    return filas

filas = comparar(("B", "XGBoost"), ("A", "XGBoost"), "B − A: pesos de XGBoost corregidos")
for nombre in PASOS["C"]["modelos"]:
    previo = ("B", nombre) if nombre == "XGBoost" else ("A", nombre)
    filas += comparar(("C", nombre), previo, "C − anterior: variables corregidas")
for nombre in PASOS["C"]["modelos"]:
    filas += comparar(("D", nombre), ("C", nombre), "D − C: rejilla en lugar de búsqueda aleatoria")
efectos = pd.DataFrame(filas).set_index(["cambio", "modelo", "métrica"])
efectos.to_csv(C.RESULTADOS / "baseline_efectos_pasos.csv")
efectos.round(3)
''')

# =====================================================================================================================
md(r'''
## 7. Comprobación de los hiperparámetros (paso D)

### 7.1 ¿El valor elegido cae en un extremo de la rejilla?

Si un parámetro numérico queda en un extremo **ampliable** en la mayoría de los pliegues, el óptimo podría estar fuera
de la rejilla y habría que ampliarla. Los **límites naturales** no cuentan como ampliables: `min_samples_leaf = 1`,
`n_neighbors = 1`, `max_features = 1.0`, `colsample_bytree = 1.0` y profundidad sin límite, porque no hay valores
más allá.

**Piloto.** Antes de la corrida completa se probaron las rejillas en el pliegue externo 0. k vecinos (k = 5) y la SVM
(gamma = 0.003) eligieron el extremo inferior, así que esas dos rejillas se ampliaron hacia abajo. Además, los
parámetros que tenían solo dos valores pasaron a tres, para poder hacer esta comprobación. La tabla siguiente es la
comprobación sobre la corrida completa, con las rejillas ya ampliadas.

**Segunda ampliación (XGBoost).** En la primera corrida completa, XGBoost eligió `n_estimators = 600` (el extremo) en
los 4 pliegues externos que alcanzaron a terminar, `max_depth = 6` (el extremo) en 3 de 4 y `colsample_bytree = 0.8`
(el extremo) en 3 de 4. Justo para esto sirve la comprobación, así que la rejilla se amplió hacia arriba sin quitar
valores: `n_estimators` 100 a 1200, `max_depth` 2 a 8, `colsample_bytree` hasta 1.0. Pasó de 108 a 288 combinaciones.
Los pliegues de XGBoost se recalcularon desde cero con la rejilla nueva; ningún resultado de la primera rejilla entra
en las tablas.

Con la rejilla ampliada, XGBoost todavía eligió extremos en la mayoría de los pliegues para algunos parámetros. En vez
de una tercera ampliación (más de 500 combinaciones), la sección 7.1.1 prueba directamente un paso más allá del borde.
''')
code(r'''
filas = []
for nombre in C.MODELOS_REJILLA:
    filas += C.revisar_bordes(nombre, CV[("D", nombre)][1])
bordes = pd.DataFrame(filas).set_index(["modelo", "parámetro"])
bordes.to_csv(C.RESULTADOS / "baseline_bordes_rejilla.csv")
bordes
''')
md(r'''
#### 7.1.1 Un paso más allá del borde

Para los modelos marcados con "ampliar", en lugar de agrandar toda la rejilla otra vez se prueba directamente si
salirse de ella ayuda. En cada pliegue externo se toma la combinación elegida y se evalúa con un parámetro a la vez
**un paso más allá del borde**, siguiendo la progresión de la rejilla (por ejemplo, `n_estimators` 1200 → 2400,
`max_depth` 8 → 10, `colsample_bytree` 0.5 → 0.31, `min_child_weight` 5 → 25), con los mismos pliegues internos.

**Regla de lectura, fijada antes de ver el resultado:** la rejilla se da por suficiente si salir del borde no mejora
el F1 interno en más de un error estándar (EE) en ningún pliegue. Si lo mejora en más de 1 EE en la mayoría de los
pliegues, se amplía.

La columna "reproduce la búsqueda" comprueba que el F1 recalculado de la combinación elegida coincide con el de la
búsqueda, o sea que se compara exactamente lo mismo.
''')
code(r'''
filas = []
for nombre in C.MODELOS_REJILLA:
    if not bordes.loc[nombre, "¿ampliar?"].str.startswith("sí").any():
        continue
    res = [C.guardado(f"cv_D_{nombre}_pliegue{k}", None)[4] for k in range(5)]
    filas += C.guardado(f"mas_alla_D_{nombre}", lambda: C.probar_mas_alla(
        nombre, CV[("D", nombre)][1], res, Xc, y, EXTERNOS, INTERNOS))
mas_alla = pd.DataFrame(filas)
mas_alla.to_csv(C.RESULTADOS / "baseline_mas_alla_del_borde.csv", index=False)
if len(mas_alla):
    mejora = mas_alla["diferencia"] > mas_alla["EE"]
    print("¿La búsqueda se reproduce exactamente?", "sí" if mas_alla["reproduce la búsqueda"].all() else "NO")
    print(f"Casos en que salir del borde mejora más de 1 EE: {mejora.sum()} de {len(mas_alla)}")
    print(f"Diferencia máxima: {mas_alla['diferencia'].max():.2f} puntos; EE mínimo: {mas_alla['EE'].min():.2f}")
    print("Veredicto:", "la rejilla es suficiente" if mejora.sum() == 0 else "revisar: hay mejoras mayores a 1 EE")
mas_alla.round({"F1 interno elegido": 2, "F1 interno más allá": 2, "diferencia": 2, "EE": 2})
''')
md(r'''
### 7.2 ¿Qué tan plano es el óptimo?

Para cada modelo y pliegue externo: el F1 interno de la mejor combinación, el de la segunda, y cuántas combinaciones
quedan a menos de 1 punto de la mejor. Si muchas combinaciones empatan, el resultado no depende de afinar la rejilla.
''')
code(r'''
filas = []
for nombre in C.MODELOS_REJILLA:
    for k in range(5):
        res = C.guardado(f"cv_D_{nombre}_pliegue{k}", None)[4]
        s = np.sort(res["mean_test_score"])[::-1] * 100
        filas.append({"modelo": nombre, "pliegue": k + 1, "combinaciones": len(s), "mejor": s[0], "segunda": s[1],
                      "a < 1 punto de la mejor": int((s >= s[0] - 1).sum())})
pd.DataFrame(filas).groupby("modelo").agg(combinaciones=("combinaciones", "first"), mejor_medio=("mejor", "mean"),
                                         segunda_media=("segunda", "mean"),
                                         a_menos_de_1_punto=("a < 1 punto de la mejor", "mean")).round(1)
''')
md(r'''
### 7.3 Número de iteraciones (Gradient Boosting) y de árboles (Random forest)

Estos dos se dejaron fijos (300). Aquí se comprueba que 300 está en la meseta: con los hiperparámetros elegidos en cada
pliegue externo, se mide el F1 interno al detener el modelo en distintos puntos.
''')
code(r'''
PASOS_IT = [50, 100, 200, 300, 450, 600]
curvas = {}
for nombre in ["Gradient Boosting", "Random forest"]:
    filas = []
    for k, (a, _) in enumerate(EXTERNOS):
        params = CV[("D", nombre)][1][k]
        f = C.guardado(f"curva_{nombre}_pliegue{k}", lambda: C.curva_iteraciones(nombre, params, Xc[a], y[a], INTERNOS[k], PASOS_IT))
        filas.append(pd.Series(f, index=PASOS_IT, name=f"pliegue {k + 1}"))
    curvas[nombre] = pd.DataFrame(filas)
    curvas[nombre].loc["media"] = curvas[nombre].mean()
    display(Markdown(f"**{nombre}**: F1 macro interno (%) según {'iteraciones' if nombre == 'Gradient Boosting' else 'árboles'}"))
    display(curvas[nombre].round(2))
''')
md(r'''
### 7.4 Convergencia de la regresión logística y modelos finales

Los modelos finales se eligen con una búsqueda en rejilla sobre **todo** el entrenamiento (pliegues `final`) y se
reajustan con todo el entrenamiento. Son los que se evalúan en la prueba oficial (sección 9).
''')
code(r'''
FINALES = {}
for nombre in C.MODELOS_REJILLA:
    FINALES[("D", nombre)] = C.modelo_final(nombre, Xc, y, FINAL, f"final_D_{nombre}")
for nombre in ["Regresión logística", "Gradient Boosting", "XGBoost"]:
    FINALES[("A", nombre)] = C.modelo_final(nombre, Xo, y, FINAL, f"final_A_{nombre}", pesos_xgb="originales", busqueda="aleatoria")

rl = FINALES[("D", "Regresión logística")][0][-1]
print(f"Regresión logística final: {int(rl.n_iter_.max())} iteraciones de {rl.max_iter} -> "
      f"{'convergió' if rl.n_iter_.max() < rl.max_iter else 'NO convergió'}")
pd.DataFrame([{"modelo": n, **{p.split('__')[-1]: v for p, v in FINALES[("D", n)][1].items()}} for n in C.MODELOS_REJILLA]).set_index("modelo")
''')

# =====================================================================================================================
md(r'''
## 8. Regla de decisión: el 78.9 % como referencia aparte

En el original, la regresión logística llegó a **78.9 %** de F1 macro cuando, en lugar de elegir la clase de mayor
probabilidad, se multiplicaban las probabilidades de Continuo y Discontinuo por factores elegidos en un bucle interno.
Ese número **no es comparable** con los de la regla convencional (argmax): la decisión tiene dos parámetros más. Se
reproduce aquí (paso A), se calcula igual para el paso D y se reporta siempre en tabla aparte.

**Los factores también son parámetros y se revisan igual que los de la rejilla.** El original los buscaba entre 0.5 y
3.0 en pasos de 0.25. Como solo importa la proporción entre clases, un factor de 0.5 para Continuo y Discontinuo
equivale a multiplicar Normal por 2. Si el factor elegido cae en 0.5 (el extremo inferior), el óptimo podría estar más
abajo. Por eso, además de la rejilla original (necesaria para reproducir el 78.9), se repite la búsqueda con la rejilla
**ampliada hacia abajo hasta 0.1**, con las mismas probabilidades internas.
''')
code(r'''
REJILLA_FACTORES = np.round(np.arange(0.5, 3.01, 0.25), 2)                                   # la del original
REJILLA_FACTORES_AMPLIADA = np.round(np.concatenate([np.arange(0.1, 0.5, 0.05), REJILLA_FACTORES]), 2)

def mejores_factores(y_, P, rejilla=REJILLA_FACTORES):
    tope, fac = -1, (1.0, 1.0)
    for fa in rejilla:
        for fb in rejilla:
            f = C.f1_macro(y_, (P * [fa, fb, 1]).argmax(1))
            if f > tope:
                tope, fac = f, (fa, fb)
    return fac

def regla(paso, nombre, X_, rejilla=REJILLA_FACTORES):
    cfg = PASOS[paso]
    P_ext, params = CV[(paso, nombre)][0], CV[(paso, nombre)][1]
    pred, fac = np.empty_like(y), []
    for k, (a, b) in enumerate(EXTERNOS):
        def internas():
            P = np.zeros((len(a), 3))
            for ia, ib in REGLA[k]:
                m = clone(C.modelo_base(nombre, cfg["pesos"], cfg["busqueda"])).set_params(**params[k])
                P[ib] = m.fit(X_[a][ia], y[a][ia]).predict_proba(X_[a][ib])
            return P
        f = mejores_factores(y[a], C.guardado(f"regla_{paso}_{nombre}_pliegue{k}", internas), rejilla)
        fac.append(f)
        pred[b] = (P_ext[b] * [f[0], f[1], 1]).argmax(1)
    return pred, fac

def en_borde(fac, rejilla):
    n = sum(min(f) == rejilla[0] or max(f) == rejilla[-1] for f in fac)
    return f"{n} de {len(fac)}"

filas = []
for paso, nombre, X_ in [("A", "Regresión logística", Xo), ("A", "Gradient Boosting", Xo), ("D", "Regresión logística", Xc)]:
    pa = CV[(paso, nombre)][0].argmax(1)
    filas.append({"paso": paso, "modelo": nombre, "regla": "argmax (convencional)", "F1 macro": C.f1_macro(y, pa),
                  "F1 Discontinuo": C.f1_clase(y, pa), "factores (Continuo, Discontinuo) por pliegue": "",
                  "pliegues con un factor en el borde": ""})
    for etiqueta, rej in [("factores, rejilla original (0.5 a 3)", REJILLA_FACTORES),
                          ("factores, rejilla ampliada (0.1 a 3)", REJILLA_FACTORES_AMPLIADA)]:
        pred, fac = regla(paso, nombre, X_, rej)
        filas.append({"paso": paso, "modelo": nombre, "regla": etiqueta, "F1 macro": C.f1_macro(y, pred),
                      "F1 Discontinuo": C.f1_clase(y, pred),
                      "factores (Continuo, Discontinuo) por pliegue": "; ".join(f"({a:g}, {b:g})" for a, b in fac),
                      "pliegues con un factor en el borde": en_borde(fac, rej)})
tabla_regla = pd.DataFrame(filas).set_index(["paso", "modelo", "regla"])
tabla_regla.to_csv(C.RESULTADOS / "baseline_regla_decision.csv")
tabla_regla.round(1)
''')

# =====================================================================================================================
md(r'''
## 9. Prueba oficial

- **Inter (pacientes nuevos, 41 niños):** el resultado principal. No comparte pacientes con el entrenamiento.
- **Intra (pacientes ya vistos):** resultado secundario. Sus pacientes también están en el entrenamiento.

Se evalúan **todos** los modelos del paso D, sin elegir ninguno con la prueba. Para comprobar la reproducción, los
modelos del paso A se evalúan además sobre los conjuntos del original (intra con la grabación duplicada).
''')
code(r'''
HISTORICO_PRUEBA = {("Regresión logística", "inter"): 61.587, ("Gradient Boosting", "inter"): 69.285, ("XGBoost", "inter"): 63.895,
                    ("Regresión logística", "intra"): 72.658, ("Gradient Boosting", "intra"): 74.796, ("XGBoost", "intra"): 73.989}
filas = []
for (nombre, conj), h in HISTORICO_PRUEBA.items():
    Xt, yt, _ = D[("original", "inter" if conj == "inter" else "intra_con_duplicado")]
    P, _ = C.probabilidades(FINALES[("A", nombre)][0], Xt)
    filas.append({"modelo": nombre, "conjunto": conj, "F1 macro histórico": h, "F1 macro reproducido": round(C.f1_macro(yt, P.argmax(1)), 3),
                  "F1 Discontinuo reproducido": round(C.f1_clase(yt, P.argmax(1)), 1)})
repro_prueba = pd.DataFrame(filas).set_index(["modelo", "conjunto"])
repro_prueba["diferencia"] = (repro_prueba["F1 macro reproducido"] - repro_prueba["F1 macro histórico"]).round(3)
display(repro_prueba)
print("REPRODUCCIÓN EXACTA" if (repro_prueba.diferencia.abs() < 0.001).all() else "LA REPRODUCCIÓN NO COINCIDE")
''')
code(r'''
PRED_PRUEBA = {}
filas = []
for conj in ["inter", "intra"]:
    Xt, yt, evt = D[("corregida", conj)]
    pac_t = evt.paciente.values
    pi = (yt == C.DISC).mean()
    filas.append({"conjunto": conj, "modelo": "siempre Normal", "F1 macro": C.f1_macro(yt, np.full_like(yt, 2)), "F1 Discontinuo": 0.0})
    filas.append({"conjunto": conj, "modelo": "siempre Discontinuo", "F1 macro": C.f1_macro(yt, np.full_like(yt, C.DISC)),
                  "F1 Discontinuo": 100 * 2 * pi / (1 + pi)})
    for nombre in C.MODELOS_REJILLA:
        P, con_proba = C.probabilidades(FINALES[("D", nombre)][0], Xt)
        PRED_PRUEBA[(conj, nombre)] = P.argmax(1)
        m = C.metricas(yt, P, con_proba=con_proba)
        filas.append({"conjunto": conj, "modelo": nombre, **C.resumen_con_ic(yt, P.argmax(1), pac_t),
                      **{k: m[k] for k in ["F1 Continuo", "F1 Normal", "Sensibilidad Discontinuo", "Precisión Discontinuo", "AUPRC Discontinuo"]}})
    print(f"{conj}: {len(yt)} eventos, {len(set(pac_t))} pacientes, {int((yt == C.DISC).sum())} Discontinuo de "
          f"{len(set(pac_t[yt == C.DISC]))} pacientes")
tabla_prueba = pd.DataFrame(filas).set_index(["conjunto", "modelo"])
tabla_prueba.to_csv(C.RESULTADOS / "baseline_prueba_oficial.csv")
tabla_prueba.round(1)
''')
md(r'''
### 9.1 ¿Cambió la prueba inter respecto al original?

Diferencia pareada en inter entre la línea base nueva (paso D) y la histórica (paso A), para los tres modelos de la
tabla de referencia.
''')
code(r'''
Xt_o, yt, evt = D[("original", "inter")]
pac_t = evt.paciente.values
if not (D[("corregida", "inter")][2].id_evento.values == evt.id_evento.values).all():
    raise RuntimeError("Inter no tiene los mismos eventos en las dos versiones")
filas = []
for nombre in ["Regresión logística", "Gradient Boosting", "XGBoost"]:
    pa = PRED_PRUEBA[("inter", nombre)]
    pb = C.probabilidades(FINALES[("A", nombre)][0], Xt_o)[0].argmax(1)
    for metrica, nm in [("disc", "F1 Discontinuo"), ("macro", "F1 macro")]:
        filas.append({"modelo": nombre, "métrica": nm, **C.diferencia_pareada(yt, pa, pb, pac_t, metrica=metrica)})
pd.DataFrame(filas).set_index(["modelo", "métrica"]).round(3)
''')

# =====================================================================================================================
md(r'''
## 10. Figura principal de la línea base
''')
code(r'''
cv_D = tabla_cv.loc["D"]
inter_D = tabla_prueba.loc["inter"].loc[C.MODELOS_REJILLA]
def rango(s):
    lo, hi = zip(*[map(float, t.split("–")) for t in s])
    return np.array(lo), np.array(hi)

fig, axs = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
x = np.arange(len(C.MODELOS_REJILLA))
for ax, met in zip(axs, ["F1 Discontinuo", "F1 macro"]):
    for j, (tabla, etq, col) in enumerate([(cv_D, "validación cruzada anidada", AZUL), (inter_D, "prueba inter (pacientes nuevos)", NARANJA)]):
        v = tabla[met].values
        lo, hi = rango(tabla[f"IC {met}"].values)
        pos = x + (j - 0.5) * 0.38
        ax.bar(pos, v, 0.36, color=col, label=etq, edgecolor="white", linewidth=1)
        ax.errorbar(pos, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#444", elinewidth=0.8, capsize=2)
    if met == "F1 Discontinuo":
        ref = tabla_prueba.loc[("inter", "siempre Discontinuo"), "F1 Discontinuo"]
        ax.axhline(ref, color=GRIS, ls="--", lw=1, label=f"referencia: siempre Discontinuo en inter ({ref:.0f})")
    ax.set_xticks(x, [n.replace(" (RBF)", "").replace("Regresión logística", "Reg. logística").replace("Árbol de decisión", "Árbol")
                      for n in C.MODELOS_REJILLA], rotation=20)
    ax.set(title=met, ylim=(0, 100)); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
axs[0].set_ylabel("%")
axs[0].legend(loc="upper left", frameon=False)
fig.suptitle("Línea base corregida (paso D): 62 variables, CV anidada por paciente con rejilla; barras = IC 95 % por paciente", fontsize=10)
fig.tight_layout(); fig.savefig(C.FIG / "baseline_cv_vs_inter.png", dpi=200, bbox_inches="tight"); plt.show()
''')

# =====================================================================================================================
md(r'''
## 11. Tabla para el artículo y resumen
''')
code(r'''
filas = []
for nombre in C.MODELOS_REJILLA:
    filas.append({"modelo": nombre,
                  "F1 macro CV anidada": f"{tabla_cv.loc[('D', nombre), 'F1 macro']:.1f} ({tabla_cv.loc[('D', nombre), 'IC F1 macro']})",
                  "F1 Discontinuo CV anidada": f"{tabla_cv.loc[('D', nombre), 'F1 Discontinuo']:.1f} ({tabla_cv.loc[('D', nombre), 'IC F1 Discontinuo']})",
                  "F1 macro inter": f"{tabla_prueba.loc[('inter', nombre), 'F1 macro']:.1f} ({tabla_prueba.loc[('inter', nombre), 'IC F1 macro']})",
                  "F1 Discontinuo inter": f"{tabla_prueba.loc[('inter', nombre), 'F1 Discontinuo']:.1f} ({tabla_prueba.loc[('inter', nombre), 'IC F1 Discontinuo']})",
                  "F1 macro intra (ya vistos)": round(tabla_prueba.loc[('intra', nombre), 'F1 macro'], 1)})
articulo = pd.DataFrame(filas).set_index("modelo")
articulo.to_csv(C.RESULTADOS / "baseline_tabla_articulo.csv")
articulo
''')
md(r'''
## 12. Conclusiones

1. **Reproducción exacta.** Con las variables, pesos y búsqueda del original (paso A) se obtienen exactamente los
   valores históricos, en la CV anidada (6.1) y en la prueba oficial (9). Todo lo que sigue parte de un punto de
   comparación verificado.

2. **La fuga en los pesos de XGBoost era el error con más efecto.** Calcular los pesos por clase con las etiquetas del
   entrenamiento externo y pasarlos a la búsqueda interna inflaba el F1 interno (79.9) y empeoraba la evaluación
   externa (74.2). Con los pesos calculados dentro de cada ajuste, XGBoost sube **+4.4 puntos de F1 macro** en la CV
   anidada (IC 95 % 2.7 a 6.4, p < 0.001). En la prueba inter, XGBoost del paso D supera al del original por **+5.9**
   (IC 2.5 a 8.8; incluye todos los cambios, pero los pasos C y D no mueven nada por sí solos). Explica por qué en el
   proyecto original XGBoost "empeoraba al ajustarlo".

3. **Las correcciones de las variables no cambian los resultados.** En estos datos ningún evento dura menos de 64 ms y
   el último cuadro sin anclar perdía en promedio 15 ms por evento (1.2 % de la señal). Todos los efectos del paso C
   están por debajo de 0.5 puntos, con intervalos que incluyen el cero. La corrección se mantiene porque es la
   definición correcta, pero no se presenta como mejora.

4. **La rejilla no cambia los resultados respecto a la búsqueda aleatoria** (paso D − C: todos los intervalos
   incluyen el cero). Los hiperparámetros quedaron comprobados:
   - ningún modelo, salvo XGBoost, eligió el mismo extremo ampliable en la mayoría de los pliegues (7.1);
   - en XGBoost, salir un paso del borde no mejoró el F1 interno en más de 1 EE en ninguno de 18 casos y lo empeoró
     en 16 (7.1.1);
   - el óptimo es plano (7.2) y los valores fijos de iteraciones (GB) y árboles (RF) están en la meseta de la curva
     (7.3).

5. **Línea base corregida (paso D).** Los métodos de ensamble basados en árboles son los mejores: XGBoost 78.9 y GB
   78.4 de F1 macro en CV anidada, y 69.8 y 69.7 en inter. Árbol y k vecinos quedan muy por debajo, sobre todo en
   crepitantes (k vecinos: 34 de F1 Discontinuo en CV, 20 en inter).

6. **La generalización a pacientes nuevos es el problema principal, y está en los crepitantes.** El F1 Discontinuo
   cae de alrededor de 65 en CV a alrededor de 42 en inter en los mejores modelos, con intervalos muy anchos (13
   pacientes con crepitantes en inter). Es el hueco que ataca el Experimento 2.

7. **La regla de decisión del 78.9 % es una referencia aparte, y el óptimo del original estaba en el borde.** Con la
   rejilla original, los factores elegidos son 0.5 (el extremo) en todos los pliegues. Con la rejilla ampliada los
   factores quedan dentro (0.15–0.25 para Continuo, 0.25–0.5 para Discontinuo) y el F1 macro sube a alrededor de 80,
   pero el F1 Discontinuo no cambia. La regla corrige la sobrepredicción de las clases minoritarias que provoca
   `class_weight="balanced"` en la regresión logística: es un ajuste de calibración y no una mejor capacidad para
   distinguir las clases. No se compara con los modelos de regla convencional.
''')

nb = nbf.v4.new_notebook()
nb["cells"] = CELDAS
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "COMIA_01_Baseline.ipynb")
print("COMIA_01_Baseline.ipynb:", len(CELDAS), "celdas")
