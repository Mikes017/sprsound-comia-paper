"""Código compartido por los notebooks COMIA_01 a COMIA_05 (línea base, multiescala, wavelets, agregación y tres ramas).

Todo lo que define las condiciones de evaluación vive aquí: lectura, exclusiones, cuadros, características, particiones,
modelos y métricas. Así los dos experimentos usan exactamente el mismo procedimiento, y una corrección se aplica en un solo
lugar. La lectura, el preprocesamiento y las 62 variables se copiaron del notebook original (SPRSound_proyecto.ipynb);
lo que cambia está marcado con "CORRECCIÓN".
"""
import glob, hashlib, json, os, pickle, wave
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dct, rfft, rfftfreq
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             make_scorer, roc_auc_score)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------------------------------------------------
# Rutas y constantes
# ---------------------------------------------------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
DATOS = Path(os.environ.get("SPRSOUND_DATOS", RAIZ.parent.parent / "SPRSound-main"))
CACHE = RAIZ / "_cache"
RESULTADOS = RAIZ / "resultados"
FIG = RAIZ / "figuras"
for _d in (CACHE, RESULTADOS, FIG):
    _d.mkdir(exist_ok=True)

FS = 8000
CLASE = {"Normal": "Normal", "Wheeze": "Continuo", "Rhonchi": "Continuo", "Stridor": "Continuo",
         "Fine Crackle": "Discontinuo", "Coarse Crackle": "Discontinuo"}
CLASES = np.array(["Continuo", "Discontinuo", "Normal"])          # orden alfabético = códigos 0, 1, 2
DISC = 1                                                         # código de la clase Discontinuo
CONJUNTOS = {"entrenamiento": ("train_json", "train_wav"),
             "inter": ("test_json/inter_test_json", "test_wav"),
             "intra": ("test_json/intra_test_json", "test_wav")}

# Semillas del notebook original. Se conservan para que la línea base sea reproducible número por número.
SEMILLA_EXTERNA = 0            # StratifiedGroupKFold(5) de la validación externa
SEMILLA_FINAL = 100            # búsqueda del modelo final con todo el entrenamiento


def guardado(nombre, fn):
    """Calcula fn() una vez y guarda el resultado en _cache/ (igual que en el notebook original).

    El guardado es atómico: se escribe a un archivo temporal, se fuerza al disco y solo entonces se renombra. Si el
    equipo se apaga a la mitad, queda el temporal (que se ignora) y nunca un .pkl incompleto. Si aun así un .pkl no se
    puede leer, se avisa y se recalcula."""
    ruta = CACHE / f"{nombre}.pkl"
    if ruta.exists():
        try:
            with open(ruta, "rb") as f:
                return pickle.load(f)
        except (EOFError, pickle.UnpicklingError) as e:
            print(f"AVISO: {ruta.name} estaba dañado ({type(e).__name__}); se recalcula")
            ruta.unlink()
    r = fn()
    tmp = ruta.with_name(ruta.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(r, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ruta)
    return r


def leer_guardado(nombre):
    """Lee un resultado de _cache/ sin calcularlo; None si todavía no existe."""
    ruta = CACHE / f"{nombre}.pkl"
    if not ruta.exists():
        return None
    with open(ruta, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------------------------------------------------
# Lectura (sin cambios respecto al original)
# ---------------------------------------------------------------------------------------------------------------------
def leer_wav(nombre, carpeta_wav="train_wav", centrar=True):
    """Audio en [-1, 1). Se usa `wave` porque la cabecera trae mal el campo block align y otros lectores la rechazan."""
    with wave.open(str(DATOS / carpeta_wav / f"{nombre}.wav")) as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, FS):
            raise ValueError(f"{nombre}: formato inesperado")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return x - x.mean() if centrar else x


def huella_audio(nombre, carpeta_wav):
    with wave.open(str(DATOS / carpeta_wav / f"{nombre}.wav")) as w:
        return hashlib.md5(w.readframes(w.getnframes())).hexdigest()


def cargar_tablas():
    """Una fila por grabación y una por evento, con el mismo código y el mismo orden que el notebook original.

    Agrega `id_evento` (grabación + posición del evento en su JSON), que identifica cada evento de forma estable para
    guardar las particiones, y la huella MD5 del audio de cada grabación.
    """
    filas_g, filas_e = [], []
    for conj, (carp_json, carp_wav) in CONJUNTOS.items():
        for f in sorted(glob.glob(str(DATOS / carp_json / "*.json"))):
            nombre = os.path.basename(f)[:-5]
            paciente, edad, genero, punto, _ = nombre.split("_")
            with open(f, encoding="utf-8") as fj:
                d = json.load(fj)
            with wave.open(str(DATOS / carp_wav / f"{nombre}.wav")) as w:
                n = w.getnframes()
            filas_g.append(dict(conjunto=conj, grabacion=nombre, paciente=paciente, edad=float(edad),
                                genero="masculino" if genero == "0" else "femenino", punto=punto,
                                etiqueta=d.get("record_annotation", d.get("recording_annotation")),
                                duracion_s=n / FS, n_eventos=len(d["event_annotation"]),
                                huella=huella_audio(nombre, carp_wav)))
            for i, e in enumerate(d["event_annotation"]):
                filas_e.append(dict(conjunto=conj, grabacion=nombre, id_evento=f"{conj}/{nombre}#{i}", paciente=paciente,
                                    edad=float(edad), punto=punto, inicio_ms=int(e["start"]), fin_ms=int(e["end"]),
                                    tipo=e["type"], clase=CLASE.get(e["type"])))
    grabaciones = pd.DataFrame(filas_g)
    todos = pd.DataFrame(filas_e)
    todos["duracion_s"] = (todos.fin_ms - todos.inicio_ms) / 1000
    todos.loc[todos.tipo == "Wheeze+Crackle", "clase"] = "Wheeze+Crackle"
    return grabaciones, todos


def marcar_exclusiones(grabaciones, todos):
    """Agrega `motivo_exclusion` (vacío = incluido). Reglas, en este orden:

    1. evento_mixto: Wheeze+Crackle pertenece a dos clases a la vez (se excluía en el original).
    2. mala_calidad: eventos de grabaciones "Poor Quality" (se mantiene la regla; en SPRSound no tienen eventos).
    3. audio_duplicado_en_train: evento de prueba cuya grabación es idéntica, muestra por muestra, a una de
       entrenamiento. Se detecta comparando la huella MD5 del audio, no con una lista escrita a mano.
    """
    todos = todos.copy()
    todos["motivo_exclusion"] = ""
    todos.loc[todos.clase == "Wheeze+Crackle", "motivo_exclusion"] = "evento_mixto"
    malas = set(grabaciones.loc[grabaciones.etiqueta == "Poor Quality", "grabacion"])
    todos.loc[(todos.motivo_exclusion == "") & todos.grabacion.isin(malas), "motivo_exclusion"] = "mala_calidad"
    huellas_train = set(grabaciones.loc[grabaciones.conjunto == "entrenamiento", "huella"])
    dup = set(grabaciones.loc[(grabaciones.conjunto != "entrenamiento") & grabaciones.huella.isin(huellas_train), "grabacion"])
    todos.loc[(todos.motivo_exclusion == "") & (todos.conjunto != "entrenamiento") & todos.grabacion.isin(dup),
              "motivo_exclusion"] = "audio_duplicado_en_train"
    return todos


def segmento(x, e):
    """Muestras del evento e dentro de la grabación x (misma conversión ms -> muestras que el original)."""
    return x[int(e.inicio_ms * FS / 1000):int(e.fin_ms * FS / 1000)]


# ---------------------------------------------------------------------------------------------------------------------
# Cuadros
# ---------------------------------------------------------------------------------------------------------------------
def obtener_cuadros(seg, n, paso=None, anclar=True):
    """Divide un evento en cuadros de n muestras con paso `paso` (por omisión n // 2, 50 % de traslape).

    - Evento vacío: ValueError (no hay nada que describir; mejor fallar que inventar un vector).
    - Evento más corto que n: se rellena con ceros al final hasta n muestras (un solo cuadro).
    - anclar=True (CORRECCIÓN): si el último inicio regular no llega al final del evento, se agrega un cuadro que
      empieza en len(seg) - n, de modo que las últimas muestras siempre entran. anclar=False reproduce el original,
      que descartaba hasta paso - 1 muestras finales.
    """
    seg = np.asarray(seg)
    paso = max(1, n // 2) if paso is None else paso
    if len(seg) == 0:
        raise ValueError("Evento sin muestras")
    if len(seg) < n:
        seg = np.pad(seg, (0, n - len(seg)))
    inicios = list(range(0, len(seg) - n + 1, paso))
    ultimo = len(seg) - n
    if anclar and inicios[-1] != ultimo:
        inicios.append(ultimo)
    return np.stack([seg[i:i + n] for i in inicios])


def obtener_cuadros_ms(seg, ventana_ms, fs=FS, anclar=True):
    """La firma que propone la doctora: cuadros de `ventana_ms` milisegundos con 50 % de traslape."""
    return obtener_cuadros(seg, int(ventana_ms * fs / 1000), anclar=anclar)


def muestras_descartadas(largo, n, paso):
    """Cuántas muestras finales quedan fuera de los cuadros sin anclar (0 si el evento es más corto que n)."""
    if largo < n:
        return 0
    return largo - ((largo - n) // paso * paso + n)


# ---------------------------------------------------------------------------------------------------------------------
# Las 62 variables (rama 1). variables_espectrales y banco_mel son idénticas al original.
# ---------------------------------------------------------------------------------------------------------------------
def banco_mel(freqs, n=26, fmin=50, fmax=4000):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    p = inv(np.linspace(mel(fmin), mel(fmax), n + 2))
    return np.stack([np.clip(np.minimum((freqs - p[i]) / (p[i + 1] - p[i]), (p[i + 2] - freqs) / (p[i + 2] - p[i + 1])), 0, None)
                     for i in range(n)]).astype(np.float32)


BANDAS = np.geomspace(50, 4000, 9)


def variables_espectrales(W, ventana, freqs, mel):
    """W: (n, largo) -> (n, 30): 13 MFCC, 8 bandas y 9 variables físicas."""
    P = np.abs(rfft(W * ventana, axis=1)) ** 2 + 1e-12
    Pn = P / P.sum(1, keepdims=True)
    mfcc = dct(np.log(P @ mel.T + 1e-10), type=2, norm="ortho", axis=1)[:, :13]
    bandas = np.stack([np.log(P[:, (freqs >= lo) & (freqs < hi)].sum(1)) for lo, hi in zip(BANDAS[:-1], BANDAS[1:])], 1)
    c = (Pn * freqs).sum(1)
    z = (W - W.mean(1, keepdims=True)) / (W.std(1, keepdims=True) + 1e-9)
    return np.column_stack([mfcc, bandas, np.log(np.sqrt((W ** 2).mean(1)) + 1e-9), (np.diff(np.sign(W), axis=1) != 0).mean(1),
                            c, np.sqrt((Pn * (freqs - c[:, None]) ** 2).sum(1)), np.exp(np.log(P).mean(1)) / P.mean(1),
                            freqs[np.argmax(np.cumsum(Pn, 1) >= 0.85, axis=1)], freqs[np.argmax(P[:, 1:], 1) + 1],
                            (z ** 4).mean(1), np.log(np.abs(np.diff(W, axis=1)).mean(1) + 1e-9)])


N_CUADRO, PASO = 512, 256
HANN = np.hanning(N_CUADRO).astype(np.float32)
FREQS = rfftfreq(N_CUADRO, 1 / FS)
MEL = banco_mel(FREQS)
NOMBRES_CUADRO = ([f"mfcc{i}" for i in range(1, 14)] + [f"banda{i}" for i in range(1, 9)] +
                  ["rms", "cruces_cero", "centroide", "ancho_banda", "planitud", "caida85", "f_dominante", "curtosis", "cambio"])
NOMBRES = [f"{n}_media" for n in NOMBRES_CUADRO] + [f"{n}_desv" for n in NOMBRES_CUADRO] + ["duracion_s", "curtosis_max"]


def describir_evento_original(seg):
    """Copia literal del notebook original. Se conserva solo para reproducir y comparar."""
    if len(seg) < N_CUADRO:
        seg = np.pad(seg, (0, N_CUADRO - len(seg)))
    W = np.stack([seg[i:i + N_CUADRO] for i in range(0, len(seg) - N_CUADRO + 1, PASO)])
    F = variables_espectrales(W, HANN, FREQS, MEL)
    return np.r_[F.mean(0), F.std(0), len(seg) / FS, F[:, -2].max()]


def describir_evento(seg, anclar=True):
    """Versión corregida (instrucciones del Experimento 1).

    CORRECCIÓN 1: la duración se calcula antes del relleno con ceros (el relleno sigue permitiendo el análisis espectral
    de eventos cortos, pero ya no altera la variable de duración).
    CORRECCIÓN 2: el último cuadro se ancla al final del evento (anclar=False deja la división original, para comparar).
    Las comprobaciones lanzan excepciones en lugar de `assert`, porque `python -O` desactiva los assert.
    """
    seg = np.asarray(seg)
    if len(seg) == 0:
        raise ValueError("Evento respiratorio vacío")
    duracion_real = len(seg) / FS
    W = obtener_cuadros(seg, N_CUADRO, PASO, anclar=anclar)
    if W.shape[1] != N_CUADRO:
        raise RuntimeError("cuadro con largo distinto de 512")
    F = variables_espectrales(W, HANN, FREQS, MEL)
    if F.shape[1] != 30:
        raise RuntimeError("cada cuadro debe dar 30 variables")
    v = np.r_[F.mean(0), F.std(0), duracion_real, F[:, -2].max()]
    if len(v) != 62:
        raise RuntimeError("el vector debe tener 62 variables")
    if not np.isfinite(v).all():
        raise ValueError("variables no finitas")
    return v


# ---------------------------------------------------------------------------------------------------------------------
# Variables temporales multiescala (rama 2, Experimento 2)
# ---------------------------------------------------------------------------------------------------------------------
ESCALAS_MS = (4, 8, 16, 32, 64, 128)
ESCALAS_CORTAS_MS = (4, 8, 16, 32)
NOMBRES_TEMPORALES = ["rms", "pico", "curtosis", "cresta", "cruces_cero", "variacion", "rms_dif"]
RESUMENES = ("media", "desv", "max")


def variables_temporales(W):
    """W: (n, largo) -> (n, 7), en float64 y sin logaritmos.

    rms; amplitud máxima absoluta; curtosis (momento 4 estandarizado, sin restar 3, como en las 62 variables);
    factor de cresta = pico / rms; tasa de cruces por cero; variación absoluta promedio = mean|diff|; rms de la primera
    diferencia. Cuadro degenerado (max == min: silencio o constante): curtosis = 0 y cresta = 0, porque ahí no hay forma
    que medir y la división daría 0/0.
    """
    W = np.asarray(W, dtype=np.float64)
    rms = np.sqrt((W ** 2).mean(1))
    pico = np.abs(W).max(1)
    sd = W.std(1)
    degen = W.max(1) == W.min(1)
    con_forma = ~degen
    curt = np.zeros(len(W))
    cresta = np.zeros(len(W))
    z = (W[con_forma] - W[con_forma].mean(1, keepdims=True)) / sd[con_forma, None]
    curt[con_forma] = (z ** 4).mean(1)
    con_rms = con_forma & (rms > 0)
    cresta[con_rms] = pico[con_rms] / rms[con_rms]
    d = np.diff(W, axis=1)
    return np.column_stack([rms, pico, curt, cresta, (np.diff(np.sign(W), axis=1) != 0).mean(1),
                            np.abs(d).mean(1), np.sqrt((d ** 2).mean(1))])


def describir_escala(seg, ventana_ms):
    """21 variables de un evento en una escala: media, desviación y máximo de las 7 variables por cuadro.

    El máximo se agrega a la media y la desviación del original porque un crepitante dura ~5 ms: en un evento de un
    segundo el promedio lo diluye, el máximo no (misma idea que `curtosis_max` en las 62 variables).
    """
    F = variables_temporales(obtener_cuadros_ms(seg, ventana_ms))
    return np.r_[F.mean(0), F.std(0), F.max(0)]


def nombres_escala(ms):
    return [f"t{ms}_{v}_{r}" for r in RESUMENES for v in NOMBRES_TEMPORALES]


# ---------------------------------------------------------------------------------------------------------------------
# Agregación robusta (Experimento 4): otra forma de resumir los cuadros de un evento
# ---------------------------------------------------------------------------------------------------------------------
# Resumen clásico: media y desviación (+ máximo en la rama 2). Resumen robusto: mediana, rango intercuartil (p75 - p25)
# y percentil 90, uno por uno análogos de media, desviación y máximo. El p90 ignora un pico aislado (un golpe del
# estetoscopio en un solo cuadro) pero conserva una cola alta que ocupa al menos ~10 % de los cuadros (crepitantes
# repetidos a lo largo del evento). Percentiles con la interpolación lineal de numpy (la de omisión).
RESUMENES_ROBUSTOS = ("mediana", "iqr", "p90")


def resumen_robusto(F):
    """F: (cuadros, variables) -> mediana, IQR y p90 de cada variable, concatenados en ese orden."""
    q25, q50, q75, q90 = np.percentile(np.asarray(F, dtype=np.float64), [25, 50, 75, 90], axis=0)
    return np.r_[q50, q75 - q25, q90]


def describir_evento_robusto(seg):
    """91 variables: las 30 variables por cuadro de la rama 1 (mismos cuadros corregidos de 512 muestras) resumidas
    con mediana, IQR y p90, más la duración real. No lleva `curtosis_max`: su análogo robusto es `curtosis_p90`."""
    seg = np.asarray(seg)
    if len(seg) == 0:
        raise ValueError("Evento respiratorio vacío")
    duracion_real = len(seg) / FS
    F = variables_espectrales(obtener_cuadros(seg, N_CUADRO, PASO), HANN, FREQS, MEL)
    v = np.r_[resumen_robusto(F), duracion_real]
    if not np.isfinite(v).all():
        raise ValueError("variables no finitas")
    return v


NOMBRES_ROBUSTOS = [f"{n}_{r}" for r in RESUMENES_ROBUSTOS for n in NOMBRES_CUADRO] + ["duracion_s"]


def multiescala_robusta(seg):
    """84 variables: las 7 variables temporales por cuadro de cada escala corta, resumidas con mediana, IQR y p90
    (21 por escala, en el orden de ESCALAS_CORTAS_MS). Sin duración: cada variante la agrega una vez."""
    return np.concatenate([resumen_robusto(variables_temporales(obtener_cuadros_ms(seg, ms))) for ms in ESCALAS_CORTAS_MS])


def nombres_multiescala_robusta():
    return [f"t{ms}_{v}_{r}" for ms in ESCALAS_CORTAS_MS for r in RESUMENES_ROBUSTOS for v in NOMBRES_TEMPORALES]


def holm(p):
    """Valores p ajustados por Holm-Bonferroni (para las comparaciones exploratorias)."""
    p = np.asarray(p, dtype=float)
    orden = np.argsort(p)
    ajust = np.empty_like(p)
    acumulado = 0.0
    for i, j in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (len(p) - i) * p[j]))
        ajust[j] = acumulado
    return ajust


# ---------------------------------------------------------------------------------------------------------------------
# Variables wavelet (rama 3, Experimento 3)
# ---------------------------------------------------------------------------------------------------------------------
# Candidatas ordenadas de la más simple a la más compleja (largo del filtro: 2, 8, 14, 14, 16). Si dos empatan según la
# regla de 1 EE, gana la que aparece primero. db7 y sym7 tienen el mismo largo; db7 va antes porque sym7 es su
# variante casi simétrica (un cambio más respecto a la familia Daubechies).
WAVELETS = ("haar", "db4", "db7", "sym7", "db8")
NIVELES_DWT = 5                 # a 8 kHz deja la banda más baja (A5) en 0-125 Hz
MODO_DWT = "symmetric"          # extensión en los bordes (la de PyWavelets por omisión)
BANDAS_DWT = ["A5", "D5", "D4", "D3", "D2", "D1"]   # orden en que pywt.wavedec devuelve los coeficientes
NOMBRES_WAVELET = ["energia_rel", "entropia", "desv", "curtosis", "pico"]
TOL_DWT = 1e-9                  # tolerancia relativa a la amplitud del evento para considerar una sub-banda vacía


def rango_bandas_dwt(fs=FS, niveles=NIVELES_DWT):
    """Banda nominal de frecuencias (Hz) de cada sub-banda: D_j cubre fs/2^(j+1) a fs/2^j; A_J cubre 0 a fs/2^(J+1).
    Es nominal: los filtros reales no cortan en seco (Haar es el que más se derrama a las bandas vecinas)."""
    r = {f"D{j}": (fs / 2 ** (j + 1), fs / 2 ** j) for j in range(1, niveles + 1)}
    r[f"A{niveles}"] = (0.0, fs / 2 ** (niveles + 1))
    return {b: r[b] for b in BANDAS_DWT}


def variables_wavelet(seg, wavelet, niveles=NIVELES_DWT, modo=MODO_DWT):
    """30 variables de un evento completo: 5 por cada una de las 6 sub-bandas de la DWT, en float64.

    energia_rel: energía de la sub-banda / energía de todas (dónde está el sonido en frecuencia).
    entropia: entropía de Shannon de la energía de los coeficientes dentro de la sub-banda, dividida entre log(n) para
      quedar en [0, 1]. Baja = energía concentrada en pocos instantes (transitorio, como un crepitante); alta = repartida.
    desv: desviación estándar de los coeficientes.
    curtosis: momento 4 estandarizado, sin restar 3 (igual que en las otras ramas). Alta = picos aislados.
    pico: máximo absoluto de los coeficientes.

    Sub-banda degenerada: curtosis = 0, misma regla que el cuadro degenerado de la rama 2. Se considera degenerada si su
    desviación es menor que TOL_DWT veces la amplitud máxima del evento: con una señal constante, las sub-bandas de
    detalle no dan ceros exactos sino residuos de redondeo (~1e-17), y la curtosis de ese residuo sería basura (> 1000).
    Sub-banda sin energía (por debajo de la misma tolerancia): entropía = 0. Energía total 0: energía relativa = 0.
    """
    import pywt
    seg = np.asarray(seg, dtype=np.float64)
    if len(seg) == 0:
        raise ValueError("Evento respiratorio vacío")
    if pywt.dwt_max_level(len(seg), pywt.Wavelet(wavelet).dec_len) < niveles:
        raise ValueError(f"Evento de {len(seg)} muestras: no alcanza {niveles} niveles con {wavelet}")
    coefs = pywt.wavedec(seg, wavelet, mode=modo, level=niveles)
    tol = TOL_DWT * np.abs(seg).max()
    energias = np.array([(c ** 2).sum() for c in coefs])
    total = energias.sum()
    salida = []
    for c, e in zip(coefs, energias):
        e_rel = e / total if total > 0 else 0.0
        sd = c.std()
        if np.sqrt(e / len(c)) > tol:
            p = c ** 2 / e
            p = p[p > 0]
            entropia = float(-(p * np.log(p)).sum() / np.log(len(c)))
        else:
            entropia = 0.0
        curt = float((((c - c.mean()) / sd) ** 4).mean()) if sd > tol else 0.0
        salida += [e_rel, entropia, sd, curt, np.abs(c).max()]
    return np.array(salida)


def variables_wavelet_todas(seg):
    """Las 30 variables de cada wavelet candidata, concatenadas en el orden de WAVELETS (150 columnas). Se calculan
    juntas para leer cada grabación una sola vez."""
    return np.concatenate([variables_wavelet(seg, w) for w in WAVELETS])


def nombres_wavelet(wavelet):
    return [f"{wavelet}_{b}_{v}" for b in BANDAS_DWT for v in NOMBRES_WAVELET]


def elegir_por_1ee(f1_por_pliegue, orden):
    """Regla de selección declarada antes de ver resultados.

    f1_por_pliegue: {candidata: arreglo con el F1 Discontinuo de cada pliegue externo}. Se toma la de mayor media; su
    error estándar es desv / sqrt(pliegues). Son empate todas las que quedan a menos de 1 EE de ella, y entre las
    empatadas gana la primera de `orden` (la más simple). Devuelve la elegida y la tabla con la que se decidió."""
    filas = []
    for c in orden:
        v = np.asarray(f1_por_pliegue[c], dtype=float)
        filas.append({"candidata": c, "media": v.mean(), "EE": v.std(ddof=1) / np.sqrt(len(v))})
    t = pd.DataFrame(filas).set_index("candidata")
    mejor = t["media"].idxmax()
    umbral = t.loc[mejor, "media"] - t.loc[mejor, "EE"]
    t["empata con la mejor (1 EE)"] = t["media"] >= umbral
    elegida = next(c for c in orden if t.loc[c, "empata con la mejor (1 EE)"])
    t["elegida"] = t.index == elegida
    return elegida, t


# ---------------------------------------------------------------------------------------------------------------------
# Cálculo para todos los eventos
# ---------------------------------------------------------------------------------------------------------------------
def variables_eventos(ev, carpeta_wav, describir, n_vars):
    """Aplica `describir(segmento)` a cada evento de `ev` (mismo recorrido por grabación que el original)."""
    ev = ev.reset_index(drop=True)
    Xe = np.zeros((len(ev), n_vars))
    for grab, evs in ev.groupby("grabacion", sort=False):
        x = leer_wav(grab, carpeta_wav)
        for idx, e in evs.iterrows():
            Xe[idx] = describir(segmento(x, e))
    return Xe


# ---------------------------------------------------------------------------------------------------------------------
# Particiones por paciente (se calculan una vez y se guardan)
# ---------------------------------------------------------------------------------------------------------------------
def crear_particiones(eventos, y):
    """Tabla con una fila por evento de entrenamiento:

    - externo: pliegue externo (0 a 4) en que el evento es validación. StratifiedGroupKFold(5, shuffle, semilla 0),
      igual que el original.
    - interno_k: dentro del entrenamiento del pliegue externo k, pliegue interno (0 a 2) en que el evento es
      validación; -1 si el evento es validación externa de k. StratifiedGroupKFold(3, shuffle, semilla k + 1), igual
      que el original.
    - regla_k: como interno_k pero con semilla 7; el original los usaba para elegir la regla de decisión (78.9 %).
    - final: pliegue (0 a 2) de la búsqueda del modelo final con todo el entrenamiento (semilla 101, igual que el original).
    """
    g = eventos.paciente.values
    tabla = eventos[["id_evento", "paciente", "clase"]].copy()
    tabla["externo"] = -1
    cero = np.zeros(len(y))
    for k, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA_EXTERNA).split(cero, y, g)):
        tabla.iloc[b, tabla.columns.get_loc("externo")] = k
        col = np.full(len(y), -1)
        for j, (_, bb) in enumerate(StratifiedGroupKFold(3, shuffle=True, random_state=k + 1).split(cero[a], y[a], g[a])):
            col[a[bb]] = j
        tabla[f"interno_{k}"] = col
        col = np.full(len(y), -1)
        for j, (_, bb) in enumerate(StratifiedGroupKFold(3, shuffle=True, random_state=7).split(cero[a], y[a], g[a])):
            col[a[bb]] = j
        tabla[f"regla_{k}"] = col
    col = np.full(len(y), -1)
    for j, (_, bb) in enumerate(StratifiedGroupKFold(3, shuffle=True, random_state=SEMILLA_FINAL + 1).split(cero, y, g)):
        col[bb] = j
    tabla["final"] = col
    return tabla


def _a_pares(col):
    """Columna de pliegues -> lista de (índices de entrenamiento, índices de validación), ignorando los -1."""
    col = np.asarray(col)
    dentro = np.where(col >= 0)[0]
    return [(dentro[col[dentro] != j], dentro[col[dentro] == j]) for j in range(col.max() + 1)]


def leer_particiones(tabla, eventos):
    """Reconstruye las listas de índices a partir de la tabla guardada, comprobando que los eventos coincidan."""
    if not (tabla.id_evento.values == eventos.id_evento.values).all():
        raise ValueError("Las particiones guardadas no corresponden a estos eventos (orden o contenido distinto)")
    externos = _a_pares(tabla.externo.values)
    internos = []
    for k, (a, _) in enumerate(externos):
        sub = tabla[f"interno_{k}"].values[a]
        internos.append([(ia, ib) for ia, ib in _a_pares(sub)])      # índices relativos al entrenamiento externo
    regla = [_a_pares(tabla[f"regla_{k}"].values[a]) for k, (a, _) in enumerate(externos)]
    final = _a_pares(tabla["final"].values)
    return externos, internos, final, regla


def verificar_particiones(tabla):
    """Ningún paciente a la vez en entrenamiento y validación, en ninguna división externa, interna o final."""
    problemas = []
    for k in range(5):
        val = set(tabla.paciente[tabla.externo == k]); ent = set(tabla.paciente[tabla.externo != k])
        if val & ent:
            problemas.append(f"externo {k}")
        dentro = tabla[tabla.externo != k]
        for j in range(3):
            v = set(dentro.paciente[dentro[f"interno_{k}"] == j]); e = set(dentro.paciente[dentro[f"interno_{k}"] != j])
            if v & e:
                problemas.append(f"interno {k}.{j}")
            v = set(dentro.paciente[dentro[f"regla_{k}"] == j]); e = set(dentro.paciente[dentro[f"regla_{k}"] != j])
            if v & e:
                problemas.append(f"regla {k}.{j}")
    for j in range(3):
        if set(tabla.paciente[tabla.final == j]) & set(tabla.paciente[tabla.final != j]):
            problemas.append(f"final {j}")
    return problemas


# ---------------------------------------------------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------------------------------------------------
class XGBBalanceado(XGBClassifier):
    """XGBoost con pesos por clase calculados dentro de `fit`, solo con las etiquetas que recibe ese ajuste.

    CORRECCIÓN: en el original los pesos se calculaban con todas las etiquetas del entrenamiento externo y luego
    RandomizedSearchCV los recortaba para cada pliegue interno; así cada ajuste interno recibía pesos que dependían
    también de las etiquetas de su propio pliegue de validación. Con esta clase, cada ajuste (interno, externo o final)
    usa solo sus propias etiquetas, igual que hace class_weight="balanced" en los otros dos modelos.
    """

    def fit(self, X, y, **kw):
        kw.pop("sample_weight", None)
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y), **kw)


# Espacios de la búsqueda aleatoria del original (solo para reproducir los pasos A a C de la escalera).
ESPACIOS = {
    "Regresión logística": {"logisticregression__C": loguniform(1e-3, 1e2)},
    "Random forest": {"max_features": uniform(0.05, 0.5), "min_samples_leaf": randint(1, 20), "max_depth": [None, 8, 16, 32]},
    "Gradient Boosting": {"learning_rate": loguniform(0.01, 0.3), "max_leaf_nodes": randint(8, 64),
                          "min_samples_leaf": randint(5, 60), "l2_regularization": loguniform(1e-3, 10)},
    "XGBoost": {"n_estimators": randint(100, 600), "max_depth": randint(2, 8), "learning_rate": loguniform(0.01, 0.3),
                "subsample": uniform(0.5, 0.5), "colsample_bytree": uniform(0.3, 0.7), "min_child_weight": loguniform(0.5, 20)},
}

# Rejillas (paso D). Regla general: cubrir el mismo intervalo que la búsqueda aleatoria del original, con valores
# espaciados en escala logarítmica para los parámetros de escala (C, gamma, tasa de aprendizaje, regularización) y en
# escala lineal o de potencias de 2 para los de tamaño. Después de correr se comprueba que el valor elegido no quede en
# un borde de la rejilla (si quedara, la rejilla se amplía y se documenta). La justificación de cada parámetro está en
# la tabla REGISTRO_REJILLAS.
REJILLAS = {
    "Regresión logística": {"logisticregression__C": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100]},
    "Árbol de decisión": {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 5, 20, 50]},
    "SVM (RBF)": {"svc__C": [0.1, 1, 10, 100, 1000], "svc__gamma": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]},
    "k vecinos": {"kneighborsclassifier__n_neighbors": [1, 3, 5, 9, 15, 31, 61],
                  "kneighborsclassifier__weights": ["uniform", "distance"]},
    "Random forest": {"max_features": [0.05, 0.15, 0.3, 0.55, 1.0], "min_samples_leaf": [1, 5, 20], "max_depth": [8, 16, None]},
    "Gradient Boosting": {"learning_rate": [0.02, 0.05, 0.1], "max_leaf_nodes": [15, 31, 63],
                          "min_samples_leaf": [10, 30, 60], "l2_regularization": [0.001, 0.1, 10]},
    "XGBoost": {"n_estimators": [100, 300, 600, 1200], "max_depth": [2, 4, 6, 8], "learning_rate": [0.01, 0.03, 0.1],
                "colsample_bytree": [0.5, 0.8, 1.0], "min_child_weight": [1, 5]},
}

REGISTRO_REJILLAS = [
    ("Regresión logística", "C", "1e-3 a 100, 11 valores (medias décadas)",
     "Inverso de la regularización L2. Mismo intervalo que el original; las variables están estandarizadas, así que C≈1 es la escala natural y la rejilla cubre dos décadas y media hacia cada lado."),
    ("Árbol de decisión", "max_depth", "3, 5, 8, 12, sin límite",
     "Controla la complejidad. 3 es un árbol casi legible; sin límite es el árbol completo del original (que solo fijaba min_samples_leaf = 5)."),
    ("Árbol de decisión", "min_samples_leaf", "1, 5, 20, 50",
     "Tamaño mínimo de hoja; 5 es el valor fijo del original. 50 equivale a ~1 % de un pliegue de entrenamiento interno."),
    ("SVM (RBF)", "C", "0.1, 1, 10, 100, 1000", "Penalización del margen; 1 es el valor del original. Se amplió hasta 1000 porque con gamma pequeño el óptimo de C sube (los dos se compensan)."),
    ("SVM (RBF)", "gamma", "0.0003 a 0.1, 6 valores (medias décadas)",
     "Ancho del núcleo. Con variables estandarizadas, el 'scale' del original vale 1/62 ≈ 0.016. En el piloto (pliegue 0) se eligió el extremo inferior (0.003), así que la rejilla se amplió una década hacia abajo antes de la corrida completa."),
    ("k vecinos", "n_neighbors", "1, 3, 5, 9, 15, 31, 61", "15 es el valor del original; 61 ≈ √(4,400 eventos de un pliegue interno). En el piloto se eligió el extremo inferior (5), así que se agregaron 1, 3 y 9 (1 es el límite natural). Impares para evitar empates."),
    ("k vecinos", "weights", "uniform, distance", "distance es el del original; uniform es la alternativa estándar."),
    ("Random forest", "max_features", "0.05, 0.15, 0.3, 0.55, 1.0",
     "Fracción de variables por división. 0.05 a 0.55 es el intervalo del original; 1.0 usa todas las variables, que es bagging de árboles: así el bagging del original queda incluido en la misma rejilla."),
    ("Random forest", "min_samples_leaf", "1, 5, 20", "Intervalo del original (1 a 20)."),
    ("Random forest", "max_depth", "8, 16, sin límite", "Valores del original ({8, 16, 32, sin límite}); 32 casi no difiere de sin límite con estos tamaños de muestra."),
    ("Gradient Boosting", "learning_rate", "0.02, 0.05, 0.1", "El original eligió entre 0.026 y 0.06; la rejilla lo cubre y llega a 0.1."),
    ("Gradient Boosting", "max_leaf_nodes", "15, 31, 63", "Potencias de 2 menos 1 en el intervalo del original (8 a 64); 31 es el valor por omisión de scikit-learn."),
    ("Gradient Boosting", "min_samples_leaf", "10, 30, 60", "Intervalo del original (5 a 60)."),
    ("Gradient Boosting", "l2_regularization", "0.001, 0.1, 10", "Extremos y centro (en escala log) del intervalo del original (1e-3 a 10)."),
    ("XGBoost", "n_estimators", "100, 300, 600, 1200", "Extremos y centro del intervalo del original (100 a 600); interactúa con learning_rate. Se añadió 1200 porque con la primera rejilla (100 a 600) se eligió 600, el extremo, en los 4 pliegues externos que alcanzaron a correr."),
    ("XGBoost", "max_depth", "2, 4, 6, 8", "Intervalo del original (2 a 7); el original eligió 2 en el modelo final. Se añadió 8 porque con la primera rejilla se eligió 6, el extremo, en 3 de 4 pliegues."),
    ("XGBoost", "learning_rate", "0.01, 0.03, 0.1", "Medias décadas del intervalo del original (0.01 a 0.3); el original eligió alrededor de 0.03."),
    ("XGBoost", "colsample_bytree", "0.5, 0.8, 1.0", "Intervalo del original (0.3 a 1.0). Se añadió 1.0 (límite natural: todas las variables) porque con la primera rejilla se eligió 0.8, el extremo superior, en 3 de 4 pliegues."),
    ("XGBoost", "min_child_weight", "1, 5", "Intervalo del original (0.5 a 20), valores bajo y medio."),
]

PARAMETROS_FIJOS = [
    ("Todos", "class_weight = 'balanced' (XGBoost: XGBBalanceado)",
     "78 % de los eventos son normales; sin pesos el F1 de las clases raras cae. Se calcula dentro de cada ajuste."),
    ("k vecinos", "sin pesos por clase", "KNeighborsClassifier no acepta pesos por clase; se reporta igual como referencia clásica."),
    ("Regresión logística, SVM, k vecinos", "StandardScaler dentro del pipeline",
     "Son sensibles a la escala. Al estar en el pipeline, la media y la desviación se calculan solo con el pliegue de entrenamiento."),
    ("Regresión logística", "max_iter = 5000", "Se comprueba que el optimizador converja (n_iter_ < max_iter) en todos los ajustes finales."),
    ("Random forest", "n_estimators = 300", "Se comprueba que el F1 interno ya no cambie entre 300 y 600 árboles."),
    ("Gradient Boosting", "max_iter = 300, early_stopping = False",
     "Se comprueba que el F1 interno esté en meseta alrededor de 300 iteraciones. El paro temprano se apaga porque separa su validación al azar, no por paciente."),
    ("XGBoost", "subsample = 0.8, tree_method = 'hist'", "0.8 es el centro del intervalo del original (0.5 a 1.0); 'hist' es el método del original."),
    ("Todos", "random_state = 0", "Semilla del original."),
]


def modelo_base(nombre, pesos_xgb="corregidos", busqueda="rejilla"):
    """Modelos con sus parámetros fijos. pesos_xgb="originales" deja XGBClassifier sin pesos internos (se pasan desde
    fuera, como en el original); busqueda="aleatoria" usa los fijos del original (sin early_stopping explícito ni
    subsample fijo, porque ahí se buscaban)."""
    if nombre == "Regresión logística":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    if nombre == "Árbol de decisión":
        return DecisionTreeClassifier(class_weight="balanced", random_state=0)
    if nombre == "SVM (RBF)":
        return make_pipeline(StandardScaler(), SVC(class_weight="balanced", random_state=0))
    if nombre == "k vecinos":
        return make_pipeline(StandardScaler(), KNeighborsClassifier())
    if nombre == "Random forest":
        n_jobs = 8 if busqueda == "aleatoria" else 4
        return RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=n_jobs, random_state=0)
    if nombre == "Gradient Boosting":
        if busqueda == "aleatoria":
            return HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", random_state=0)
        return HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", early_stopping=False, random_state=0)
    if nombre == "XGBoost":
        clase = XGBBalanceado if pesos_xgb == "corregidos" else XGBClassifier
        if busqueda == "aleatoria":
            return clase(tree_method="hist", n_jobs=4, random_state=0, verbosity=0)
        return clase(tree_method="hist", subsample=0.8, n_jobs=4, random_state=0, verbosity=0)
    raise KeyError(nombre)


MODELOS_REJILLA = list(REJILLAS)
F1_MACRO = make_scorer(f1_score, average="macro")
# Búsquedas en paralelo; se comprobó que no cambia ningún resultado (diferencia 0.0). Se puede bajar con la variable
# de entorno COMIA_TRABAJOS si el equipo se calienta (cada búsqueda usa además 4 hilos en XGBoost y Random forest).
N_TRABAJOS = int(os.environ.get("COMIA_TRABAJOS", 4))


def buscar(nombre, X_, y_, internos, semilla, pesos_xgb="corregidos", busqueda="rejilla"):
    """Búsqueda de hiperparámetros con F1 macro, en los pliegues internos dados (agrupados por paciente).

    busqueda="aleatoria": 15 configuraciones del espacio del original (RandomizedSearchCV, semilla del pliegue).
    busqueda="rejilla": todas las combinaciones de REJILLAS (GridSearchCV).
    """
    base = modelo_base(nombre, pesos_xgb, busqueda)
    if busqueda == "aleatoria":
        b = RandomizedSearchCV(base, ESPACIOS[nombre], n_iter=15, scoring=F1_MACRO, cv=internos, random_state=semilla,
                               refit=True, n_jobs=N_TRABAJOS)
    else:
        b = GridSearchCV(base, REJILLAS[nombre], scoring=F1_MACRO, cv=internos, refit=True, n_jobs=N_TRABAJOS)
    extra = {}
    if nombre == "XGBoost" and pesos_xgb == "originales":
        extra = {"sample_weight": compute_sample_weight("balanced", y_)}      # el cálculo del original
    return b.fit(X_, y_, **extra)


def probabilidades(m, X_):
    """predict_proba si el modelo la tiene; si no (SVM sin probability=True), la predicción en una columna 1 de 3.

    No se activa probability=True en la SVM porque calibra con una validación cruzada interna al azar (no por
    paciente) y multiplica el costo; para la SVM solo se reportan métricas de la decisión, no AUC.
    """
    if hasattr(m, "predict_proba"):
        try:
            return m.predict_proba(X_), True
        except AttributeError:
            pass
    return np.eye(3)[m.predict(X_)], False


def validacion_anidada(nombre, X, y, externos, internos, clave, pesos_xgb="corregidos", busqueda="rejilla"):
    """CV anidada (5 externos x 3 internos, por paciente). Devuelve P fuera de muestra, parámetros y F1 interno por
    pliegue, y si P son probabilidades."""
    P = np.zeros((len(y), 3))
    params, puntajes, con_proba = [], [], True
    for k, (a, b) in enumerate(externos):
        def un_pliegue():
            bus = buscar(nombre, X[a], y[a], internos[k], semilla=k, pesos_xgb=pesos_xgb, busqueda=busqueda)
            Pb, tiene = probabilidades(bus, X[b])
            return Pb, bus.best_params_, bus.best_score_, tiene, bus.cv_results_
        r = guardado(f"{clave}_pliegue{k}", un_pliegue)
        P[b], p, s = r[0], r[1], r[2]
        con_proba = con_proba and (r[3] if len(r) > 3 else True)
        params.append(p); puntajes.append(s)
    return P, params, puntajes, con_proba


def modelo_final(nombre, X, y, final, clave, pesos_xgb="corregidos", busqueda="rejilla"):
    """Búsqueda con todo el entrenamiento (pliegues `final`, semilla 100) y reajuste con todo el entrenamiento."""
    return guardado(clave, lambda: (lambda b: (b.best_estimator_, b.best_params_))(
        buscar(nombre, X, y, final, semilla=SEMILLA_FINAL, pesos_xgb=pesos_xgb, busqueda=busqueda)))


# Valores que son un límite natural: elegirlos no indica que el óptimo esté fuera de la rejilla, porque no hay "más allá".
LIMITES_NATURALES = {"min_samples_leaf": [1], "n_neighbors": [1], "max_features": [1.0], "max_depth": [None],
                     "colsample_bytree": [1.0]}


def _texto(v):
    return "sin límite" if v is None else str(v)


def revisar_bordes(nombre, params_por_pliegue, mayoria=3):
    """Para cada parámetro ordenado de la rejilla (números, con None = sin límite al final): valor elegido en cada
    pliegue y cuántas veces cayó en el extremo inferior y en el superior, por separado. Un extremo es **ampliable** si
    no es un límite natural. Se marca "ampliar" solo si un mismo extremo ampliable se eligió en la mayoría de los
    pliegues: elegir a veces el de abajo y a veces el de arriba indica un óptimo plano, no una rejilla corta."""
    filas = []
    for p, valores in REJILLAS[nombre].items():
        corto = p.split("__")[-1]
        elegidos = [pp[p] for pp in params_por_pliegue]
        ordenado = all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in valores)
        fila = {"modelo": nombre, "parámetro": corto, "rejilla": ", ".join(_texto(v) for v in valores),
                "elegido por pliegue": ", ".join(_texto(v) for v in elegidos)}
        if ordenado:
            naturales = LIMITES_NATURALES.get(corto, [])
            lados = {"inferior": valores[0], "superior": valores[-1]}
            aviso = []
            for lado, v in lados.items():
                n = sum(e == v for e in elegidos)
                fila[f"en el extremo {lado}"] = n if v not in naturales else f"{n} (límite natural)"
                if v not in naturales and n >= mayoria:
                    aviso.append(lado)
            fila["¿ampliar?"] = "sí, extremo " + " y ".join(aviso) if aviso else "no"
        else:
            fila["en el extremo inferior"] = fila["en el extremo superior"] = "categórico"
            fila["¿ampliar?"] = "no aplica"
        filas.append(fila)
    return filas


def valor_mas_alla(valores, lado):
    """Siguiente valor fuera de la rejilla, siguiendo su progresión: aritmética si tiene 3 o más valores igualmente
    espaciados, geométrica (razón de los dos valores del borde) en otro caso. Enteros si la rejilla es de enteros."""
    v = list(valores) if lado == "superior" else list(valores)[::-1]
    dif = np.diff(v)
    if len(v) >= 3 and np.allclose(dif, dif[0]):
        nuevo = v[-1] + dif[0]
    else:
        nuevo = v[-1] * (v[-1] / v[-2])
    if all(isinstance(x, (int, np.integer)) for x in valores):
        return int(round(nuevo))
    return float(f"{nuevo:.2g}")


def probar_mas_alla(nombre, params_por_pliegue, cv_resultados, X_, y_, externos, internos):
    """Para cada pliegue externo y cada parámetro cuyo valor elegido está en un extremo ampliable: F1 interno de la
    combinación elegida y el de la misma combinación con ese parámetro un paso más allá del borde (`valor_mas_alla`),
    con los mismos pliegues internos. Se recalcula también la elegida para comparar exactamente lo mismo (y comprobar
    que reproduce la búsqueda). EE = error estándar del F1 interno de la elegida (desviación de 3 pliegues / raíz de 3)."""
    from sklearn.model_selection import cross_val_score
    filas = []
    for k, (a, _) in enumerate(externos):
        elegidos = params_por_pliegue[k]
        res = pd.DataFrame(cv_resultados[k])
        ee = res.loc[res.mean_test_score.idxmax(), "std_test_score"] / np.sqrt(3)
        def puntaje(params):
            m = clone(modelo_base(nombre)).set_params(**params)
            return cross_val_score(m, X_[a], y_[a], cv=internos[k], scoring=F1_MACRO, n_jobs=N_TRABAJOS).mean()
        base = None
        for p, valores in REJILLAS[nombre].items():
            corto = p.split("__")[-1]
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in valores):
                continue
            for lado, borde in (("inferior", valores[0]), ("superior", valores[-1])):
                if elegidos[p] != borde or borde in LIMITES_NATURALES.get(corto, []):
                    continue
                if base is None:
                    base = puntaje(elegidos)
                nuevo = valor_mas_alla(valores, lado)
                otro = puntaje({**elegidos, p: nuevo})
                filas.append({"modelo": nombre, "pliegue externo": k + 1, "parámetro": corto, "elegido": borde,
                              "un paso más allá": nuevo, "F1 interno elegido": 100 * base,
                              "F1 interno más allá": 100 * otro, "diferencia": 100 * (otro - base), "EE": 100 * ee,
                              "reproduce la búsqueda": bool(np.isclose(base, res.mean_test_score.max()))})
    return filas


def curva_iteraciones(nombre, params, X_, y_, internos, pasos):
    """F1 macro interno (promedio de los pliegues internos) del modelo con `params`, según el número de iteraciones
    (Gradient Boosting) o de árboles (Random forest), hasta max(pasos). Sirve para comprobar el valor fijo."""
    tope = max(pasos)
    f1 = np.zeros((len(internos), len(pasos)))
    for j, (a, b) in enumerate(internos):
        if nombre == "Gradient Boosting":
            m = clone(modelo_base(nombre)).set_params(**params, max_iter=tope).fit(X_[a], y_[a])
            etapas = list(m.staged_predict(X_[b]))
            f1[j] = [f1_score(y_[b], etapas[t - 1], average="macro") for t in pasos]
        else:
            m = clone(modelo_base(nombre)).set_params(**params, n_estimators=tope).fit(X_[a], y_[a])
            acumulada = np.zeros((len(b), 3))
            k = 0
            for i, arbol in enumerate(m.estimators_, 1):
                acumulada += arbol.predict_proba(X_[b])
                if i in pasos:
                    f1[j, k] = f1_score(y_[b], acumulada.argmax(1), average="macro"); k += 1
    return 100 * f1.mean(0)


# ---------------------------------------------------------------------------------------------------------------------
# Métricas e incertidumbre
# ---------------------------------------------------------------------------------------------------------------------
def metricas(y_, P, pred=None, con_proba=True):
    """Métricas de la decisión (argmax) y, si P son probabilidades, ROC AUC y AUPRC."""
    pred = P.argmax(1) if pred is None else pred
    Y = np.eye(3)[y_]
    if not con_proba:
        P = None
    f1c = f1_score(y_, pred, average=None, labels=[0, 1, 2], zero_division=0)
    rec = confusion_matrix(y_, pred, labels=[0, 1, 2], normalize="true").diagonal()
    return {"F1 macro": 100 * f1c.mean(), "Exactitud balanceada": 100 * balanced_accuracy_score(y_, pred),
            **{f"F1 {c}": 100 * v for c, v in zip(CLASES, f1c)},
            "Sensibilidad Discontinuo": 100 * rec[DISC],
            "Precisión Discontinuo": 100 * confusion_matrix(y_, pred, labels=[0, 1, 2], normalize="pred").diagonal()[DISC],
            "ROC AUC macro": roc_auc_score(Y, P, average="macro") if P is not None else np.nan,
            "AUPRC Discontinuo": average_precision_score(Y[:, DISC], P[:, DISC]) if P is not None else np.nan}


def _f1_por_clase(y_, pred):
    """F1 de las tres clases con una matriz de confusión de numpy (miles de veces más rápido que sklearn en el
    bootstrap; da exactamente el mismo valor: 2TP / (2TP + FP + FN))."""
    M = np.bincount(3 * np.asarray(y_) + np.asarray(pred), minlength=9).reshape(3, 3)
    tp = np.diag(M).astype(float)
    den = M.sum(0) + M.sum(1)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0), M.sum(1)


def f1_clase(y_, pred, clase=DISC):
    """F1 de una clase; NaN si la clase no aparece en las etiquetas (remuestra sin esa clase). Si aparece y no se
    predice nunca, el F1 es 0 y la remuestra se conserva."""
    f, soporte = _f1_por_clase(y_, pred)
    return 100 * f[clase] if soporte[clase] > 0 else np.nan


def f1_macro(y_, pred):
    """F1 macro de las tres clases; NaN si falta alguna clase en las etiquetas."""
    f, soporte = _f1_por_clase(y_, pred)
    return 100 * f.mean() if (soporte > 0).all() else np.nan


def bootstrap_pacientes(fn, pacientes, n=2000, semilla=0):
    """Valores de fn(índices) en n remuestreos de pacientes completos con reemplazo. Los NaN se descartan."""
    rng = np.random.default_rng(semilla)
    unicos = np.unique(pacientes)
    por_pac = {p: np.where(pacientes == p)[0] for p in unicos}
    v = np.array([fn(np.concatenate([por_pac[p] for p in rng.choice(unicos, len(unicos), replace=True)])) for _ in range(n)])
    return v[np.isfinite(v)]


def con_ic(fn, pacientes, n=2000, semilla=0):
    """Valor puntual e IC 95 % por percentiles del bootstrap agrupado por paciente."""
    todos = np.arange(len(pacientes))
    lo, hi = np.percentile(bootstrap_pacientes(fn, pacientes, n, semilla), [2.5, 97.5])
    return fn(todos), lo, hi


def resumen_con_ic(y_, pred, pacientes, n=2000):
    """F1 macro y F1 Discontinuo con IC 95 % (bootstrap por paciente)."""
    m, ml, mh = con_ic(lambda i: f1_macro(y_[i], pred[i]), pacientes, n)
    d, dl, dh = con_ic(lambda i: f1_clase(y_[i], pred[i]), pacientes, n)
    return {"F1 macro": m, "IC F1 macro": f"{ml:.1f}–{mh:.1f}", "F1 Discontinuo": d, "IC F1 Discontinuo": f"{dl:.1f}–{dh:.1f}"}


def diferencia_pareada(y_, pred_a, pred_b, pacientes, metrica="disc", n=2000, n_perm=10000, semilla=0):
    """Diferencia A - B con IC 95 % (bootstrap pareado: los mismos pacientes en cada remuestra) y valor p de una prueba
    de permutación por paciente (se intercambian, paciente por paciente, las predicciones de A y B)."""
    fn = (lambda yy, pp: f1_clase(yy, pp)) if metrica == "disc" else f1_macro
    dif = lambda i: fn(y_[i], pred_a[i]) - fn(y_[i], pred_b[i])
    d, lo, hi = con_ic(dif, pacientes, n, semilla)
    rng = np.random.default_rng(semilla)
    unicos, inv = np.unique(pacientes, return_inverse=True)
    mayores = 0
    for _ in range(n_perm):
        cambiar = rng.random(len(unicos)) < 0.5
        m = cambiar[inv]
        pa, pb = np.where(m, pred_b, pred_a), np.where(m, pred_a, pred_b)
        mayores += abs(fn(y_, pa) - fn(y_, pb)) >= abs(d) - 1e-12
    return {"diferencia": d, "IC 95 %": f"{lo:.1f} a {hi:.1f}", "p (permutación)": (1 + mayores) / (1 + n_perm)}
