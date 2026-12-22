# Estado del trabajo (22 de diciembre de 2026)

## Hecho

**Experimento 1 (`COMIA/COMIA_01_Baseline.ipynb`) terminado y comprobado.**
- Reproducción exacta del proyecto original (paso A), en CV anidada y en la prueba oficial.
- Escalera A → D: pesos de XGBoost sin fuga (B), variables corregidas (C), búsqueda en rejilla para 7 modelos (D).
- Hiperparámetros comprobados: bordes por lado, un paso más allá del borde (0 de 18 mejoras > 1 EE), meseta de
  iteraciones/árboles, convergencia de la regresión logística y bordes de los factores de la regla de decisión.
- Resultados en `COMIA/resultados/baseline_*.csv` y conclusiones en la sección 12 del notebook.

| Paso D | F1 macro CV | F1 Disc CV | F1 macro inter | F1 Disc inter |
|---|---|---|---|---|
| XGBoost | 78.9 | 65.2 | 69.8 | 42.3 |
| Gradient Boosting | 78.4 | 64.2 | 69.7 | 42.0 |

**Paso a Windows (20–21 dic).** Sin conda: entorno con `uv` en `..\.venv-comia` (Python 3.11.7 y las versiones
exactas de `requirements-comia.txt`). `verificar_entorno.py` dio `ENTORNO IDÉNTICO`. Dataset en `..\SPRSound-main`
(la ruta por omisión de `comia.py`). Suspensión e hibernación desactivadas con cargador, tapa sin acción; HWiNFO64
registrando a `..\hwinfo_logs\`. Sin reinicios en Windows hasta ahora.

**Alcance (aclarado con Edgar, 22 dic).** El documento de la doctora solo da instrucciones para los Experimentos
1 y 2. Las wavelets y la agregación robusta salen de una frase de la hipótesis, no de sus instrucciones. Además, según
Edgar, la doctora habló de tres caminos: línea base, multiescala y deep learning (este último lo hace ella). Por eso
**los Experimentos 3 a 5 son exploratorios**: se le presentan como anexo ya calculado y ella decide si entran.
No agregar más (otras versiones del dataset, más ramas) hasta que ella oriente.

**Regla de decisión** (fijada antes de correr): "mejora" solo si el IC 95 % excluye el 0 y p ≤ 0.05.

**Experimento 2 (multiescala), terminado en Windows el 21 dic, 06:28.** Comparación principal pedida por la doctora:

| Inter (pacientes nuevos) | Diferencia | IC 95 % | p | Veredicto |
|---|---|---|---|---|
| multiescala − base62, F1 Disc | −2.6 | −8.8 a 5.8 | 0.59 | no concluyente |
| multiescala − base62, F1 macro | −7.3 | −11.0 a −2.0 | 0.04 | peor |
| base62 + multiescala − base62, F1 Disc | +1.4 | −5.3 a 9.8 | 0.75 | no concluyente |

- CV: base62 + multiescala − base62 da **+3.4** en F1 Disc (IC 1.4 a 5.1, p = 0.004) y **+2.2** en F1 macro (IC 1.0 a 3.2).
- Por escalas, 16 y 32 ms son las mejores; 4 y 8 ms son significativamente peores en CV.
- Lectura: sola no supera a la línea base (pierde en Continuo); como complemento ayuda en CV, y en inter va en la
  misma dirección sin significancia (inter tiene pocos pacientes).

**Experimento 3 (wavelets, exploratorio), terminado el 21 dic, 16:16.** DWT de 5 niveles con 31 variables.
- La CV eligió **db4** con la regla de 1 EE. db7, sym7 y db8 empatan con ella; haar queda fuera.
- CV: base62 + db4 − base62 da **+7.1** en F1 Disc (IC 4.1 a 10.3) y +3.4 en F1 macro.
- Inter: db4 − base62 en F1 Disc da +0.2 (no concluyente). base62 + db4 − base62 en F1 Disc da +5.4 (IC −1.3 a 12.7,
  p = 0.20), y la sensibilidad para Discontinuo sube de 60 a 77.
- Se comprobó que la caché wavelet es idéntica bit por bit al recálculo con el código actual, que ya trae la corrección
  de curtosis.

**Experimento 4 (agregación robusta, exploratorio), terminado el 21 dic, 19:55.**
- La CV eligió la agregación **clásica** en las dos ramas.
- Inter, rama espectral: robusta − clásica da −5.1 en F1 macro (IC −7.4 a −2.4, p Holm = 0.001), es decir, peor.
- Lo demás va hacia abajo sin significancia. Los valores extremos son información (crepitantes), no ruido.

**Experimento 5 (tres ramas, exploratorio), terminado el 22 dic, 01:15.** Espectral clásica + multiescala clásica + db4.
- CV: tres ramas da F1 macro 82.0 y F1 Disc 70.9, prácticamente igual que base62 + db4 (81.8 y 71.3).
- Inter, tres ramas − base62: F1 Disc **+0.8** (IC −6.6 a 8.4, p = 0.85) y F1 macro 0.0: **no concluyente**.
- La mejor variante en inter sigue siendo base62 + db4 (F1 Disc 47.4), sin significancia. Agregar la multiescala sobre
  la wavelet no suma.

**Incidentes en Windows.**
- La cola no encontraba jupyter: `$PSScriptRoot` sale vacío dentro de `param()` en PowerShell 5.1. Corregido.
- Con el Exp. 3 y el Exp. 4 en paralelo se agotó la memoria virtual (21 dic, 10:04) y murió el kernel del Exp. 4.
  La cola ahora corre en serie; no se perdió nada gracias a la caché.
- La laptop (ROG Flow X13) corrió todo en modo de energía limitado (~15 W, ~2 GHz), sin frenarse nunca por calor. En
  modo Rendimiento o Turbo debería ir bastante más rápido; los resultados no cambian.

## Cómo correr en Windows

PowerShell en `COMIA\`, con el entorno activo (`..\..\.venv-comia\Scripts\Activate.ps1`):
```powershell
.\correr_windows.ps1 -Datos "C:\Users\pinki\Desktop\escuela\Sound-Proyecto\SPRSound-main"                                  # Exp. 2
.\correr_windows.ps1 -Datos "C:\Users\pinki\Desktop\escuela\Sound-Proyecto\SPRSound-main" -Notebook COMIA_03_Wavelets.ipynb -Trabajos 2
```
Si se interrumpe, repetir el mismo comando: sigue de la caché.

## Después

- Presentar a la doctora: núcleo con los Experimentos 1 y 2, y los Experimentos 3 a 5 como anexo exploratorio. Preguntarle
  si las wavelets y la agregación robusta entran y cuál es la tercera rama (¿su deep learning?).
- Verificar en el texto completo el estudio de wavelets citado (SciELO, db7/sym7) antes de citarlo.
- Ablación, combinación de wavelets y "clásico + robusto": solo si la doctora lo pide.
- Preparar la versión final para el repo de Edgar: **solo** código, notebooks, resultados y figuras del paper. No van
  el documento de instrucciones de la doctora, `diagnostico_laptop/`, `ESTADO.md`, la caché ni nada de este repo
  privado que no sea parte del artículo.
