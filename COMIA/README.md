# COMIA · Physics-Inspired Multiscale Acoustic Features for Pediatric Respiratory Sound Classification

Experimentos del artículo, según las instrucciones de la doctora (`../Physics-Inspired ... Classification.docx`).

| Archivo | Qué es |
|---|---|
| `comia.py` | Todo el procedimiento compartido: lectura, exclusiones, cuadros, variables, particiones, modelos, rejillas y métricas. Lo que cambia respecto al notebook original está marcado con `CORRECCIÓN` |
| `COMIA_01_Baseline.ipynb` | Experimento 1: reproducción exacta de los resultados anteriores y línea base corregida (escalera de pasos A → D) |
| `COMIA_02_Multiscale.ipynb` | Experimento 2: variables temporales en cuadros de 4, 8, 16 y 32 ms contra las 62 variables |
| `COMIA_03_Wavelets.ipynb` | Experimento 3: variables de la DWT con 5 wavelets candidatas (elegida en la CV) y fusión con las 62 variables |
| `COMIA_04_Agregacion.ipynb` | Experimento 4: resumen robusto (mediana, IQR, p90) contra el clásico en las ramas 1 y 2 |
| `COMIA_05_Tres_ramas.ipynb` | Experimento 5: método propuesto (tres ramas fusionadas) contra la línea base; comparación principal del artículo y figura principal |
| `generar_0N_*.py` | Generan los notebooks (el texto y el código viven aquí) |
| `cola_windows.ps1` | Encola los Experimentos 4 y 5 detrás del 2 y el 3, esperando a que terminen y comprobando sus resultados |
| `verificar_entorno.py` | Comprueba en otra computadora que el entorno da los mismos números que la caché (correrlo antes de continuar) |
| `correr_windows.ps1` | Ejecuta un notebook en Windows sin que el equipo se suspenda |
| `resultados/particiones_entrenamiento.csv` | Particiones por paciente (externas, internas, finales y de la regla), una fila por evento. Todos los experimentos las leen de aquí |
| `resultados/*.csv` | Tablas de resultados |
| `figuras/` | Figuras en PNG |

## Cómo correrlo

1. El dataset debe estar en `../../SPRSound-main/` (o en la ruta de la variable de entorno `SPRSOUND_DATOS`).
2. Python con `numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `matplotlib` y `nbformat`.
3. ```bash
   python3 generar_01_baseline.py
   OMP_NUM_THREADS=4 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 COMIA_01_Baseline.ipynb
   python3 generar_02_multiscale.py
   OMP_NUM_THREADS=4 jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 COMIA_02_Multiscale.ipynb
   ```
   El Experimento 1 va primero, porque crea las particiones. Lo lento se guarda en `_cache/`: si se interrumpe, al volver
   a correr sigue donde se quedó.

## Comprobaciones que hace el código

- La lectura, las 62 variables, los pliegues y la búsqueda reproducen el notebook original **con diferencia 0.0** en las
  probabilidades. Se comprobó pliegue por pliegue contra el `_cache` original, y el notebook lo vuelve a comprobar con
  las métricas.
- Ningún paciente está a la vez en entrenamiento y validación en ninguna división (externa, interna, final ni de la regla).
- Ninguna variable es NaN ni infinita, y `describir_evento` lanza un error si aparece una.
- Cada valor de cada rejilla está justificado (`REGISTRO_REJILLAS`), y se comprueba que el elegido no caiga en un
  extremo ampliable. Cada extremo se cuenta por separado, y si uno se elige en la mayoría de los pliegues se prueba un
  paso más allá del borde (`probar_mas_alla`): la rejilla basta si salir de ella no mejora el F1 interno en más de
  1 EE. También se comprueba que los parámetros fijos (iteraciones, árboles, convergencia) estén en meseta, y los
  factores de la regla de decisión pasan por la misma revisión de bordes.

## Si el equipo se apaga durante la corrida

En la laptop (Ryzen 9 6900HS), la carga sostenida a frecuencia alta provocó reinicios duros sin rastro en el registro
del sistema y con la temperatura estable: 4 durante XGBoost y 1 durante Gradient Boosting en perfil balanceado. En
perfil de ahorro de energía aguantó sin problemas. El guardado de la caché es atómico, así que un reinicio no deja
archivos a medias. Para las corridas largas:

```bash
powerprofilesctl set power-saver          # al terminar: powerprofilesctl set performance
COMIA_TRABAJOS=2 OMP_NUM_THREADS=4 systemd-inhibit --what=sleep:idle:handle-lid-switch \
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 COMIA_01_Baseline.ipynb
../diagnostico_laptop/vigilar_temperatura.sh >> temperatura.log &   # opcional: temperatura, frecuencia y memoria cada 10 s
```

`COMIA_TRABAJOS` (búsquedas en paralelo) no cambia ningún resultado; con la caché, una corrida interrumpida sigue donde
se quedó.
