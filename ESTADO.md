# Estado del trabajo (20 de diciembre de 2026)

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

**Experimento 2 (`COMIA/COMIA_02_Multiscale.ipynb`) a medias.** En `_cache/` ya están las variables de todas las
escalas y 8 de los 30 pliegues de la CV (`ms04` completo, `ms08` 3 de 5). Avance parcial en CV: ms04 72.4 de F1 macro
y 58.8 de F1 Discontinuo, contra 78.4 y 64.2 de base62.

## Siguiente: terminar el Experimento 2 en Windows

La laptop se reinicia en Linux con carga sostenida (ver `diagnostico_laptop/DIAGNOSTICO.md`). Pasos en Windows:

1. **Entorno con las mismas versiones** (Anaconda Prompt):
   ```
   conda create -n comia python=3.11.7 -y
   conda activate comia
   pip install -r requirements-comia.txt
   ```
2. **Dataset:** descomprimir `SPRSound-main.zip` en cualquier carpeta (por ejemplo `C:\datos\SPRSound-main`, que
   contenga `train_json`, `train_wav`, `test_json` y `test_wav`).
3. **Comprobar que el entorno da los mismos números que la caché** (1–2 min):
   ```
   cd COMIA
   set SPRSOUND_DATOS=C:\datos\SPRSound-main
   python verificar_entorno.py
   ```
   Debe terminar con `ENTORNO IDÉNTICO`. Si no, no seguir: los pliegues nuevos no serían comparables con los guardados.
4. **Preparar Windows** según la sección "Pruebas en Windows" de `diagnostico_laptop/DIAGNOSTICO.md` (Armoury Crate
   en Rendimiento, sin suspensión al cerrar la tapa, HWiNFO registrando).
5. **Correr** (PowerShell, con el entorno `comia` activo):
   ```powershell
   cd COMIA
   .\correr_windows.ps1 -Datos "C:\datos\SPRSound-main"
   ```
   Si PowerShell no deja ejecutar scripts: `Set-ExecutionPolicy -Scope Process Bypass` y repetir. Si se interrumpe,
   repetir el mismo comando: sigue donde se quedó. Falta de 3 a 4 horas de cómputo.
6. **Subir** el notebook ejecutado, `resultados/`, `figuras/` y `_cache/` a este repo.

## Después

- Analizar el Experimento 2 y escribir sus conclusiones (comparación principal: `multiescala` − `base62` en F1
  Discontinuo de inter; segunda: `base62 + multiescala` − `base62`; regla: mejora solo si el IC excluye el 0 y p ≤ 0.05).
- Ramas de wavelets y agregación robusta: esperan la especificación de la doctora.
- Preparar la versión final para el repo de Edgar: **solo** código, notebooks, resultados y figuras del paper. No van
  el documento de instrucciones de la doctora, `diagnostico_laptop/`, `ESTADO.md`, la caché ni nada de este repo
  privado que no sea parte del artículo.
