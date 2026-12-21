# SPRSound · artículo COMIA (repositorio privado de trabajo)

Repositorio de trabajo para el artículo *Physics-Inspired Multiscale Acoustic Features for Pediatric Respiratory Sound
Classification*. Es privado: aquí están también las instrucciones de la doctora, la caché de cálculos y el
diagnóstico de la laptop. La versión final para publicar se arma aparte.

| Carpeta / archivo | Qué es |
|---|---|
| `ESTADO.md` | **Dónde vamos y qué sigue** (empezar aquí) |
| `COMIA/` | Código, notebooks, resultados, figuras y caché de los experimentos (ver `COMIA/README.md`) |
| `requirements-comia.txt` | Versiones exactas de las librerías con que se calculó la caché |
| `diagnostico_laptop/` | Reinicios de la laptop con carga sostenida: evidencia, hipótesis y pruebas |
| `Physics-Inspired ... Classification.docx` | Instrucciones de la doctora |

El dataset SPRSound no se incluye; `COMIA/comia.py` lo busca en `../../SPRSound-main` o en la variable de entorno
`SPRSOUND_DATOS`.
