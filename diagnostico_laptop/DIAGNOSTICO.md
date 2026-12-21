# Diagnóstico: la laptop se reinicia sola con carga sostenida

Equipo: ASUS ROG Flow X13 GV301RE · AMD Ryzen 9 6900HS (8 núcleos, 16 hilos) · 14 GB de RAM · Ubuntu con kernel
6.17, controlador de frecuencia `amd-pstate-epp`.

## Qué pasó (Linux, 18 al 20 de diciembre de 2026)

La laptop se apagó y volvió a arrancar sola **6 veces** mientras corrían los experimentos del paper. En ningún caso
quedó un mensaje de apagado ni un error del kernel: el registro del sistema se corta de golpe a mitad de una línea
normal. Eso es un **reinicio duro**, como si se fuera la luz.

| Cuándo | Qué corría | Perfil de energía | Hilos | Frecuencia / temperatura justo antes |
|---|---|---|---|---|
| 18 dic ~21:56 | XGBoost (validación cruzada) | rendimiento | 16 | no se medía |
| 19 dic 17:02 | XGBoost, segundos después de guardar un pliegue | rendimiento | 16 | no se medía |
| 20 dic 14:44 | XGBoost | rendimiento | 16 | no se medía |
| 20 dic 17:08 | XGBoost (modelo final) | balanceado | 8 | ~3.5 GHz, **78 °C estable** |
| 20 dic 18:57 | Gradient Boosting | balanceado | 16 | ~3.5 GHz, 78 °C, salto a 84 °C en el último registro |
| 20 dic 20:32 | Gradient Boosting | turbo apagado, preferencia "balance_performance" | 8 | ~2.9 GHz, **64 °C** |

**Lo que sí aguantó:** perfil "ahorro de energía" (`power-saver`), 4 hilos, ~1.8 GHz, 60–65 °C, durante más de una
hora (17:44 a 18:49 del 20 de diciembre), incluido el modelo final de XGBoost.

Los registros completos están en `registros_linux/`:
- `temperatura.log`: temperatura de CPU y GPU, carga, frecuencia media y memoria libre cada 10 s (desde el 20 dic 16:15).
- `arranques.txt` y `final_de_cada_arranque.txt`: cuándo empezó y terminó cada arranque, y sus últimas líneas.
- `corrida_*.log`: salida de cada corrida.

## Qué se descartó

- **Calor:** el último reinicio fue a 64 °C, y en los anteriores la temperatura estaba estable, sin subir antes del corte.
- **Memoria:** siempre había más de 10 GB libres.
- **Batería:** estaba conectada y al 100 %.
- **Turbo del CPU:** el último reinicio fue con el turbo apagado.
- **Un modelo en particular:** pasó con XGBoost y con Gradient Boosting.
- **Suspensión:** se bloqueó con `systemd-inhibit` y aun así se reinició.

## Hipótesis

1. **Manejo de energía de Linux en esta laptop** (controlador `amd-pstate-epp`, kernel muy nuevo, gráficas híbridas
   AMD + NVIDIA). Las ROG están pensadas para Windows con Armoury Crate; en Linux son comunes los reinicios por
   transiciones de energía.
2. **Hardware:** la entrega de energía al CPU (VRM), el cargador o la RAM fallan con carga sostenida.

Si en Windows corre horas sin problema, es la 1. Si también se reinicia en Windows, es la 2.

## Pruebas en Windows

### 1. Preparar

- Armoury Crate → modo **Rendimiento** (no Turbo) y conectado al cargador original.
- Que no se suspenda ni al cerrar la tapa (PowerShell **como administrador**):
  ```powershell
  powercfg /change standby-timeout-ac 0
  powercfg /change hibernate-timeout-ac 0
  powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
  powercfg /setactive SCHEME_CURRENT
  ```
- Instalar **HWiNFO64** (gratis), abrir "Sensors only" y activar el registro a CSV (botón con el disco, "Start
  Logging") cada 2 s. Lo importante: CPU Package Power, Tctl/Tdie, frecuencia de núcleos, voltaje del núcleo (VDDCR)
  y, si aparece, "WHEA errors".

### 2. Correr

La prueba de carga es el propio experimento (`ESTADO.md` dice cómo). Dejar HWiNFO registrando mientras corre.

### 3. Si se reinicia: revisar el Visor de eventos

En PowerShell (no hace falta administrador para leer):

```powershell
# Apagados inesperados (41 = Kernel-Power, 6008 = apagado inesperado, 1001 = pantalla azul)
Get-WinEvent -FilterHashtable @{LogName='System'; Id=41,6008,1001} -MaxEvents 10 |
    Format-List TimeCreated, Id, Message

# Errores de hardware que el CPU reporta (machine check)
Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-WHEA-Logger'} -MaxEvents 10 |
    Format-List TimeCreated, Id, Message
```

| Lo que aparece | Qué significa |
|---|---|
| Eventos **WHEA-Logger** (sobre todo "Machine Check" o "Processor Core") | El CPU detectó un error de hardware: CPU, voltaje o placa |
| **Kernel-Power 41** con `BugcheckCode = 0` y nada más | Se cortó la energía sin aviso: cargador, batería o VRM |
| **1001 / BugCheck** (pantalla azul) | Falla de un controlador o del sistema; el código del error dice cuál |
| Nada, y corre horas sin problema | El problema era Linux (hipótesis 1) |

### 4. Pruebas extra si se reinicia en Windows

- **Sin cargador:** correr 20–30 min solo con batería. Si con batería no se reinicia y con cargador sí, apunta al
  cargador.
- **RAM:** MemTest86 desde una USB (una pasada completa).
- **BIOS:** actualizar a la última versión desde MyASUS.
- **Prueba de estrés comparable:** OCCT, prueba "CPU" con datos grandes, 30 min. Si la reproduce, es hardware.

## Si resulta ser Linux

Opciones para cuando se vuelva a usar Linux con cargas largas, de menos a más invasiva:

1. Correr siempre en `power-saver` (lo que sí aguantó).
2. Actualizar el BIOS y el kernel.
3. Parámetros del kernel en GRUB: `amd_pstate=passive` (o `amd_pstate=disable`) y, si sigue, `processor.max_cstate=1`
   para evitar transiciones a estados de reposo profundos.
4. Instalar `asusctl` / `supergfxctl` (proyecto asus-linux) para manejar perfiles y gráficas como lo hace Armoury Crate.

Si se prueba alguna, anotar aquí qué se cambió y si aguantó.
