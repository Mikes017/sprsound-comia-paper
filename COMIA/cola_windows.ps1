# Encola los Experimentos 4 y 5 detrás de los que ya están corriendo, conforme se van liberando.
#
#   .\cola_windows.ps1 -Datos "C:\ruta\a\SPRSound-main" -PidExp2 14360 -PidExp3 6784
#
# Orden:
#   1. Espera a que termine el Experimento 2 (PID dado) y comprueba que dejó su tabla de la prueba oficial.
#   2. Espera a que termine el Experimento 3 (PID dado) y comprueba que dejó la wavelet elegida.
#   3. Corre el Experimento 4 con 4 búsquedas en paralelo (ya solo: en paralelo con el 3 se acabó la memoria).
#   4. Corre el Experimento 5 con 4 búsquedas en paralelo (ya solo).
# Si algo falla, se detiene y lo anota en cola_windows.log. Si el equipo se reinicia, volver a correr la cola con los
# notebooks que falten: todo lo calculado está en _cache\ y no se repite (los PID que ya no existen se ignoran).
param(
    [Parameter(Mandatory = $true)][string]$Datos,
    [int]$PidExp2 = 0,
    [int]$PidExp3 = 0,
    [string]$Entorno = ""
)

# En Windows PowerShell 5.1, $PSScriptRoot está vacío dentro de param(): la ruta por omisión se arma aquí.
Set-Location $PSScriptRoot
$registro = Join-Path $PSScriptRoot "cola_windows.log"
function Anotar($texto) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $texto" | Tee-Object -FilePath $registro -Append }
if (-not $Entorno) { $Entorno = Join-Path $PSScriptRoot "..\..\.venv-comia" }
if (-not (Test-Path (Join-Path $Entorno "Scripts\jupyter.exe"))) {
    Anotar "ALTO: no encuentro jupyter en $Entorno\Scripts. Pasar -Entorno con la ruta del entorno."
    exit 1
}
$Entorno = (Resolve-Path $Entorno).Path
$env:PATH = "$Entorno\Scripts;$env:PATH"
$env:VIRTUAL_ENV = $Entorno

function Esperar($id, $nombre) {
    if ($id -le 0) { return }
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if ($p) {
        Anotar "Esperando a $nombre (PID $id)"
        $p.WaitForExit()
    }
    Anotar "$nombre ya no está corriendo"
}

function Exigir($archivo, $nombre) {
    if (-not (Test-Path (Join-Path $PSScriptRoot "resultados\$archivo"))) {
        Anotar "ALTO: falta resultados\$archivo, así que $nombre no terminó bien. Revisar su corrida_windows_*.log"
        exit 1
    }
}

function Correr($notebook, $trabajos) {
    Anotar "Inicio de $notebook (búsquedas en paralelo: $trabajos)"
    & "$PSScriptRoot\correr_windows.ps1" -Datos $Datos -Notebook $notebook -Trabajos $trabajos
    $codigo = $LASTEXITCODE
    if ($codigo -ne 0) {
        Anotar "ALTO: $notebook terminó con código $codigo. Revisar corrida_windows_$([IO.Path]::GetFileNameWithoutExtension($notebook)).log"
        exit $codigo
    }
    Anotar "Fin de $notebook sin errores"
}

Anotar "=== Cola iniciada ==="
Esperar $PidExp2 "el Experimento 2"
Exigir "multiescala_prueba_oficial.csv" "el Experimento 2"
# En serie: con el 3 y el 4 a la vez, Windows se quedó sin memoria virtual (21 dic 10:04) y mató el kernel del 4.
Esperar $PidExp3 "el Experimento 3"
Exigir "wavelets_eleccion.csv" "el Experimento 3"
Exigir "wavelets_prueba_oficial.csv" "el Experimento 3"
Correr "COMIA_04_Agregacion.ipynb" 4
Exigir "agregacion_eleccion.csv" "el Experimento 4"
Correr "COMIA_05_Tres_ramas.ipynb" 4
Anotar "=== Cola terminada: Experimentos 4 y 5 listos ==="
