# Ejecuta un notebook de COMIA en Windows sin que el equipo se suspenda mientras corre.
#
#   .\correr_windows.ps1 -Datos "C:\ruta\a\SPRSound-main"                       # Experimento 2 (por omision)
#   .\correr_windows.ps1 -Datos "C:\ruta\a\SPRSound-main" -Notebook COMIA_01_Baseline.ipynb
#
# -Trabajos: busquedas en paralelo (no cambia los resultados). Si el equipo se reinicia, bajar a 2.
# Si se interrumpe, volver a correr el mismo comando: lo ya calculado esta en _cache\ y no se repite.
param(
    [string]$Datos = "",
    [string]$Notebook = "COMIA_02_Multiscale.ipynb",
    [int]$Trabajos = 4
)

Set-Location $PSScriptRoot
if ($Datos) { $env:SPRSOUND_DATOS = $Datos }
$env:COMIA_TRABAJOS = "$Trabajos"
$env:OMP_NUM_THREADS = "4"
$env:PYTHONUTF8 = "1"

# Pide a Windows que no suspenda el equipo mientras este proceso siga vivo (no cubre cerrar la tapa: ver DIAGNOSTICO.md).
Add-Type -Namespace Win32 -Name Energia -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[Win32.Energia]::SetThreadExecutionState([uint32]2147483649) | Out-Null    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

$log = "corrida_windows_$([IO.Path]::GetFileNameWithoutExtension($Notebook)).log"
Write-Host "Inicio: $(Get-Date)  ->  $Notebook  (registro en $log)"
cmd /c "jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $Notebook > $log 2>&1"
$codigo = $LASTEXITCODE
[Win32.Energia]::SetThreadExecutionState([uint32]2147483648) | Out-Null    # vuelve al comportamiento normal
Write-Host "Fin: $(Get-Date)  ->  codigo $codigo"
if ($codigo -ne 0) { Get-Content $log -Tail 30 }
exit $codigo
