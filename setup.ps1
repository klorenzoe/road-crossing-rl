<#
.SYNOPSIS
  Prepara el proyecto en Windows desde un clon limpio (equivalente a setup.sh).

.DESCRIPTION
  1. busca un Python 3.12 o superior (numpy 2.5.5 lo exige)
  2. crea el entorno virtual .venv\
  3. instala requirements.txt
  4. comprueba que todo se importa y hace una prueba rapida (smoke test)

.EXAMPLE
  .\setup.ps1                     # instala y comprueba
  .\setup.ps1 -Tests              # ademas pasa todos los tests (pytest)
  .\setup.ps1 -Recreate           # borra .venv\ y lo crea de nuevo
  .\setup.ps1 -Python C:\Python312\python.exe   # elegir otro interprete

  Si PowerShell no deja ejecutar scripts:
  powershell -ExecutionPolicy Bypass -File .\setup.ps1
#>
[CmdletBinding()]
param(
    [switch]$Tests,
    [switch]$Recreate,
    [string]$Python = $env:PYTHON
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$MinVersion = [version]'3.12'
$VenvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

function Write-Step([string]$Message) {
    Write-Host ''
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Stop-Setup([string]$Message) {
    Write-Host $Message -ForegroundColor Red
    exit 1
}

# Ejecuta un programa y para el script si devuelve un codigo de error.
function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { Stop-Setup "Ha fallado: $Exe $($Arguments -join ' ')" }
}

# Ejecuta codigo Python pasado por la entrada estandar (como los heredoc de setup.sh).
function Invoke-PythonCode([string]$Exe, [string]$Code) {
    $Code | & $Exe -
    if ($LASTEXITCODE -ne 0) { Stop-Setup 'Ha fallado la comprobacion anterior.' }
}

# Devuelve la version de un interprete o $null si no existe o no arranca.
function Get-PythonVersion([string]$Exe, [string[]]$PreArgs = @()) {
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) { return $null }
    try {
        $out = & $Exe @PreArgs -c "import sys; print('%d.%d.%d' % sys.version_info[:3])" 2>$null
    } catch { return $null }
    if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
    return [version](($out | Select-Object -Last 1).Trim())
}

# --- 1. Python -----------------------------------------------------------------
Write-Step 'Comprobando Python'

# Orden de busqueda: -Python / $env:PYTHON, el lanzador py (3.12, luego el mas
# reciente) y por ultimo el python del PATH. El de Anaconda suele ser 3.11,
# por eso el lanzador va antes.
$candidates = @()
if ($Python) {
    $candidates += , @{ Exe = $Python; Args = @() }
} else {
    $candidates += , @{ Exe = 'py'; Args = @('-3.12') }
    $candidates += , @{ Exe = 'py'; Args = @('-3') }
    $candidates += , @{ Exe = 'python'; Args = @() }
}

$chosen = $null
$tried = @()
foreach ($c in $candidates) {
    $v = Get-PythonVersion $c.Exe $c.Args
    $label = (@($c.Exe) + $c.Args) -join ' '
    if ($v) { $tried += "$label -> $v" } else { $tried += "$label -> no encontrado" }
    if ($v -and $v -ge $MinVersion) { $chosen = $c; $chosenVersion = $v; break }
}
if (-not $chosen) {
    Stop-Setup ("Hace falta Python $MinVersion o superior. Probados:`n  " + ($tried -join "`n  ") +
        "`nInstala Python 3.12 desde python.org o indica uno con -Python <ruta\python.exe>.")
}
$PyExe = $chosen.Exe
$PyArgs = $chosen.Args
Write-Host "Python $chosenVersion ($((@($PyExe) + $PyArgs) -join ' '))"

# --- 2. Entorno virtual ----------------------------------------------------------
Write-Step 'Creando el entorno virtual en .venv\'

if ((Test-Path -LiteralPath '.venv') -and $Recreate) {
    Write-Host 'Borrando .venv\ (-Recreate)'
    Remove-Item -LiteralPath '.venv' -Recurse -Force
}

if (Test-Path -LiteralPath $VenvPython) {
    $venvVersion = Get-PythonVersion $VenvPython
    if (-not $venvVersion -or $venvVersion -lt $MinVersion) {
        Stop-Setup (".venv\ existe pero usa Python $venvVersion (hace falta $MinVersion o superior).`n" +
            "Vuelve a ejecutar con -Recreate para borrarlo y crearlo de nuevo.")
    }
    Write-Host ".venv\ ya existe (Python $venvVersion): se reutiliza"
} else {
    if (Test-Path -LiteralPath '.venv') {
        Stop-Setup '.venv\ existe pero esta incompleto. Vuelve a ejecutar con -Recreate.'
    }
    Invoke-Checked $PyExe ($PyArgs + @('-m', 'venv', '.venv'))
}

# --- 3. Dependencias -------------------------------------------------------------
Write-Step 'Instalando dependencias (requirements.txt)'
Invoke-Checked $VenvPython @('-m', 'pip', 'install', '--quiet', '--upgrade', 'pip')
Invoke-Checked $VenvPython @('-m', 'pip', 'install', '--quiet', '-r', 'requirements.txt')

# --- 4. Comprobaciones -----------------------------------------------------------
Write-Step 'Comprobando imports'
Invoke-PythonCode $VenvPython @'
import importlib
mods = ["numpy", "yaml", "pytest", "gymnasium", "torch", "stable_baselines3",
        "sb3_contrib", "optuna", "tensorboard", "websockets", "sim", "training.common"]
for m in mods:
    mod = importlib.import_module(m)
    print(f"  ok  {m:<18} {getattr(mod, '__version__', '')}")
'@

Write-Step 'Prueba rapida: simulador + entrenamiento de 2.000 pasos con CartPole'
Invoke-PythonCode $VenvPython @'
import tempfile
from pathlib import Path
from sim import CrossingSim

sim = CrossingSim("v1", seed=7)
for a in (1, 1, 0, 3, 1):
    sim.step(a)
print(f"  ok  simulador: fila {sim.state()['player']['row']} tras 5 pasos")

from train import train
# ignore_cleanup_errors: en Windows TensorBoard puede tener aun abierto algun archivo.
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    out = train("ppo", "cartpole", seed=0, steps=2000, n_envs=2, eval_every=1000,
                eval_maps=2, runs_root=Path(tmp), subproc=False, verbose=0)
    files = sorted(p.name for p in out.iterdir())
    assert {"model.zip", "meta.json", "config.json", "eval.csv", "tb"} <= set(files), files
print("  ok  train.py: escribe model.zip, meta.json, config.json, eval.csv y tb/")
'@

if ($Tests) {
    Write-Step 'Tests (pytest)'
    Invoke-Checked $VenvPython @('-m', 'pytest', '-q')
}

Write-Step 'Listo'
Write-Host 'Activa el entorno con:  .\.venv\Scripts\Activate.ps1'
Write-Host 'Y prueba:               python -m pytest tests/parity -q'
Write-Host '(En Windows no hay make: los comandos de cada objetivo estan en el Makefile.)'
