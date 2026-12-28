<#
.SYNOPSIS
  Equivalente del Makefile para Windows (PowerShell, sin necesidad de instalar make).

.DESCRIPTION
  Mismos objetivos y variables que el Makefile: basta con cambiar `make` por `.\make.ps1`.

.EXAMPLE
  .\make.ps1                       # lista los objetivos
  .\make.ps1 serve                 # juego en http://127.0.0.1:8000
  .\make.ps1 parity
  .\make.ps1 train ALGO=ppo LEVEL=v3 SEED=0 STEPS=50000
  .\make.ps1 eval RUN=runs/v3/ppo/seed_100
  .\make.ps1 matrix ALGOS="ppo dqn" LEVELS=v3 SEEDS=100-104

  Si PowerShell no deja ejecutar scripts:
  powershell -ExecutionPolicy Bypass -File .\make.ps1 serve
#>
param(
    [Parameter(Position = 0)]
    [string]$Target = 'help',

    # Variables al estilo make: NOMBRE=valor
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Vars = @()
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

# --- Variables (mismos valores por defecto que el Makefile) ---------------------
$V = @{
    ALGO   = 'ppo'
    LEVEL  = 'v0'
    SEED   = '0'
    STEPS  = ''
    RUN    = ''
    ALGOS  = 'ppo'
    LEVELS = 'v3'
    SEEDS  = '100-104'
}
foreach ($item in $Vars) {
    if ($item -notmatch '^([A-Za-z_]+)=(.*)$') {
        Write-Host "Argumento no valido: '$item'. Usa NOMBRE=valor, p. ej. LEVEL=v3" -ForegroundColor Red
        exit 2
    }
    $name = $Matches[1].ToUpper()
    if (-not $V.ContainsKey($name)) {
        Write-Host "Variable desconocida: $name. Validas: $($V.Keys -join ', ')" -ForegroundColor Red
        exit 2
    }
    $V[$name] = $Matches[2]
}
if (-not $V.RUN) { $V.RUN = "runs/$($V.LEVEL)/$($V.ALGO)/seed_$($V.SEED)" }

# Python del entorno virtual si existe; si no, el del PATH.
$VenvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$Py = if (Test-Path -LiteralPath $VenvPython) { $VenvPython } else { 'python' }

# Divide "ppo dqn" o "ppo,dqn" en varios argumentos.
function Split-List([string]$Value) { @($Value -split '[\s,]+' | Where-Object { $_ }) }

# Ejecuta Python con los argumentos dados y devuelve su codigo de salida.
function Invoke-Py([string[]]$Arguments) {
    & $Py @Arguments
    exit $LASTEXITCODE
}

function Start-GameServer {
    Write-Host 'Juego en http://127.0.0.1:8000  (Ctrl+C para parar)'
    Write-Host 'Repeticiones: http://127.0.0.1:8000/?replay=replays/demo_v1.json'
    & $Py -m http.server 8000 --bind 127.0.0.1 --directory environment_JS
}

# --- Objetivos ------------------------------------------------------------------
$Help = [ordered]@{
    'help'       = 'Muestra esta ayuda'
    'setup'      = 'Crea .venv, instala requirements.txt y hace una prueba rapida'
    'test'       = 'Todos los tests (simulador + paridad + infraestructura)'
    'parity'     = 'Tests de paridad JS (core.js) frente a Python (sim/)'
    'traces'     = 'Regenera las trazas de referencia con Node (tras cambiar core.js)'
    'bench'      = 'Velocidad del simulador (objetivo: > 5.000 pasos/s por proceso)'
    'check-env'  = 'check_env (SB3 + Gymnasium) de RoadCrossingEnv en todos los niveles'
    'serve'      = 'Juego en http://127.0.0.1:8000 (repeticiones: ?replay=replays/demo_v1.json)'
    'smoke'      = 'Entrena PPO 50k pasos en CartPole (comprueba la infraestructura)'
    'train'      = 'Entrena: .\make.ps1 train ALGO=ppo LEVEL=v0 SEED=0 [STEPS=50000]'
    'eval'       = 'Evalua un modelo en los 50 mapas fijos: .\make.ps1 eval RUN=runs/v3/ppo/seed_100'
    'tune'       = 'Optuna para PPO en v3 (20 trials; se puede cortar y continuar)'
    'matrix'     = 'Matriz de ejecuciones: .\make.ps1 matrix ALGOS="ppo ppo_tuned" LEVELS=v3 SEEDS=100-104'
    'ppo-report' = 'PPO por defecto frente a ajustado en v3, semillas 100-104 (2 x 5 ejecuciones)'
    'tb'         = 'TensorBoard con todas las ejecuciones (http://localhost:6006)'
    'demo'       = 'Demo en el navegador con el adaptador: .\make.ps1 demo RUN=runs/v0/ppo/seed_100'
    'report'     = 'Compila latex_report/informe.tex a informe.pdf (sobrescribe el PDF)'
}

switch ($Target) {
    'help' {
        foreach ($k in $Help.Keys) { Write-Host ('  .\make.ps1 {0,-12} {1}' -f $k, $Help[$k]) }
        exit 0
    }
    'setup'  { & (Join-Path $PSScriptRoot 'setup.ps1'); exit $LASTEXITCODE }
    'test'   { Invoke-Py @('-m', 'pytest') }
    'parity' { Invoke-Py @('-m', 'pytest', 'tests/parity', '-q') }
    'traces' { Invoke-Py @('tools/gen_parity.py') }
    'bench'  { Invoke-Py @('tools/bench_sim.py') }
    'check-env' { Invoke-Py @('tools/check_envs.py') }
    'serve'  { Start-GameServer; exit $LASTEXITCODE }
    'smoke'  {
        Invoke-Py @('train.py', '--algo', 'ppo', '--level', 'cartpole', '--seed', '0', '--steps', '50000',
            '--eval-every', '10000', '--eval-maps', '10', '--overwrite')
    }
    'train' {
        $a = @('train.py', '--algo', $V.ALGO, '--level', $V.LEVEL, '--seed', $V.SEED)
        if ($V.STEPS) { $a += @('--steps', $V.STEPS) }
        Invoke-Py $a
    }
    'eval'   { Invoke-Py @('-m', 'training.eval_run', '--run', $V.RUN) }
    'tune'   { Invoke-Py @('tune_optuna.py') }
    'matrix' {
        $a = @('run_matrix.py', '--algos') + (Split-List $V.ALGOS) +
             @('--levels') + (Split-List $V.LEVELS) + @('--seeds') + (Split-List $V.SEEDS)
        if ($V.STEPS) { $a += @('--steps', $V.STEPS) }
        Invoke-Py $a
    }
    'ppo-report' { Invoke-Py @('run_matrix.py', '--algos', 'ppo', 'ppo_tuned', '--levels', 'v3', '--seeds', '100-104') }
    'tb'     { Invoke-Py @('-m', 'tensorboard.main', '--logdir', 'runs') }
    'demo' {
        if (-not (Test-Path -LiteralPath 'adapter/server.py')) {
            Write-Host 'Falta adapter/server.py (Katherine). Mientras tanto: .\make.ps1 serve' -ForegroundColor Yellow
            exit 1
        }
        Write-Host "Abre http://127.0.0.1:8000/?agent=ws://localhost:8765&level=$($V.LEVEL)&seed=42  (Ctrl+C para parar los dos)"
        $adapter = Start-Process -FilePath $Py -ArgumentList @('-m', 'adapter.server', '--run', $V.RUN) -NoNewWindow -PassThru
        try { Start-GameServer }
        finally { if (-not $adapter.HasExited) { Stop-Process -Id $adapter.Id -Force } }
        exit 0
    }
    'report' {
        $tectonic = Join-Path $PSScriptRoot '.venv\Scripts\tectonic.exe'
        if (-not (Test-Path -LiteralPath $tectonic)) {
            $cmd = Get-Command tectonic -ErrorAction SilentlyContinue
            $tectonic = if ($cmd) { $cmd.Source } else { $null }
        }
        Push-Location -LiteralPath (Join-Path $PSScriptRoot 'latex_report')
        try {
            if ($tectonic) {
                & $tectonic informe.tex
            } elseif (Get-Command latexmk -ErrorAction SilentlyContinue) {
                latexmk -pdf -interaction=nonstopmode informe.tex
                if ($LASTEXITCODE -eq 0) { latexmk -c }
            } else {
                Write-Host 'Falta un compilador LaTeX: ejecuta .\setup.ps1 (instala tecto) o instala tectonic o latexmk.' -ForegroundColor Red
                exit 1
            }
            exit $LASTEXITCODE
        }
        finally { Pop-Location }
    }
    default {
        Write-Host "Objetivo desconocido: '$Target'" -ForegroundColor Red
        foreach ($k in $Help.Keys) { Write-Host ('  .\make.ps1 {0,-12} {1}' -f $k, $Help[$k]) }
        exit 2
    }
}
