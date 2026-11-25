# start_webapp.ps1
# PowerShell script to launch the CNC‑AI web application (backend + frontend).
# It works regardless of folder name changes by computing paths relative to this script.

# Compute the project root (webapp\.. = project root)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")

# Path to the conda environment's Python interpreter (adjust if needed)
$PythonPath = "C:\\Users\\sanja\\anaconda3\\envs\\cnc_web\\python.exe"

# Ensure the backend package can be imported (add project root to PYTHONPATH)
$env:PYTHONPATH = $ProjectRoot

# Set working directory to project root (backend expects this)
Set-Location $ProjectRoot

# Prepare runtime directory for logs
$RuntimeDir = Join-Path $ProjectRoot "webapp\\runtime"
if (-not (Test-Path $RuntimeDir)) { New-Item -ItemType Directory -Path $RuntimeDir | Out-Null }
$BackendOutLog = Join-Path $RuntimeDir "backend_out.log"
$BackendErrLog = Join-Path $RuntimeDir "backend_err.log"

# Start the FastAPI backend via the wrapper script
$BackendScript = Join-Path $ProjectRoot "run_backend.py"
Start-Process -FilePath $PythonPath -ArgumentList @("$BackendScript") -RedirectStandardOutput $BackendOutLog -RedirectStandardError $BackendErrLog -WindowStyle Normal -WorkingDirectory $ProjectRoot

# Start the Vite frontend (npm run dev) in another window
$FrontendDir = Join-Path $ProjectRoot "webapp\\frontend"
Start-Process -FilePath "npm" -ArgumentList "run", "dev" -WorkingDirectory $FrontendDir -WindowStyle Normal

# Wait for the backend health endpoint (max 30 seconds)
$HealthUrl = "http://127.0.0.1:8000/api/health"
$MaxAttempts = 30
$Attempt = 0
while ($Attempt -lt $MaxAttempts) {
    try {
        $resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -eq 200) {
            Write-Host "Backend is up. URL: $HealthUrl"
            break
        }
    } catch { }
    Start-Sleep -Seconds 1
    $Attempt++
}
if ($Attempt -eq $MaxAttempts) {
    Write-Host "Failed to reach backend health endpoint after $MaxAttempts seconds. Check $BackendOutLog for details."
}

# End of script
