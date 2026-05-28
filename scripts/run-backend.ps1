# Run backend on port 8000, freeing the port if needed
# Usage (PowerShell):
#   .\scripts\run-backend.ps1

$port = 8000
Write-Output "Ensuring port $port is free..."
try {
    $conns = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue
    if ($conns) {
        $pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique | Where-Object { $_ -ne $null }
        foreach ($pid in $pids) {
            Write-Output "Stopping process $pid that is using port $port"
            try { Stop-Process -Id $pid -Force -ErrorAction Stop } catch { Write-Warning "Could not stop process $pid: $_" }
        }
    } else {
        Write-Output "No process found on port $port"
    }
} catch {
    Write-Warning "Could not check port usage: $_"
}

# Start uvicorn in the current console (so logs are visible). Adjust python path if needed.
$python = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-Not (Test-Path $python)) {
    $python = "python"
}
Write-Output "Starting backend on http://127.0.0.1:$port"
& $python -m uvicorn services.main:app --host 127.0.0.1 --port $port
