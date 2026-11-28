[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $repoRoot ".venv\Scripts\python.exe"
$cloudflaredPath = Join-Path $PSScriptRoot "cloudflared.exe"
$phoneEndpoint = "http://127.0.0.1:$Port/phone"
$tempToken = [Guid]::NewGuid().ToString("N")
$serverStdout = Join-Path $env:TEMP "echocaree-uvicorn-$tempToken.out.log"
$serverStderr = Join-Path $env:TEMP "echocaree-uvicorn-$tempToken.err.log"
$tunnelStdout = Join-Path $env:TEMP "echocaree-cloudflared-$tempToken.out.log"
$tunnelStderr = Join-Path $env:TEMP "echocaree-cloudflared-$tempToken.err.log"
$serverProcess = $null
$tunnelProcess = $null
$startedServerHere = $false

function Test-PhoneEndpoint {
    try {
        $null = Invoke-WebRequest -Uri $phoneEndpoint -TimeoutSec 2 -UseBasicParsing
        return $true
    }
    catch {
        return $false
    }
}

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw "Không tìm thấy Python virtualenv: $pythonPath"
}
if (-not (Test-Path -LiteralPath $cloudflaredPath)) {
    throw "Không tìm thấy Cloudflare Tunnel: $cloudflaredPath"
}

Write-Warning "Quick Tunnel tạo URL HTTPS công khai. Người có URL có thể truy cập EchoCaree khi tunnel chạy; không nhập hồ sơ hoặc dữ liệu thật."
$confirmation = Read-Host "Nhập PUBLIC để tiếp tục"
if ($confirmation -cne "PUBLIC") {
    Write-Host "Đã hủy, không tạo tunnel."
    exit 0
}

try {
    if (-not (Test-PhoneEndpoint)) {
        $serverProcess = Start-Process `
            -FilePath $pythonPath `
            -ArgumentList @("-m", "uvicorn", "api.server:app", "--app-dir", "code", "--host", "127.0.0.1", "--port", "$Port") `
            -WorkingDirectory $repoRoot `
            -WindowStyle Hidden `
            -PassThru `
            -RedirectStandardOutput $serverStdout `
            -RedirectStandardError $serverStderr
        $startedServerHere = $true

        $serverReady = $false
        for ($attempt = 0; $attempt -lt 45; $attempt++) {
            if ($serverProcess.HasExited) {
                throw "FastAPI đã dừng khi khởi động. Xem log: $serverStderr"
            }
            if (Test-PhoneEndpoint) {
                $serverReady = $true
                break
            }
            Start-Sleep -Seconds 1
        }
        if (-not $serverReady) {
            throw "FastAPI không sẵn sàng tại $phoneEndpoint trong 45 giây. Xem log: $serverStderr"
        }
    }
    else {
        Write-Host "FastAPI đã chạy tại http://127.0.0.1:$Port; sẽ dùng server hiện có."
    }

    $tunnelProcess = Start-Process `
        -FilePath $cloudflaredPath `
        -ArgumentList @("tunnel", "--url", "http://127.0.0.1:$Port") `
        -WorkingDirectory $repoRoot `
        -WindowStyle Hidden `
        -PassThru `
        -RedirectStandardOutput $tunnelStdout `
        -RedirectStandardError $tunnelStderr

    $tunnelUrl = $null
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        if ($tunnelProcess.HasExited) {
            $details = Get-Content -LiteralPath $tunnelStderr -ErrorAction SilentlyContinue | Select-Object -Last 12
            throw "cloudflared đã dừng. $($details -join [Environment]::NewLine)"
        }

        $logText = @(
            Get-Content -LiteralPath $tunnelStdout -ErrorAction SilentlyContinue
            Get-Content -LiteralPath $tunnelStderr -ErrorAction SilentlyContinue
        ) -join [Environment]::NewLine
        $match = [regex]::Match($logText, "https://[a-z0-9-]+\.trycloudflare\.com")
        if ($match.Success) {
            $tunnelUrl = $match.Value
            break
        }
        Start-Sleep -Seconds 1
    }

    if (-not $tunnelUrl) {
        throw "Không nhận được URL Quick Tunnel trong 60 giây. Xem log: $tunnelStderr"
    }

    Write-Host ""
    Write-Host "Dashboard PC : $tunnelUrl/"
    Write-Host "Điện thoại   : $tunnelUrl/phone"
    Write-Host ""
    Write-Host "Mở Dashboard bằng link HTTPS để QR trỏ đúng link điện thoại. Cấp quyền Camera và Vị trí trên điện thoại."
    Write-Host "Nhấn Ctrl+C để đóng tunnel."

    while (-not $tunnelProcess.HasExited) {
        Start-Sleep -Seconds 1
    }
}
finally {
    if ($tunnelProcess -and -not $tunnelProcess.HasExited) {
        Stop-Process -Id $tunnelProcess.Id -Force -ErrorAction SilentlyContinue
    }
    if ($startedServerHere -and $serverProcess -and -not $serverProcess.HasExited) {
        Stop-Process -Id $serverProcess.Id -Force -ErrorAction SilentlyContinue
    }

    Remove-Item -LiteralPath $serverStdout, $serverStderr, $tunnelStdout, $tunnelStderr -Force -ErrorAction SilentlyContinue
}
