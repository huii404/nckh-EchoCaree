[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 8000,
    [string]$IndoorMapPath = "configs/indoor_map_floorplan_sample.json"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$resolvedIndoorMapPath = if ([System.IO.Path]::IsPathRooted($IndoorMapPath)) {
    $IndoorMapPath
}
else {
    Join-Path $repoRoot $IndoorMapPath
}
$resolvedIndoorMapPath = [System.IO.Path]::GetFullPath($resolvedIndoorMapPath)
$pythonPath = Join-Path $repoRoot ".venv\Scripts\python.exe"
$cloudflaredPath = Join-Path $PSScriptRoot "cloudflared.exe"
$cloudflaredCommand = Get-Command cloudflared -ErrorAction SilentlyContinue
if (-not (Test-Path -LiteralPath $cloudflaredPath) -and $cloudflaredCommand) {
    $cloudflaredPath = $cloudflaredCommand.Source
}
$activePort = $Port
$localEndpoint = $null
$token = [Guid]::NewGuid().ToString("N")
$serverOut = Join-Path $env:TEMP "echocaree-server-$token.out.log"
$serverErr = Join-Path $env:TEMP "echocaree-server-$token.err.log"
$tunnelOut = Join-Path $env:TEMP "echocaree-tunnel-$token.out.log"
$tunnelErr = Join-Path $env:TEMP "echocaree-tunnel-$token.err.log"
$serverProcess = $null
$tunnelProcess = $null
$startedServerHere = $false

function Test-Backend {
    try {
        $null = Invoke-WebRequest -Uri $localEndpoint -TimeoutSec 2 -UseBasicParsing
        return $true
    }
    catch {
        return $false
    }
}

function Test-PortAvailable([int]$CandidatePort) {
    $listener = $null
    try {
        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $CandidatePort)
        $listener.Start()
        return $true
    }
    catch {
        return $false
    }
    finally {
        if ($listener) { $listener.Stop() }
    }
}

function Start-BackendProcess([string]$FilePath, [string[]]$ArgumentList) {
    return Start-Process `
        -FilePath $FilePath `
        -ArgumentList $ArgumentList `
        -WorkingDirectory $repoRoot `
        -WindowStyle Hidden `
        -PassThru `
        -RedirectStandardOutput $serverOut `
        -RedirectStandardError $serverErr
}

function Wait-Backend([System.Diagnostics.Process]$Process, [int]$TimeoutSeconds) {
    for ($attempt = 0; $attempt -lt $TimeoutSeconds; $attempt++) {
        if ($Process.HasExited) { return $false }
        if (Test-Backend) { return $true }
        Start-Sleep -Seconds 1
    }
    return (Test-Backend)
}

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw "Không tìm thấy Python virtualenv: $pythonPath. Hãy tạo .venv và cài code/requirements.txt."
}
if (-not (Test-Path -LiteralPath $cloudflaredPath)) {
    throw "Không tìm thấy cloudflared. Hãy cài cloudflared hoặc đặt cloudflared.exe trong thư mục tools."
}
if (-not (Test-Path -LiteralPath $resolvedIndoorMapPath -PathType Leaf)) {
    throw "Không tìm thấy file bản đồ: $resolvedIndoorMapPath. Hãy kiểm tra tham số -IndoorMapPath."
}

# Dùng UTF-8 cho nội dung tiếng Việt trên Windows PowerShell 5.1.
try {
    [Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $OutputEncoding = [System.Text.UTF8Encoding]::new($false)
}
catch { }

Write-Warning "Quick Tunnel tạo URL HTTPS công khai. Bất kỳ ai có URL đều có thể truy cập khi tunnel chạy; chỉ dùng dữ liệu mẫu."
Write-Host "Bản đồ trong nhà: $resolvedIndoorMapPath"
if ([IO.Path]::GetFileName($resolvedIndoorMapPath) -eq "indoor_map_floorplan_sample.json") {
    Write-Warning "Đang dùng sơ đồ mẫu tổng hợp, không dùng để dẫn đường hoặc đánh giá nhà thật. Dùng -IndoorMapPath để chọn bản đồ đo thực."
}

while (-not (Test-PortAvailable $activePort)) {
    if ($activePort -ge 65535) {
        throw "Không tìm thấy cổng trống từ $Port trở lên."
    }
    $activePort++
}
if ($activePort -ne $Port) {
    Write-Warning "Cổng $Port đang được sử dụng; khởi chạy backend test trên cổng $activePort và giữ nguyên backend cũ."
}
$localEndpoint = "http://127.0.0.1:$activePort/phone"

$previousIndoorMapPath = $env:ECHOCARE_INDOOR_MAP
$env:ECHOCARE_INDOOR_MAP = $resolvedIndoorMapPath

try {
    $uvicorn = Get-Command uvicorn -ErrorAction SilentlyContinue
    if ($uvicorn) {
        Write-Host "Đang thử chạy uvicorn có sẵn..."
        try {
            $serverProcess = Start-BackendProcess $uvicorn.Source @(
                "api.server:app", "--app-dir", "code", "--host", "127.0.0.1", "--port", "$activePort"
            )
            if (Wait-Backend $serverProcess 45) {
                $startedServerHere = $true
            }
            else {
                if (-not $serverProcess.HasExited) {
                    Stop-Process -Id $serverProcess.Id -Force -ErrorAction SilentlyContinue
                }
                $serverProcess = $null
                Write-Warning "uvicorn không khởi động được; tự chuyển sang Python trong .venv."
            }
        }
        catch {
            if ($serverProcess -and -not $serverProcess.HasExited) {
                Stop-Process -Id $serverProcess.Id -Force -ErrorAction SilentlyContinue
            }
            $serverProcess = $null
            Write-Warning "Không chạy được uvicorn có sẵn ($($_.Exception.Message)); chuyển sang .venv."
        }
    }
    else {
        Write-Host "Không tìm thấy uvicorn trong PATH; dùng Python .venv."
    }

    if (-not $startedServerHere) {
        $serverProcess = Start-BackendProcess $pythonPath @(
            "-m", "uvicorn", "api.server:app", "--app-dir", "code", "--host", "127.0.0.1", "--port", "$activePort"
        )
        if (-not (Wait-Backend $serverProcess 60)) {
            $details = Get-Content -LiteralPath $serverErr -ErrorAction SilentlyContinue | Select-Object -Last 20
            throw "FastAPI không khởi động được từ .venv. Server log:`n$($details -join [Environment]::NewLine)"
        }
        $startedServerHere = $true
    }

    $tunnelProcess = Start-Process `
        -FilePath $cloudflaredPath `
        -ArgumentList @("tunnel", "--url", "http://127.0.0.1:$activePort") `
        -WorkingDirectory $repoRoot `
        -WindowStyle Hidden `
        -PassThru `
        -RedirectStandardOutput $tunnelOut `
        -RedirectStandardError $tunnelErr

    $publicUrl = $null
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        if ($tunnelProcess.HasExited) {
            $details = Get-Content -LiteralPath $tunnelErr -ErrorAction SilentlyContinue | Select-Object -Last 15
            throw "Cloudflare Tunnel đã dừng:`n$($details -join [Environment]::NewLine)"
        }
        $logs = @(
            Get-Content -LiteralPath $tunnelOut -ErrorAction SilentlyContinue
            Get-Content -LiteralPath $tunnelErr -ErrorAction SilentlyContinue
        ) -join [Environment]::NewLine
        $match = [regex]::Match($logs, "https://[a-z0-9-]+\.trycloudflare\.com")
        if ($match.Success) {
            $publicUrl = $match.Value
            break
        }
        Start-Sleep -Seconds 1
    }
    if (-not $publicUrl) { throw "Không nhận được URL HTTPS trong 60 giây. Xem log $tunnelErr" }

    Write-Host ""
    Write-Host "Web PC       : $publicUrl/"
    Write-Host "Web điện thoại: $publicUrl/phone"
    Write-Host "Địa chỉ local: http://127.0.0.1:$activePort/ (chỉ dùng trên PC; camera điện thoại cần HTTPS)"
    Write-Host "Đang mở Dashboard PC. Quét QR trong tab Camera AI hoặc mở link điện thoại trên điện thoại."
    Write-Host "Nhấn Ctrl+C để dừng tunnel và backend do script khởi chạy."
    Start-Process $publicUrl

    while (-not $tunnelProcess.HasExited) { Start-Sleep -Seconds 1 }
}
finally {
    if ($tunnelProcess -and -not $tunnelProcess.HasExited) {
        Stop-Process -Id $tunnelProcess.Id -Force -ErrorAction SilentlyContinue
    }
    if ($startedServerHere -and $serverProcess -and -not $serverProcess.HasExited) {
        Stop-Process -Id $serverProcess.Id -Force -ErrorAction SilentlyContinue
    }
    if ($null -eq $previousIndoorMapPath) {
        Remove-Item Env:ECHOCARE_INDOOR_MAP -ErrorAction SilentlyContinue
    }
    else {
        $env:ECHOCARE_INDOOR_MAP = $previousIndoorMapPath
    }
    Remove-Item -LiteralPath $serverOut, $serverErr, $tunnelOut, $tunnelErr -Force -ErrorAction SilentlyContinue
}
