# Air.rs v2.1.0 — Unified Windows Uninstaller
$ErrorActionPreference = "Stop"
$InstallDir = if ($env:AIR_INSTALL_DIR) { $env:AIR_INSTALL_DIR } else { Join-Path $env:USERPROFILE ".local\bin" }
$KeepData = ($args -contains "--keep-data")

Write-Host "[air] Uninstalling Air.rs..." -ForegroundColor Yellow
Remove-Item (Join-Path $InstallDir "air-rs.exe") -Force -ErrorAction SilentlyContinue
if (-not $KeepData) {
    Remove-Item (Join-Path $env:USERPROFILE ".air-rs") -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "[air] ✓ Removed binary from $InstallDir and data ($env:USERPROFILE\.air-rs: hub\, tuning.json, placement.json, hf_token)" -ForegroundColor Green
} else {
    Write-Host "[air] ✓ Removed binary from $InstallDir (kept $env:USERPROFILE\.air-rs: hub\, tuning.json, placement.json, hf_token)" -ForegroundColor Green
}

$CurrentPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($CurrentPath -and $CurrentPath -like "*$InstallDir*") {
    $NewPath = ($CurrentPath -split ';' | Where-Object { $_ -and $_ -ne $InstallDir -and $_ -notlike "*\.air-rs*" }) -join ';'
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
}
