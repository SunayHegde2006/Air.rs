# Air.rs v2.1.0 — Unified Windows Installer / Uninstaller
$ErrorActionPreference = "Stop"
$Repo = "SunayHegde2006/Air.rs"
$InstallDir = if ($env:AIR_INSTALL_DIR) { $env:AIR_INSTALL_DIR } else { Join-Path $env:USERPROFILE ".local\bin" }
$VersionSpec = if ($env:AIR_VERSION) { $env:AIR_VERSION } else { "latest" }
$FallbackVersion = "2.1.0"

$DoUninstall = ($args -contains "--uninstall" -or $args -contains "-u" -or $args -contains "uninstall")
$KeepData = ($args -contains "--keep-data")

if ($DoUninstall) {
    Write-Host "[air] Uninstalling Air.rs..." -ForegroundColor Yellow
    Remove-Item (Join-Path $InstallDir "air-rs.exe") -Force -ErrorAction SilentlyContinue
    if (-not $KeepData) {
        Remove-Item (Join-Path $env:USERPROFILE ".air-rs") -Recurse -Force -ErrorAction SilentlyContinue
        Write-Host "[air] ✓ Air.rs uninstalled from $InstallDir and $env:USERPROFILE\.air-rs" -ForegroundColor Green
    } else {
        Write-Host "[air] ✓ Air.rs binary removed from $InstallDir (kept $env:USERPROFILE\.air-rs)" -ForegroundColor Green
    }
    exit 0
}

Write-Host "[air] Installing Air.rs v$FallbackVersion on Windows..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

$Installed = $false
try {
    $ApiUrl = if ($VersionSpec -eq "latest") {
        "https://api.github.com/repos/$Repo/releases/latest"
    } else {
        $Tag = $VersionSpec.TrimStart('v')
        "https://api.github.com/repos/$Repo/releases/tags/v$Tag"
    }
    $Release = Invoke-RestMethod $ApiUrl
    $Asset = $Release.assets | Where-Object { $_.name -like "*windows*" -or $_.name -like "*.zip" } | Select-Object -First 1

    if ($Asset) {
        $ZipPath = Join-Path $env:TEMP "air-rs.zip"
        Invoke-WebRequest -Uri $Asset.browser_download_url -OutFile $ZipPath
        Expand-Archive -Path $ZipPath -DestinationPath $InstallDir -Force
        Remove-Item $ZipPath -Force -ErrorAction SilentlyContinue
        if (Test-Path (Join-Path $InstallDir "air-rs.exe")) {
            $Installed = $true
            Write-Host "[air] Downloaded pre-built binary to $InstallDir" -ForegroundColor Green
        }
    }
} catch {
    Write-Host "[air] Release download skipped, checking local builds..." -ForegroundColor Yellow
}

if (-not $Installed) {
    if (Test-Path "target\release\air-rs.exe") {
        Copy-Item "target\release\air-rs.exe" "$InstallDir\air-rs.exe" -Force
        $Installed = $true
    } elseif (Get-Command cargo -ErrorAction SilentlyContinue) {
        Write-Host "[air] Building air-cli from source with Cargo..." -ForegroundColor Cyan
        if (Test-Path "Cargo.toml") {
            cargo build --release -p air-cli
            if (Test-Path "target\release\air-rs.exe") {
                Copy-Item "target\release\air-rs.exe" "$InstallDir\air-rs.exe" -Force
                $Installed = $true
            }
        } else {
            cargo install --git "https://github.com/$Repo.git" air-cli --root (Split-Path $InstallDir -Parent)
            if (Test-Path "$InstallDir\air-rs.exe") {
                $Installed = $true
            }
        }
    }
}

if ($Installed) {
    $CurrentPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Entries = @()
    if ($CurrentPath) { $Entries = $CurrentPath -split ';' | Where-Object { $_ } }
    if ($Entries -notcontains $InstallDir) {
        $NewPath = (($Entries + $InstallDir) -join ';')
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        Write-Host "[air] Added $InstallDir to User PATH environment variable." -ForegroundColor Green
    }
    Write-Host "[air] ✓ Air.rs installed successfully to $InstallDir\air-rs.exe" -ForegroundColor Green
    Write-Host "[air]   Launch 10-view TUI: air-rs" -ForegroundColor Cyan
    Write-Host "[air]   Zero-config HF Download (+ [t] HF_TOKEN): press [9] inside TUI" -ForegroundColor Cyan
    Write-Host "[air]   Hardware placement override: press [0] inside TUI or run: air-rs plan <model>" -ForegroundColor Cyan
    Write-Host "[air]   Zero-copy mmap GGUF (incl. 3D MoE) + prefill_v3 + 15/15 GPU Q4 + .uqe.json server" -ForegroundColor Cyan
    Write-Host "[air]   Strata-style Tune sweep: air-rs tune" -ForegroundColor Cyan
    Write-Host "[air]   Headless CLI help: air-rs --no-tui --help" -ForegroundColor Cyan
} else {
    Write-Host "[air-error] Could not install pre-built binary or compile via Cargo." -ForegroundColor Red
    Write-Host "[air-error] Install Rust via https://rustup.rs and run 'cargo build --release -p air-cli'." -ForegroundColor Red
    exit 1
}
