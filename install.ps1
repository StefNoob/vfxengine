param(
    [string]$Version = $env:VFXENGINE_VERSION,
    [string]$InstallDir = $env:VFXENGINE_INSTALL_DIR,
    [string]$Repo = $(if ($env:VFXENGINE_REPO) { $env:VFXENGINE_REPO } else { "StefNoob/vfxengine" }),
    [string]$BaseUrl = $env:VFXENGINE_BASE_URL,
    [switch]$NoPathUpdate,
    [switch]$SkipChecksum
)

$ErrorActionPreference = "Stop"
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
} catch {}

function Get-Sha256Hex($Path) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $fs = [System.IO.File]::OpenRead($Path)
        try {
            return ([System.BitConverter]::ToString($sha.ComputeHash($fs))).Replace("-", "").ToLowerInvariant()
        } finally { $fs.Dispose() }
    } finally { $sha.Dispose() }
}

function Write-Info($msg) { Write-Host "[vfxengine] $msg" -ForegroundColor Cyan }
function Write-Ok($msg) { Write-Host "[vfxengine] $msg" -ForegroundColor Green }

function Get-HttpFile($Url, $OutFile) {
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -fsSL --retry 3 --connect-timeout 20 --max-time 300 -o $OutFile $Url
        if ($LASTEXITCODE -eq 0 -and (Test-Path $OutFile)) { return }
        throw "curl.exe failed to download $Url (exit $LASTEXITCODE)"
    }
    $ProgressPreference = 'SilentlyContinue'
    Invoke-WebRequest -UseBasicParsing -TimeoutSec 120 -Uri $Url -OutFile $OutFile
}

$archRaw = $env:PROCESSOR_ARCHITEW6432
if (-not $archRaw) { $archRaw = $env:PROCESSOR_ARCHITECTURE }
if ($archRaw -eq "ARM64") {
    $triple = "x86_64-pc-windows-msvc"
    Write-Info "Windows ARM64 detected: installing x64 build (runs via built-in emulation)."
} elseif ($archRaw -eq "AMD64") {
    $triple = "x86_64-pc-windows-msvc"
} else {
    throw "Unsupported Windows architecture '$archRaw'. Prebuilt binaries support x64 (and ARM64 via emulation)."
}

if ([string]::IsNullOrWhiteSpace($Version)) {
    Write-Info "Resolving latest release tag..."
    $tag = $null
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        $effUrl = (& curl.exe -fsSL --connect-timeout 15 --max-time 30 -o NUL -w "%{url_effective}" "https://github.com/$Repo/releases/latest").Trim()
        if ($effUrl -match "/tag/([^/?#]+)$") { $tag = $Matches[1] }
    }
    if (-not $tag) {
        $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -TimeoutSec 30 -Headers @{ "User-Agent" = "vfxengine-installer" }
        $tag = $rel.tag_name
    }
    if (-not $tag) { throw "Could not determine latest vfxengine release version." }
    $Version = $tag
}
if ($Version.StartsWith("v")) { $Version = $Version.Substring(1) }

$asset = "vfxengine-$triple.zip"
if ([string]::IsNullOrWhiteSpace($BaseUrl)) {
    $BaseUrl = "https://github.com/$Repo/releases/download/v$Version"
}
$BaseUrl = $BaseUrl.TrimEnd('/')

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    if ($env:LOCALAPPDATA) { $InstallDir = Join-Path $env:LOCALAPPDATA "Programs\vfxengine" }
    else { $InstallDir = Join-Path $HOME ".local\bin" }
}

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("vfxengine-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

try {
    $zipPath = Join-Path $tmpDir $asset
    Write-Info "Downloading $asset (v$Version)..."
    Get-HttpFile "$BaseUrl/$asset" $zipPath

    if (-not $SkipChecksum) {
        $sumsPath = Join-Path $tmpDir "SHA256SUMS"
        Get-HttpFile "$BaseUrl/SHA256SUMS" $sumsPath
        $expected = $null
        foreach ($line in Get-Content $sumsPath) {
            if ($line -match "^([0-9a-fA-F]{64})\s+\*?(.+)$" -and $Matches[2].Trim() -eq $asset) {
                $expected = $Matches[1].ToLowerInvariant()
                break
            }
        }
        if (-not $expected) { throw "SHA256SUMS has no entry for $asset" }
        $actual = Get-Sha256Hex $zipPath
        if ($actual -ne $expected) { throw "SHA-256 mismatch for $asset (expected $expected, got $actual). Aborting." }
        Write-Info "SHA-256 checksum verified."
    }

    $extractDir = Join-Path $tmpDir "extract"
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem -ErrorAction Stop
        [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $extractDir)
    } catch {
        Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force
    }
    $exeSrc = Get-ChildItem -Path $extractDir -Recurse -Filter "vfxengine.exe" | Select-Object -First 1
    if (-not $exeSrc) { throw "vfxengine.exe not found inside $asset" }

    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
    $destExe = Join-Path $InstallDir "vfxengine.exe"
    Copy-Item -LiteralPath $exeSrc.FullName -Destination $destExe -Force

    $batSrc = Get-ChildItem -Path $extractDir -Recurse -Filter "Apri VFX Engine.bat" | Select-Object -First 1
    if ($batSrc) { Copy-Item -LiteralPath $batSrc.FullName -Destination (Join-Path $InstallDir "Apri VFX Engine.bat") -Force }

    if (-not $NoPathUpdate -and $env:VFXENGINE_NO_PATH_UPDATE -ne "1") {
        $cleanInstall = $InstallDir.TrimEnd('\')
        $envKey = "HKCU:\Environment"
        $keyItem = Get-Item $envKey -ErrorAction SilentlyContinue
        $rawUserPath = ""
        if ($keyItem) {
            $rawUserPath = $keyItem.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
        }
        $parts = @()
        if ($rawUserPath) { $parts = @($rawUserPath -split ";" | Where-Object { $_ -ne "" }) }
        $already = $false
        foreach ($p in $parts) { if ($p.TrimEnd('\') -ieq $cleanInstall) { $already = $true } }
        if (-not $already) {
            $newUserPath = (@($parts) + $cleanInstall) -join ";"
            New-ItemProperty -Path $envKey -Name "Path" -PropertyType ExpandString -Value $newUserPath -Force | Out-Null
            Write-Info "Added $InstallDir to user PATH (open a new terminal for all apps to see it)."
        }
        $envParts = @($env:Path -split ";")
        if ($envParts -notcontains $InstallDir) {
            $env:Path = "$InstallDir;$env:Path"
        }
    }

    $installedVersion = & $destExe --version 2>&1
    Write-Ok "Installed $installedVersion to $destExe"
    Write-Host ""
    Write-Host "Get started:"
    Write-Host "  vfxengine doctor"
    Write-Host "  vfxengine preview --open"
    Write-Host "  vfxengine quick campfire_loop"
    Write-Host ""
    Write-Host "AI Agents (MCP):"
    Write-Host "  vfxengine mcp-config          # paste-ready JSON config"
    Write-Host "  vfxengine mcp-config --npx    # npx-based config"
    Write-Host "  vfxengine skill --install     # install Claude Code skill"
} finally {
    Remove-Item -Path $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
}