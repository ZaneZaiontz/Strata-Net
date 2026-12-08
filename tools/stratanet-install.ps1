# Installs Strata-Net from its release for this user (no administrator), checked against the release's SHA256.txt,
# then joins a pool with the owner's line, using stratanet.cmd join (docs/POOLS.md).  Without a line it only installs.
#   powershell -ExecutionPolicy Bypass -File stratanet-install.ps1 [strata-net:...] [-Dir DIR] [-From URL|FOLDER] [--dry-run] [stratanet join options]
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$Dir = "",
    [string]$From = "",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest = @()
)
$ErrorActionPreference = "Stop"
$Release = "latest"
$Repo = "ZaneZaiontz/Strata-Net"

function Stop-Install($Message) {
    [Console]::Error.WriteLine("stratanet: $Message")
    exit 1
}

function Get-Size($Name) {
    if ($From -notmatch "^https?://") { return "{0:N0} MB" -f ((Get-Item -LiteralPath (Join-Path $From $Name)).Length / 1MB) }
    $Length = & "$env:SystemRoot\System32\curl.exe" -fsIL "$From/$Name" | Where-Object { $_ -match "^content-length:\s*(\d+)" } |
        ForEach-Object { [long]$Matches[1] } | Select-Object -Last 1
    if ($Length) { "{0:N0} MB" -f ($Length / 1MB) } else { "size unknown" }
}

if ($IsMacOS) { Stop-Install "a Mac cannot be a pool member yet: its engine cannot serve layers for a pool." }
if ($IsLinux) { Stop-Install "this script is for Windows. On Linux, use stratanet-install.sh." }
if (-not $Dir) { $Dir = Join-Path $env:LOCALAPPDATA "Programs\Strata-Net" }
$Line = $Rest | Where-Object { $_.StartsWith("strata-net:") } | Select-Object -First 1
$DryRun = $Rest -contains "--dry-run"
$Rest = @($Rest | Where-Object { $_ -ne $Line -and $_ -ne "--dry-run" })
if (-not $From) {
    $From = if ($Release -eq "latest") { "https://github.com/$Repo/releases/latest/download" } else { "https://github.com/$Repo/releases/download/$Release" }
}
if ((Test-Path -LiteralPath $Dir) -and -not (Test-Path -LiteralPath (Join-Path $Dir "LINK_VERSION")) -and (Get-ChildItem -Force -LiteralPath $Dir)) {
    Stop-Install "$Dir is not empty and holds no Strata-Net: choose another folder with -Dir."
}
$Command = Join-Path $Dir "stratanet.cmd"
if ($DryRun) {
    Write-Host "stratanet (dry run): download SHA256.txt and strata-net.tar.gz from $From, check the archive, unpack it into $Dir"
    if ($Line) { Write-Host "stratanet (dry run): then run: & `"$Command`" join $Line $($Rest -join ' ')" }
    exit 0
}

$Tmp = Join-Path ([IO.Path]::GetTempPath()) ("strata-net-" + [Guid]::NewGuid())
New-Item -ItemType Directory -Path $Tmp | Out-Null
try {
    Write-Host "Downloading strata-net.tar.gz ($(Get-Size "strata-net.tar.gz")) and SHA256.txt from $From ..."
    foreach ($Name in "SHA256.txt", "strata-net.tar.gz") {
        if ($From -match "^https?://") {
            & "$env:SystemRoot\System32\curl.exe" -fL --retry 3 -o (Join-Path $Tmp $Name) "$From/$Name"
            if ($LASTEXITCODE) { Stop-Install "could not download $From/$Name." }
        } else {
            Copy-Item -LiteralPath (Join-Path $From $Name) -Destination $Tmp
        }
    }
    $Archive = Join-Path $Tmp "strata-net.tar.gz"
    $Want = Get-Content -LiteralPath (Join-Path $Tmp "SHA256.txt") | ForEach-Object {
        if ($_ -match "^([0-9a-fA-F]{64}) [ *]strata-net\.tar\.gz\s*$") { $Matches[1].ToLower() }
    } | Select-Object -First 1
    if (-not $Want -or $Want -ne (Get-FileHash -Algorithm SHA256 -LiteralPath $Archive).Hash.ToLower()) {
        Stop-Install "strata-net.tar.gz does not match the release's SHA256.txt. Nothing was installed."
    }
    New-Item -ItemType Directory -Force -Path $Dir | Out-Null
    & "$env:SystemRoot\System32\tar.exe" -xzf $Archive -C $Dir --strip-components=1
    if ($LASTEXITCODE) { Stop-Install "could not unpack strata-net.tar.gz into $Dir." }
} finally {
    Remove-Item -Recurse -Force -LiteralPath $Tmp
}
$Version = (Get-Content -LiteralPath (Join-Path $Dir "LINK_VERSION") -TotalCount 1).Trim()
Write-Host "Strata-Net $Version is in $Dir (checked against SHA256.txt)."
if (-not $Line) {
    Write-Host "To join a pool: & `"$Command`" join strata-net:..."
    exit 0
}
& $Command join $Line @Rest
exit $LASTEXITCODE
