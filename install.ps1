# Installs the latest release of conversation-stenography on Windows. In PowerShell:
#
#   irm https://raw.githubusercontent.com/nethical6/conversation-steganography/main/install.ps1 | iex
#
# It goes to %LOCALAPPDATA%\Programs\conversation-stenography, which is added
# to your PATH.
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'  # the progress bar slows downloads down a lot
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $name = 'conversation-stenography'
    $base = $env:CONVERSATION_STENOGRAPHY_DOWNLOAD_URL
    if (-not $base) { $base = 'https://github.com/nethical6/conversation-steganography/releases/latest/download' }
    $arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { 'amd64' }
    $asset = "${name}_windows_$arch.exe"
    $dir = Join-Path $env:LOCALAPPDATA "Programs\$name"
    $target = Join-Path $dir "$name.exe"
    $download = Join-Path ([IO.Path]::GetTempPath()) ([IO.Path]::GetRandomFileName())
    $sums = "$download.sha256"

    try {
        Write-Host "Downloading $asset..."
        Invoke-WebRequest -UseBasicParsing -Uri "$base/$asset" -OutFile $download
        Invoke-WebRequest -UseBasicParsing -Uri "$base/checksums.txt" -OutFile $sums

        $expected = Get-Content $sums | ForEach-Object {
            $fields = $_ -split '\s+'
            if ($fields[1] -eq $asset) { $fields[0] }
        } | Select-Object -First 1
        $actual = (Get-FileHash -Algorithm SHA256 $download).Hash.ToLower()
        if (-not $expected -or $expected -ne $actual) {
            throw 'The download does not match its checksum, so it was not installed.'
        }

        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        Move-Item -Force $download $target
        Write-Host "Installed $target"
    } finally {
        Remove-Item -ErrorAction SilentlyContinue $download, $sums
    }

    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not (($userPath -split ';') -contains $dir)) {
        $newPath = if ($userPath) { "$($userPath.TrimEnd(';'));$dir" } else { $dir }
        [Environment]::SetEnvironmentVariable('Path', $newPath, 'User')
        $env:Path = "$env:Path;$dir"
        Write-Host "Added $dir to your PATH. Other open terminals need restarting to see it."
    }
    Write-Host ''
    Write-Host "Next, run: $name setup"
}
