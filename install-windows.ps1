<#
.SYNOPSIS
Installs Janus on Windows from a downloaded copy of this repository, on a PC
that has nothing set up yet.

.DESCRIPTION
Installs the Microsoft C++ build tools (the linker Rust needs) and Rust
(through the official rustup) if they are missing, builds Janus, installs it
and checks it. Start it by double-clicking install-windows.cmd, which runs this
file without changing PowerShell's script policy. To run it from PowerShell:

    powershell -ExecutionPolicy Bypass -File install-windows.ps1

The build tools are a large download (several GB) and Windows asks for
administrator permission once to install them. Everything else needs none.
Janus is built for the fastest CPU tier this Windows PC supports. Move it
only to a PC that supports the same tier, or build it there.

.PARAMETER Prefix
Folder to install into. The default is %LOCALAPPDATA%\Programs\Janus.
Documents go under doc. For an older installation without install-manifest.txt,
choose a fresh prefix or move the old files yourself before installing here.

.PARAMETER Features
Comma-separated cnn, bt4 or gpu Cargo features. The optional GPU client
requires a separately built protocol-2 OpenCL helper.

.PARAMETER Uninstall
Remove a Janus this installer put under the prefix, instead of installing.

.PARAMETER Help
Show this help.

This file prints the same kind of text as install-linux.sh and install-macos.sh
(numbered steps, "doing", "ok", "note", "warn" and "error" lines, and a closing
SUCCESS or FAILED block). Keep the wording and the five step titles in step
with scripts/build/installer_common.sh. Keep this file ASCII-only: Windows
PowerShell 5.1 reads a file without a byte-order mark as ANSI.
#>
[CmdletBinding()]
param(
    [string]$Prefix = '',
    [string]$Features = '',
    [switch]$Uninstall,
    [switch]$Help
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
# Windows PowerShell 5.1 downloads very slowly while it draws a progress bar.
$ProgressPreference = 'SilentlyContinue'

$script:TotalSteps = 5
$script:Step = 0
$script:StepTitle = ''
$script:ErrorShown = $false
$script:ExitCode = 1
$script:InstalledAt = ''
$script:Started = Get-Date
$script:WorkDir = ''
$script:StopMarker = 'JANUS_INSTALLER_STOP'

# What to type to run this installer again, and to undo it, in the messages.
$script:RerunCommand = 'install-windows.cmd'
foreach ($key in $PSBoundParameters.Keys) {
    $value = $PSBoundParameters[$key]
    if ($value -is [System.Management.Automation.SwitchParameter]) {
        if ($value.IsPresent) { $script:RerunCommand += " -$key" }
    } else {
        $script:RerunCommand += " -$key `"$value`""
    }
}
$script:UninstallCommand = 'install-windows.cmd -Uninstall'
if ($Prefix) { $script:UninstallCommand += " -Prefix `"$Prefix`"" }

function Get-Elapsed {
    $total = [int]((Get-Date) - $script:Started).TotalSeconds
    if ($total -ge 60) { return ('{0}m {1:00}s' -f [int][math]::Floor($total / 60), ($total % 60)) }
    return ('{0}s' -f $total)
}
function Write-Step([string]$Title) {
    $script:Step++
    $script:StepTitle = $Title
    Write-Host ''
    Write-Host ('[{0}/{1}] {2}' -f $script:Step, $script:TotalSteps, $Title)
}
function Write-Doing([string]$Text) { Write-Host "      doing: $Text" }
function Write-Ok([string]$Text) { Write-Host "      ok:    $Text" }
function Write-Note([string]$Text) { Write-Host "      note:  $Text" }
function Write-Warn([string]$Text) { Write-Host "      warn:  $Text" }

# Fail CODE MESSAGE [HINT...]: report why the installer stopped, with what the
# user can do about it. The handler at the bottom prints the FAILED block.
function Fail([int]$Code, [string]$Message, [string[]]$Hints = @()) {
    Write-Host "      error: $Message"
    foreach ($hint in $Hints) { Write-Host "      hint:  $hint" }
    $script:ErrorShown = $true
    $script:ExitCode = $Code
    throw $script:StopMarker
}

# Runs a program, showing its output; returns its exit code.
function Invoke-Tool([string]$Path, [string[]]$Arguments = @()) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Path @Arguments | Out-Host
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
}

# Runs a program and returns its exit code and text output (errors discarded).
function Get-ToolOutput([string]$Path, [string[]]$Arguments = @()) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $output = & $Path @Arguments 2>$null
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    return [pscustomobject]@{ Code = $code; Text = (($output | Out-String).Trim()) }
}

# Build a portable probe before Cargo sees the selected tier's flags. Keep the
# profile flags in step with scripts/backend_tier.sh.
function Get-JanusBuildProfile([string]$Rustc, [string]$SourceRoot, [string]$WorkDir) {
    $source = Join-Path $SourceRoot 'crates/janus-uci/src/windows_cpu_tier.rs'
    $probe = Join-Path $WorkDir 'janus-cpu-tier.exe'
    $code = Invoke-Tool $Rustc @('--edition=2021', '-C', 'target-cpu=x86-64', '-o', $probe, $source)
    $tier = ''
    if ($code -eq 0) {
        $result = Get-ToolOutput $probe
        if ($result.Code -eq 0) { $tier = $result.Text }
    }
    switch -CaseSensitive ($tier) {
        'avx512' {
            return @{ Tier = $tier; Backend = 'avx512-vnni'
                RustFlags = '-C target-cpu=x86-64-v4 -C target-feature=+avx512vnni,+popcnt' }
        }
        'avx512-novnni' {
            return @{ Tier = $tier; Backend = 'avx512'
                RustFlags = '-C target-cpu=x86-64-v4 -C target-feature=+popcnt' }
        }
        'avx2' {
            return @{ Tier = $tier; Backend = 'avx2'
                RustFlags = '-C target-cpu=x86-64-v3 -C target-feature=+popcnt' }
        }
        'none' { Fail 2 'this PC lacks the POPCNT instruction that Janus requires.' }
        'scalar' { }
        default { Write-Warn 'could not detect CPU tier; using the portable scalar build.' }
    }
    return @{ Tier = 'scalar'; Backend = 'scalar'; RustFlags = '-C target-feature=+popcnt' }
}

# Downloads over HTTPS to a file, so a failed transfer is never executed.
function Save-Download([string]$Url, [string]$Path) {
    [Net.ServicePointManager]::SecurityProtocol =
        [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $Url -OutFile $Path -UseBasicParsing
}

# Windows must trust the downloaded bootstrapper and identify Microsoft as
# its publisher before the installer asks for administrator permission.
function Invoke-BuildToolInstaller([string]$Path) {
    try {
        $signature = Get-AuthenticodeSignature -LiteralPath $Path -ErrorAction Stop
    } catch {
        Fail 1 "could not verify the build tools installer signature ($($_.Exception.Message))."
    }
    if ($null -eq $signature -or $signature.Status -ne 'Valid' -or
        $null -eq $signature.SignerCertificate -or
        $signature.SignerCertificate.GetNameInfo(
            [System.Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false
        ) -ne 'Microsoft Corporation') {
        Fail 1 'the build tools installer lacks a valid Microsoft Authenticode signature.' `
            @('Download the build tools from Microsoft or retry from a trusted network.')
    }
    Write-Ok 'Microsoft Authenticode signature verified'
    Write-Doing 'installing the C++ build tools (several GB; usually 10 to 30 minutes)'
    Write-Note 'Windows will ask for administrator permission: choose Yes, and leave the installer window open'
    $installerArguments = @('--passive', '--wait', '--norestart', '--nocache',
        '--add', 'Microsoft.VisualStudio.Workload.VCTools', '--includeRecommended')
    try {
        return Start-Process -FilePath $Path -ArgumentList $installerArguments -Verb RunAs -Wait -PassThru
    } catch {
        Fail 1 "the build tools installer did not start ($($_.Exception.Message))." `
            @('Administrator permission is needed once to install the build tools. Run the same command again and choose Yes when Windows asks.')
    }
}

# Drain output while waiting for the engine. Both the process and its output
# must complete within the same deadline.
function Invoke-EngineCheck([string]$Path, [switch]$Version) {
    $process = [System.Diagnostics.Process]::new()
    $process.StartInfo.FileName = Convert-Path -LiteralPath $Path
    $process.StartInfo.WorkingDirectory = $PWD.ProviderPath
    $process.StartInfo.UseShellExecute = $false
    $process.StartInfo.RedirectStandardInput = $true
    $process.StartInfo.RedirectStandardOutput = $true
    $process.StartInfo.RedirectStandardError = $true
    if ($Version) {
        $label = '--version'
        $process.StartInfo.Arguments = '--version'
    } else {
        $label = 'UCI handshake'
    }
    $started = $false
    try {
        $clock = [System.Diagnostics.Stopwatch]::StartNew()
        $started = $process.Start()
        $output = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        if (-not $Version) { $process.StandardInput.WriteLine("uci`nisready`nquit") }
        $process.StandardInput.Close()
        $exited = $process.WaitForExit([Math]::Max(0, 10000 - [int]$clock.ElapsedMilliseconds))
        if (-not $exited -or -not [System.Threading.Tasks.Task]::WaitAll(
            [System.Threading.Tasks.Task[]]@($output, $stderr),
            [Math]::Max(0, 10000 - [int]$clock.ElapsedMilliseconds)
        )) {
            Fail 1 "the installed engine $label timed out after 10 seconds."
        }
        if ($process.ExitCode -ne 0) {
            Fail 1 "the installed engine $label failed (exit status $($process.ExitCode))."
        }
        $output.Result.Trim() -split "`r?`n"
    } finally {
        try {
            if ($started -and -not $process.HasExited) {
                try { $process.Kill() } catch { if (-not $process.HasExited) { throw } }
                $null = $process.WaitForExit(1000)
            }
        } finally {
            $process.Dispose()
        }
    }
}

function Get-FreeMegabytes([string]$Path) {
    $letter = [System.IO.Path]::GetPathRoot($Path).Substring(0, 1)
    $drive = Get-PSDrive -Name $letter -ErrorAction SilentlyContinue
    if ($drive -and $null -ne $drive.Free) { return [int]($drive.Free / 1MB) }
    return $null
}

# The first Visual Studio or Build Tools install that has the x64 C++ tools.
function Find-BuildTools {
    $programFiles = ${env:ProgramFiles(x86)}
    if (-not $programFiles) { return $null }
    $vswhere = Join-Path $programFiles 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { return $null }
    $found = Get-ToolOutput $vswhere @('-products', '*', '-latest', '-requires',
        'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property', 'installationPath')
    if ($found.Code -eq 0 -and $found.Text) { return (($found.Text -split "`r?`n")[0]) }
    return $null
}

# True when a Windows SDK with the x64 libraries Rust links against is present.
function Test-WindowsSdk {
    $programFiles = ${env:ProgramFiles(x86)}
    if (-not $programFiles) { return $false }
    $libraries = Join-Path $programFiles 'Windows Kits\10\Lib'
    if (-not (Test-Path -LiteralPath $libraries)) { return $false }
    foreach ($version in (Get-ChildItem -LiteralPath $libraries -Directory -ErrorAction SilentlyContinue)) {
        if (Test-Path -LiteralPath (Join-Path $version.FullName 'um\x64\kernel32.lib')) { return $true }
    }
    return $false
}

function Show-Usage {
    Write-Host 'Usage: install-windows.cmd [-Prefix PATH]'
    Write-Host '       install-windows.cmd -Uninstall [-Prefix PATH]'
    Write-Host ''
    Write-Host 'Install Janus on this Windows PC, getting whatever is missing first: the'
    Write-Host 'Microsoft C++ build tools (a large download; Windows asks for administrator'
    Write-Host 'permission once) and Rust (through the official rustup, into'
    Write-Host '%USERPROFILE%\.cargo). It then builds Janus and installs it to'
    Write-Host '%LOCALAPPDATA%\Programs\Janus\janus.exe. Nothing needs installing first,'
    Write-Host 'and it is safe to run again.'
    Write-Host ''
    Write-Host 'Options:'
    Write-Host '  -Prefix PATH   Install into PATH instead'
    Write-Host '  -Features LIST Enable comma-separated cnn, bt4, gpu features'
    Write-Host '  -Uninstall     Remove a Janus this installer put under the prefix'
    Write-Host '  -Help          Show this help'
}

# Only these prefix-relative file names can appear in a Janus manifest.
function Get-JanusFileNames {
    @('janus.exe', 'doc\LICENSE.txt', 'doc\README.md', 'doc\ACKNOWLEDGEMENTS.md')
}

# A link or junction in the install layout could redirect an operation outside
# the selected folder. Missing files are normal after an interrupted uninstall.
function Get-JanusPathItem([string]$Path, [switch]$Directory) {
    try { $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop }
    catch [System.Management.Automation.ItemNotFoundException] { return }
    if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or
        ($item.PSIsContainer -ne $Directory.IsPresent)) {
        throw "Unexpected file type at $Path."
    }
    return $item
}

function Read-JanusManifest([string]$Path) {
    $file = Get-JanusPathItem $Path
    if (-not $file) { return }
    if ($file.Length -gt 512) { throw "Invalid Janus manifest at $Path." }
    $lines = [IO.File]::ReadAllLines($Path)
    if ($lines.Count -lt 2 -or $lines[0] -cne 'Janus Windows install manifest v1') {
        throw "Invalid Janus manifest at $Path."
    }
    $allowed = Get-JanusFileNames
    $owned = @()
    foreach ($name in $lines[1..($lines.Count - 1)]) {
        if ($allowed -cnotcontains $name -or $owned -ccontains $name) {
            throw "Invalid file entry in Janus manifest at $Path."
        }
        $owned += $name
    }
    if ($owned -cnotcontains 'janus.exe') { throw "Missing engine entry in Janus manifest at $Path." }
    return $owned
}

# Serialize installers using this prefix. CreateNew preserves a foreign file
# of the same name, and the OS releases the lock even if the process exits.
function Enter-JanusInstallLock([string]$Prefix) {
    return [IO.FileStream]::new((Join-Path $Prefix '.janus-install.lock'),
        [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None, 1,
        [IO.FileOptions]::DeleteOnClose)
}

function Install-JanusFiles([string]$Prefix, [string]$Built, [string]$JanusDir) {
    $Prefix = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Prefix)
    $null = Get-JanusPathItem $Prefix -Directory
    $null = [IO.Directory]::CreateDirectory($Prefix)
    $lock = Enter-JanusInstallLock $Prefix
    try {
        $manifest = Join-Path $Prefix 'install-manifest.txt'
        $previous = @(Read-JanusManifest $manifest)
        $doc = Join-Path $Prefix 'doc'
        $null = Get-JanusPathItem $doc -Directory
        $sources = [ordered]@{}
        foreach ($name in Get-JanusFileNames) {
            $source = $Built
            if ($name -ne 'janus.exe') {
                $source = Join-Path $JanusDir (Split-Path -Leaf $name)
                if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { continue }
            }
            $destination = Join-Path $Prefix $name
            if ((Get-JanusPathItem $destination) -and $previous -cnotcontains $name) {
                throw "File already exists outside the Janus manifest: $destination. Choose a fresh -Prefix."
            }
            $sources[$name] = $source
        }
        # Stage complete files before claiming them. Preserve ownership of
        # documents from an earlier install when this checkout omits them.
        $owned = @($sources.Keys)
        foreach ($name in $previous) {
            if ($owned -cnotcontains $name -and (Get-JanusPathItem (Join-Path $Prefix $name))) {
                $owned += $name
            }
        }
        $stage = Join-Path $Prefix ('janus-install-' + [guid]::NewGuid().ToString('N'))
        $null = New-Item -ItemType Directory -Path $stage
        try {
            foreach ($name in $sources.Keys) {
                [IO.File]::Copy($sources[$name], (Join-Path $stage (Split-Path -Leaf $name)))
            }
            if ($sources.Count -gt 1) { $null = [IO.Directory]::CreateDirectory($doc) }
            $record = Join-Path $stage 'install-manifest.txt'
            [IO.File]::WriteAllLines($record, [string[]](@('Janus Windows install manifest v1') + $owned))
            # Publish the manifest first. After interruption, uninstall and
            # reinstall can both recover any subset of the staged files.
            if ($previous.Count) { [IO.File]::Replace($record, $manifest, [NullString]::Value) }
            else { [IO.File]::Move($record, $manifest) }
            foreach ($name in $sources.Keys) {
                $file = Join-Path $stage (Split-Path -Leaf $name)
                $destination = Join-Path $Prefix $name
                if ($previous -ccontains $name -and [IO.File]::Exists($destination)) {
                    [IO.File]::Replace($file, $destination, [NullString]::Value)
                } else { [IO.File]::Move($file, $destination) }
            }
        } finally { Remove-Item -LiteralPath $stage -Force -Recurse }
    } finally { $lock.Dispose() }
}

function Uninstall-JanusFiles([string]$Prefix) {
    $Prefix = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Prefix)
    if (-not (Get-JanusPathItem $Prefix -Directory)) { throw "No Janus install manifest in $Prefix." }
    $lock = Enter-JanusInstallLock $Prefix
    try {
        $manifest = Join-Path $Prefix 'install-manifest.txt'
        $owned = @(Read-JanusManifest $manifest)
        if (-not $owned.Count) { throw "No Janus install manifest in $Prefix." }
        if ($owned.Count -gt 1) { $null = Get-JanusPathItem (Join-Path $Prefix 'doc') -Directory }
        foreach ($name in $owned) { $null = Get-JanusPathItem (Join-Path $Prefix $name) }
        foreach ($name in $owned) { [IO.File]::Delete((Join-Path $Prefix $name)) }
        [IO.File]::Delete($manifest)
    } finally { $lock.Dispose() }
}

try {
    if ($Help) { Show-Usage; exit 0 }
    if ($Features -and $Features -cnotmatch '^(cnn|bt4|gpu)(,(cnn|bt4|gpu))*$') {
        Fail 2 '-Features expects a comma-separated list of cnn, bt4, gpu.'
    }

    $JanusDir = $PSScriptRoot
    foreach ($needed in @('rust-toolchain.toml', 'Cargo.toml', 'LICENSE.txt')) {
        if (-not $JanusDir -or -not (Test-Path -LiteralPath (Join-Path $JanusDir $needed))) {
            Write-Host "install-windows.ps1: $needed is missing next to this script."
            Write-Host 'Download all of Janus from https://github.com/LenniAConrad/janus (Code, then Download ZIP),'
            Write-Host 'extract it (right-click, Extract All), and run install-windows.cmd from inside the extracted folder.'
            $script:ErrorShown = $true
            $script:ExitCode = 2
            $script:Step = -1
            throw $script:StopMarker
        }
    }
    $pinMatch = [regex]::Match((Get-Content -LiteralPath (Join-Path $JanusDir 'rust-toolchain.toml') -Raw),
        '(?m)^channel\s*=\s*"(\d+\.\d+\.\d+)"\s*$')
    if (-not $pinMatch.Success) {
        Write-Host 'install-windows.ps1: rust-toolchain.toml does not pin one exact Rust version.'
        $script:ErrorShown = $true
        $script:ExitCode = 2
        $script:Step = -1
        throw $script:StopMarker
    }
    $Pin = $pinMatch.Groups[1].Value
    $HostTriple = 'x86_64-pc-windows-msvc'

    if ($Uninstall) {
        $script:TotalSteps = 1
        Write-Host 'Janus uninstaller for Windows'
        Write-Step 'Remove Janus'
        if ([Environment]::OSVersion.Platform -ne 'Win32NT') {
            Fail 2 "this installer is for Windows; this computer is not running Windows." `
                @('On a Mac run: bash install-macos.sh', 'On Linux run: bash install-linux.sh')
        }
        if (-not $Prefix) { $Prefix = Join-Path $env:LOCALAPPDATA 'Programs\Janus' }
        Write-Doing "removing what the installer put in $Prefix"
        try { Uninstall-JanusFiles $Prefix } catch {
            Fail 1 $_.Exception.Message @('Check the install prefix and close any program using Janus.')
        }
        Write-Ok 'removed'
        Write-Host ''
        Write-Host "SUCCESS: Janus was removed from $Prefix."
        Write-Host '  Your chess programs may still list it; remove it there too.'
        Write-Host '  The C++ build tools and Rust that the installer added are left in place.'
        Write-Host ("  Finished in {0}." -f (Get-Elapsed))
        exit 0
    }

    Write-Host 'Janus installer for Windows'
    Write-Host "This will check this PC, install the C++ build tools and Rust $Pin if they are"
    Write-Host 'missing, build Janus, and install it. Nothing needs installing first.'

    # ------------------------------------------------------------ 1. computer
    Write-Step 'Check this computer'
    if ([Environment]::OSVersion.Platform -ne 'Win32NT') {
        Fail 2 "this installer is for Windows; this computer is not running Windows." `
            @('On a Mac run: bash install-macos.sh', 'On Linux run: bash install-linux.sh')
    }
    $windows = [Environment]::OSVersion.Version
    if ($windows.Major -lt 10) {
        Fail 2 "Windows 10 or newer is needed; this PC runs Windows $windows." `
            @('Update Windows, then run the same command again.')
    }
    $architecture = $env:PROCESSOR_ARCHITEW6432
    if (-not $architecture) { $architecture = $env:PROCESSOR_ARCHITECTURE }
    if ($architecture -ne 'AMD64') {
        Fail 2 "unsupported processor: $architecture." `
            @('This installer builds Janus for 64-bit Intel and AMD (x64) Windows.')
    }
    if ($PSVersionTable.PSVersion.Major -lt 5) {
        Fail 2 "Windows PowerShell 5 or newer is needed; this is version $($PSVersionTable.PSVersion)." `
            @('Update Windows PowerShell, then run the same command again.')
    }
    if (-not $Prefix) { $Prefix = Join-Path $env:LOCALAPPDATA 'Programs\Janus' }
    Write-Ok "Windows $windows, $architecture (build target $HostTriple)"
    $free = Get-FreeMegabytes $env:USERPROFILE
    if ($null -ne $free) {
        if ($free -lt 2048) {
            Fail 2 "only $free MB are free where Rust is installed ($env:USERPROFILE); about 2048 MB are needed." `
                @('Free some disk space, then run the same command again.')
        }
        Write-Ok "free disk space: $free MB"
    }
    $script:WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) ('janus-install-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory -Force -Path $script:WorkDir | Out-Null

    # --------------------------------------------------------------- 2. tools
    Write-Step 'Install build tools'
    $buildTools = Find-BuildTools
    $hasSdk = Test-WindowsSdk
    if ($buildTools -and $hasSdk) {
        Write-Ok "Microsoft C++ build tools are installed: $buildTools"
    } elseif ($buildTools) {
        Fail 1 "the C++ build tools are installed ($buildTools) but no Windows SDK was found." `
            @('Open Visual Studio Installer, choose Modify, tick "Desktop development with C++" (it includes the Windows SDK), then run the same command again.')
    } else {
        Write-Note 'the Microsoft C++ build tools (the linker Rust needs) are not installed'
        $systemFree = Get-FreeMegabytes $env:SystemDrive
        if ($null -ne $systemFree -and $systemFree -lt 10240) {
            Fail 2 "only $systemFree MB are free on $env:SystemDrive; about 10240 MB are needed for the build tools." `
                @('Free some disk space, then run the same command again.')
        }
        $bootstrapper = Join-Path $script:WorkDir 'vs_BuildTools.exe'
        Write-Doing 'downloading the Visual Studio Build Tools installer from https://aka.ms/vs/17/release/vs_BuildTools.exe'
        try { Save-Download 'https://aka.ms/vs/17/release/vs_BuildTools.exe' $bootstrapper } catch {
            Fail 1 "could not download the build tools installer ($($_.Exception.Message))." `
                @('Check your internet connection (and any proxy or firewall), then run the same command again.')
        }
        $process = Invoke-BuildToolInstaller $bootstrapper
        $installerCode = $process.ExitCode
        if ($installerCode -eq 3010) {
            Write-Warn 'Windows asks for a restart to finish the build tools; continuing. If the build below fails, restart Windows and run the same command again.'
        } elseif ($installerCode -eq 1602) {
            Fail 1 'the build tools installation was cancelled.' @('Run the same command again to retry.')
        } elseif ($installerCode -eq 1618) {
            Fail 1 'another installation is already running on this PC.' `
                @('Wait for it to finish (or restart Windows), then run the same command again.')
        } elseif ($installerCode -ne 0) {
            Fail 1 "the build tools installer stopped with exit code $installerCode." `
                @('Its log files are in your TEMP folder (names start with dd_). Fix the problem, then run the same command again.')
        }
        $buildTools = Find-BuildTools
        if (-not $buildTools -or -not (Test-WindowsSdk)) {
            Fail 1 'the build tools installer finished but the C++ tools or Windows SDK are still not found.' `
                @('Restart Windows and run the same command again. If it repeats, install "Desktop development with C++" from Visual Studio Installer.')
        }
        Write-Ok "Microsoft C++ build tools installed: $buildTools"
    }

    # ----------------------------------------------------------------- 3. rust
    Write-Step "Install Rust $Pin"
    $toolchain = "$Pin-$HostTriple"
    $cargoHome = $env:CARGO_HOME
    if (-not $cargoHome) { $cargoHome = Join-Path $env:USERPROFILE '.cargo' }
    $env:CARGO_HOME = $cargoHome
    $env:PATH = (Join-Path $cargoHome 'bin') + ';' + $env:PATH
    $rustup = Get-Command rustup.exe -ErrorAction SilentlyContinue
    if ($rustup) {
        $rustupPath = $rustup.Source
        Write-Ok "rustup is already installed: $rustupPath"
    } else {
        $initPath = Join-Path $script:WorkDir 'rustup-init.exe'
        Write-Doing "downloading the official Rust installer (rustup) for $HostTriple"
        try { Save-Download "https://static.rust-lang.org/rustup/dist/$HostTriple/rustup-init.exe" $initPath } catch {
            Fail 1 "could not download rustup ($($_.Exception.Message))." `
                @('Check your internet connection (and any proxy or firewall), then run the same command again.')
        }
        Write-Doing "installing rustup into $cargoHome (your PATH is not changed)"
        $code = Invoke-Tool $initPath @('-y', '--no-modify-path', '--profile', 'minimal',
            '--default-toolchain', 'none', '--default-host', $HostTriple)
        if ($code -ne 0) {
            Fail 1 "the rustup installer failed with exit code $code; its messages are above." `
                @('Run the same command again; it is safe to repeat.')
        }
        $rustupPath = Join-Path $cargoHome 'bin\rustup.exe'
        if (-not (Test-Path -LiteralPath $rustupPath)) {
            Fail 1 "rustup installed but is not usable ($rustupPath is missing)."
        }
    }
    # Installing an already complete pin still syncs the download service, so
    # ask local component metadata first: a repeat run then works offline.
    $installed = Get-ToolOutput $rustupPath @('component', 'list', '--installed', '--toolchain', $toolchain)
    $installedLines = @($installed.Text -split "`r?`n")
    $needInstall = $false
    foreach ($component in @('cargo', 'rustc', 'rust-std')) {
        if ($installedLines -notcontains "$component-$HostTriple") { $needInstall = $true }
    }
    if ($needInstall) {
        Write-Doing "installing Rust $Pin for $HostTriple (a download of a few hundred MB)"
        $code = Invoke-Tool $rustupPath @('toolchain', 'install', $toolchain, '--profile', 'minimal', '--no-self-update')
        if ($code -ne 0) {
            Fail 1 "could not install Rust $Pin (exit code $code)." `
                @('Check your internet connection (static.rust-lang.org must be reachable), then run the same command again.')
        }
    } else {
        Write-Ok "Rust $Pin for $HostTriple is already installed; nothing to download"
    }
    $cargo = (Get-ToolOutput $rustupPath @('which', '--toolchain', $toolchain, 'cargo')).Text
    $rustc = (Get-ToolOutput $rustupPath @('which', '--toolchain', $toolchain, 'rustc')).Text
    if (-not $cargo -or -not $rustc -or -not (Test-Path -LiteralPath $cargo) -or -not (Test-Path -LiteralPath $rustc)) {
        Fail 1 "the Rust $Pin toolchain is missing cargo or rustc."
    }
    $rustcVersion = (Get-ToolOutput $rustc @('--version')).Text
    if (-not $rustcVersion.StartsWith("rustc $Pin ")) {
        Fail 1 "rustc reports '$rustcVersion', not version $Pin, which this checkout pins."
    }
    $rustcHost = ((Get-ToolOutput $rustc @('-vV')).Text -split "`r?`n" | Where-Object { $_ -like 'host: *' } | Select-Object -First 1)
    if (-not $rustcHost -or $rustcHost.Substring(6).Trim() -ne $HostTriple) {
        Fail 1 "rustc does not build for $HostTriple, this PC's native target."
    }
    Write-Ok "Rust $Pin ready: $cargo"

    # ---------------------------------------------------------------- 4. build
    Write-Step 'Build and install Janus'
    $env:PATH = (Split-Path -Parent $cargo) + ';' + $env:PATH
    # Cargo's compiler override must name the binary verified above.
    $env:RUSTC = $rustc
    # An inherited override would silently replace the pin or the configured flags.
    foreach ($name in @('RUSTUP_TOOLCHAIN', 'CARGO_BUILD_TARGET', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTFLAGS')) {
        Remove-Item -LiteralPath "Env:$name" -ErrorAction SilentlyContinue
    }
    $buildProfile = Get-JanusBuildProfile $rustc $JanusDir $script:WorkDir
    $env:RUSTFLAGS = $buildProfile.RustFlags
    Write-Ok "CPU build tier: $($buildProfile.Tier)"
    if (-not $env:CARGO_BUILD_JOBS) { $env:CARGO_BUILD_JOBS = '4' }
    Write-Doing 'building the optimised engine (usually 1 to 5 minutes)'
    Push-Location -LiteralPath $JanusDir
    try {
        # Cargo resolves a relative target folder against the folder it runs in,
        # this checkout, but the check below runs back in the caller's folder.
        # Resolve it here, once, and give Cargo the same absolute path.
        if ($env:CARGO_TARGET_DIR) {
            $env:CARGO_TARGET_DIR =
                $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($env:CARGO_TARGET_DIR)
        }
        $buildArgs = @('build', '--release', '--locked', '--offline', '-p', 'janus-uci')
        if ($Features) { $buildArgs += @('--features', $Features) }
        $code = Invoke-Tool $cargo $buildArgs
    } finally {
        Pop-Location
    }
    if ($code -ne 0) {
        Fail 1 "the build did not finish (exit code $code); its messages are above." `
            @('Run the same command again; if it fails the same way, report it at https://github.com/LenniAConrad/janus/issues with those messages.')
    }
    $targetDir = $env:CARGO_TARGET_DIR
    if (-not $targetDir) { $targetDir = Join-Path $JanusDir 'target' }
    $built = Join-Path $targetDir 'release\janus.exe'
    if (-not (Test-Path -LiteralPath $built)) { Fail 1 "the build finished but $built does not exist." }
    $engine = Join-Path $Prefix 'janus.exe'
    try {
        Install-JanusFiles $Prefix $built $JanusDir
    } catch {
        Fail 1 "could not copy the engine to $Prefix ($($_.Exception.Message))." `
            @('Close any chess program that is using Janus, then run the same command again.')
    }
    Write-Ok "installed $engine"
    $script:InstalledAt = $engine

    # ---------------------------------------------------------------- 5. verify
    Write-Step 'Check the installed engine'
    $version = @(Invoke-EngineCheck $engine -Version | ForEach-Object { $_.Trim() })
    foreach ($line in $version) { Write-Note $line }
    if ($version -cnotcontains "NNUE backend: $($buildProfile.Backend)") {
        Fail 1 "the installed engine did not report the expected NNUE backend ($($buildProfile.Backend))."
    }
    $handshake = @(Invoke-EngineCheck $engine | ForEach-Object { $_.Trim() })
    if ($handshake -notcontains 'uciok') { Fail 1 "the installed engine did not answer 'uciok' to 'uci'." }
    if ($handshake -notcontains 'readyok') { Fail 1 "the installed engine did not answer 'readyok' to 'isready'." }
    Write-Ok 'the engine answered the UCI handshake (uciok and readyok)'

    Write-Host ''
    Write-Host 'SUCCESS: Janus is installed and passed its self-check.'
    Write-Host "  Engine file:  $engine"
    Write-Host '  Next:         add that file as a UCI engine in your chess program.'
    Write-Host "  Try it now:   $engine   (type uci, then quit)"
    Write-Host '  Terminal:     to type just "janus", add this folder to your PATH:'
    Write-Host "                $Prefix"
    Write-Host "  Uninstall:    $script:UninstallCommand"
    Write-Host ("  Finished in {0}." -f (Get-Elapsed))
    exit 0
} catch {
    if ($_.Exception.Message -ne $script:StopMarker) {
        Write-Host "      error: this step stopped unexpectedly: $($_.Exception.Message)"
        $script:ErrorShown = $true
        $script:ExitCode = 1
    }
    Write-Host ''
    if ($Uninstall) {
        Write-Host "FAILED: Janus uninstall did not finish."
    } elseif ($script:InstalledAt) {
        Write-Host "FAILED: Janus was copied to $($script:InstalledAt) but did not pass its self-check."
    } else {
        Write-Host 'FAILED: Janus was NOT installed.'
    }
    if ($script:Step -gt 0) {
        Write-Host ("  It stopped at step {0} of {1}: {2}." -f $script:Step, $script:TotalSteps, $script:StepTitle)
    }
    Write-Host '  Nothing that was already set up is undone, so after fixing the problem above'
    Write-Host '  you can run the same command again and it continues from there:'
    Write-Host "    $script:RerunCommand"
    Write-Host ("  Time spent: {0}." -f (Get-Elapsed))
    exit $script:ExitCode
} finally {
    if ($script:WorkDir -and (Test-Path -LiteralPath $script:WorkDir)) {
        Remove-Item -LiteralPath $script:WorkDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
