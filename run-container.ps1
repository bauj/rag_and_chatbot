<#
.SYNOPSIS
    Build (if needed) and run the rag_and_chatbot interactive launcher in Podman or Docker on Windows.

.DESCRIPTION
    Windows PowerShell equivalent of run-container.sh (compatible with Windows PowerShell 5.1 and PowerShell 7+).
    Uses port publishing (-p <port>:<port>) for Docker Desktop / Podman Desktop on Windows.
    To reach an LLM server running on the Windows host (e.g. Ollama), use:
      - Docker Desktop: http://host.docker.internal:11434/v1
      - Podman Desktop: http://host.containers.internal:11434/v1

.EXAMPLE
    .\run-container.ps1

.EXAMPLE
    .\run-container.ps1 -Dbs shaper=C:\dbs\shaper, tc=C:\dbs\thermocalc -Docs shaper=C:\docs\shaper -HfCache C:\LLM_models

.EXAMPLE
    .\run-container.ps1 -Build -Port 7861 -Cert C:\certs\corp-ca.crt
#>

[CmdletBinding()]
param(
    [switch]$Build,
    [string]$Data = "",
    [string[]]$Docs = @(),
    [string[]]$Dbs = @(),
    [string]$HfCache = "",
    [string]$Cert = "",
    [int]$Port = 0,
    [string]$Image = "",
    [switch]$Help
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Show-Usage {
    @"
Usage: .\run-container.ps1 [options]

Build (if needed) and run the rag_and_chatbot interactive launcher in Podman or Docker on Windows.

Options:
  -Build                     Rebuild the container image before running
  -Data <dir>                Host data directory mounted at /data (default: .\data)
  -Docs <[name=]dir,...>     Host HTML docs directory (accepts a comma-separated list).
                             Single path mounts at /data/docs (default: <data>\docs).
                             Multiple paths or name=dir mount at /data/docs/<name>.
  -Dbs <[name=]dir,...>      Host ChromaDBs directory (accepts a comma-separated list).
                             Single path mounts at /data/dbs (default: <data>\dbs).
                             Multiple paths or name=dir mount at /data/dbs/<name>.
  -HfCache <dir>             Host Hugging Face cache mounted at /data/hf_cache
                             (default: `$env:HF_HOME or ~\.cache\huggingface)
  -Cert <file>               Optional CA bundle file for LLM/judge TLS (never used for HF downloads)
  -Port <port>               Gradio Web UI port (default: 7860)
  -Image <name>              Container image tag (default: rag-and-chatbot:latest)
  -Help                      Show this help message

Environment variables:
  CONTAINER_ENGINE           Force 'podman' or 'docker' (auto-detected by default)
  RAG_IMAGE_NAME             Default image tag if -Image is not passed
  GRADIO_SERVER_PORT         Default port if -Port is not passed
  HF_HOME                    Default Hugging Face cache if -HfCache is not passed
  LLM_BASE_URL               Forwarded to container if set
  LLM_API_KEY                Forwarded to container if set
  LLM_MODEL                  Forwarded to container if set

Note for local LLMs on the Windows host (e.g. Ollama):
  Docker Desktop: http://host.docker.internal:11434/v1
  Podman Desktop: http://host.containers.internal:11434/v1
"@
}

if ($Help) {
    Show-Usage
    exit 0
}

$ScriptDir = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Image)) {
    if (-not [string]::IsNullOrWhiteSpace($env:RAG_IMAGE_NAME)) {
        $Image = $env:RAG_IMAGE_NAME
    } else {
        $Image = "rag-and-chatbot:latest"
    }
}

if ([string]::IsNullOrWhiteSpace($Data)) {
    $Data = Join-Path $ScriptDir "data"
}

if ([string]::IsNullOrWhiteSpace($HfCache)) {
    if (-not [string]::IsNullOrWhiteSpace($env:HF_HOME)) {
        $HfCache = $env:HF_HOME
    } else {
        $HfCache = Join-Path $HOME ".cache\huggingface"
    }
}

if ($Port -le 0) {
    if (-not [string]::IsNullOrWhiteSpace($env:GRADIO_SERVER_PORT)) {
        $Port = [int]$env:GRADIO_SERVER_PORT
    } else {
        $Port = 7860
    }
}

function Ensure-AbsDir {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        New-Item -ItemType Directory -Force -Path $Path | Out-Null
    }
    return (Resolve-Path -LiteralPath $Path).Path
}

# Auto-detect container engine
if (-not [string]::IsNullOrWhiteSpace($env:CONTAINER_ENGINE)) {
    $Engine = $env:CONTAINER_ENGINE
} elseif (Get-Command podman -ErrorAction SilentlyContinue) {
    $Engine = "podman"
} elseif (Get-Command docker -ErrorAction SilentlyContinue) {
    $Engine = "docker"
} else {
    Write-Error "Error: neither 'podman' nor 'docker' was found in PATH."
    exit 1
}

$DataAbs = Ensure-AbsDir $Data
$HfCacheAbs = Ensure-AbsDir $HfCache

# Build image if missing or -Build requested
$NeedsBuild = [bool]$Build
if (-not $NeedsBuild) {
    $PrevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Engine image inspect $Image *> $null
        if ($LASTEXITCODE -ne 0) {
            $NeedsBuild = $true
        }
    } finally {
        $ErrorActionPreference = $PrevEap
    }
}

if ($NeedsBuild) {
    Write-Host "Building container image '$Image' with $Engine..."
    & $Engine build -t $Image $ScriptDir
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

$RunArgs = New-Object System.Collections.Generic.List[string]
$RunArgs.Add("run")
$RunArgs.Add("--rm")
$RunArgs.Add("-it")
$RunArgs.Add("-p")
$RunArgs.Add("${Port}:${Port}")
$RunArgs.Add("-e")
$RunArgs.Add("GRADIO_SERVER_PORT=$Port")
$RunArgs.Add("-v")
$RunArgs.Add("${DataAbs}:/data")
$RunArgs.Add("-v")
$RunArgs.Add("${HfCacheAbs}:/data/hf_cache")

function Add-MultiMounts {
    param(
        [Parameter(Mandatory = $true)][string]$FlagName,
        [Parameter(Mandatory = $true)][string]$ContainerRoot,
        [Parameter(Mandatory = $true)][string]$DefaultDir,
        [string[]]$Specs = @()
    )

    if (-not $Specs -or $Specs.Count -eq 0) {
        $HostAbs = Ensure-AbsDir $DefaultDir
        $RunArgs.Add("-v")
        $RunArgs.Add("${HostAbs}:${ContainerRoot}")
        return
    }

    if ($Specs.Count -eq 1 -and -not $Specs[0].Contains("=")) {
        $HostAbs = Ensure-AbsDir $Specs[0]
        $RunArgs.Add("-v")
        $RunArgs.Add("${HostAbs}:${ContainerRoot}")
        return
    }

    Ensure-AbsDir $DefaultDir | Out-Null
    $SeenNames = @{}
    foreach ($Spec in $Specs) {
        if ($Spec.Contains("=")) {
            $EqIdx = $Spec.IndexOf("=")
            $MountName = $Spec.Substring(0, $EqIdx)
            $RawDir = $Spec.Substring($EqIdx + 1)
        } else {
            $RawDir = $Spec
            $TmpAbs = Ensure-AbsDir $RawDir
            $MountName = Split-Path -Leaf $TmpAbs
        }

        if ([string]::IsNullOrWhiteSpace($MountName) -or $MountName -eq "." -or $MountName -eq ".." -or $MountName.Contains("/") -or $MountName.Contains("\")) {
            Write-Error "Error: invalid mount name '$MountName' for $FlagName ('$Spec')."
            exit 1
        }
        if ([string]::IsNullOrWhiteSpace($RawDir)) {
            Write-Error "Error: missing directory path for $FlagName ('$Spec')."
            exit 1
        }
        if ($SeenNames.ContainsKey($MountName)) {
            Write-Error "Error: duplicate mount name '$MountName' for $FlagName. Use '$FlagName <name>=<dir>' to disambiguate."
            exit 1
        }
        $SeenNames[$MountName] = $true

        $HostAbs = Ensure-AbsDir $RawDir
        $RunArgs.Add("-v")
        $RunArgs.Add("${HostAbs}:${ContainerRoot}/${MountName}")
    }
}

Add-MultiMounts -FlagName "-Docs" -ContainerRoot "/data/docs" -DefaultDir (Join-Path $DataAbs "docs") -Specs $Docs
Add-MultiMounts -FlagName "-Dbs" -ContainerRoot "/data/dbs" -DefaultDir (Join-Path $DataAbs "dbs") -Specs $Dbs

if (-not [string]::IsNullOrWhiteSpace($Cert)) {
    if (-not (Test-Path -LiteralPath $Cert -PathType Leaf)) {
        Write-Error "Error: SSL certificate file not found: $Cert"
        exit 1
    }
    $CertAbs = (Resolve-Path -LiteralPath $Cert).Path
    $RunArgs.Add("-v")
    $RunArgs.Add("${CertAbs}:/data/certs/llm.crt:ro")
    $RunArgs.Add("-e")
    $RunArgs.Add("LLM_SSL_CERT_FILE=/data/certs/llm.crt")
}

foreach ($VarName in @("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")) {
    $Val = [Environment]::GetEnvironmentVariable($VarName)
    if (-not [string]::IsNullOrWhiteSpace($Val)) {
        $RunArgs.Add("-e")
        $RunArgs.Add("${VarName}=${Val}")
    }
}

$RunArgs.Add($Image)

& $Engine @RunArgs
exit $LASTEXITCODE
