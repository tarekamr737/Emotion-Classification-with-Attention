<#
.SYNOPSIS
Downloads the D:-resident GloVe 6B archive and extracts only the 100-dimensional vectors.

.DESCRIPTION
The custom LSTM, GRU, and BiLSTM-attention models accept a local GloVe/FastText text-vector
file. This helper keeps the Stanford download and extracted vector file beneath the project
workspace. It intentionally retains the archive for repeatable recovery; use -RemoveArchive
only after checking that glove.6B.100d.txt is intact.
#>

[CmdletBinding()]
param(
    [string]$Destination,
    [switch]$RemoveArchive
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($Destination)) {
    $Destination = Join-Path (Split-Path -Parent $PSCommandPath) "..\data\embeddings"
}
$resolvedDestination = [System.IO.Path]::GetFullPath($Destination)
$archivePath = Join-Path $resolvedDestination "glove.6B.zip"
$vectorPath = Join-Path $resolvedDestination "glove.6B.100d.txt"
$sourceUri = "https://nlp.stanford.edu/data/glove.6B.zip"

New-Item -ItemType Directory -Force -Path $resolvedDestination | Out-Null

if (-not (Test-Path -LiteralPath $vectorPath)) {
    if (-not (Test-Path -LiteralPath $archivePath)) {
        Write-Host "Downloading GloVe 6B to $archivePath"
        Invoke-WebRequest -Uri $sourceUri -OutFile $archivePath
    }

    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [System.IO.Compression.ZipFile]::OpenRead($archivePath)
    try {
        $entry = $archive.Entries | Where-Object { $_.FullName -eq "glove.6B.100d.txt" }
        if ($null -eq $entry) {
            throw "The downloaded archive does not contain glove.6B.100d.txt."
        }
        Write-Host "Extracting $($entry.FullName) to $vectorPath"
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $vectorPath, $true)
    }
    finally {
        $archive.Dispose()
    }
}

if ($RemoveArchive) {
    Remove-Item -LiteralPath $archivePath -Force
}

Get-Item -LiteralPath $vectorPath | Select-Object FullName, Length, LastWriteTime
