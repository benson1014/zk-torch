param(
  [string]$ConfigPath = "config.yaml",
  [string]$LogPath = "zk_torch_full_run.log",
  [string]$TracePath = "mira_trace.log",
  [string]$Toolchain = "+nightly-2025-12-01"
)

$ErrorActionPreference = "Stop"

function Add-LogLine {
  param([string]$Line)

  # Match Windows PowerShell's default text redirection encoding so the
  # existing log remains readable when appending.
  $stream = [System.IO.File]::Open(
    $LogPath,
    [System.IO.FileMode]::Append,
    [System.IO.FileAccess]::Write,
    [System.IO.FileShare]::ReadWrite
  )
  try {
    $writer = [System.IO.StreamWriter]::new($stream, [System.Text.Encoding]::Unicode)
    try {
      $writer.WriteLine($Line)
    } finally {
      $writer.Dispose()
    }
  } finally {
    $stream.Dispose()
  }
}

function Write-LogLine {
  param([string]$Line)
  Write-Host $Line
  Add-LogLine $Line
}

function Join-ProcessArguments {
  param([string[]]$Arguments)

  ($Arguments | ForEach-Object {
    if ($_ -match '[\s"]') {
      '"' + ($_ -replace '"', '\"') + '"'
    } else {
      $_
    }
  }) -join " "
}

function Invoke-LoggedProcess {
  param(
    [string]$FileName,
    [string[]]$Arguments
  )

  $cmdLine = "$FileName $(Join-ProcessArguments $Arguments) 2>&1"
  cmd.exe /d /c $cmdLine | ForEach-Object {
    Write-Host $_
    Add-LogLine $_
  }
  $nativeExitCode = $LASTEXITCODE
  return $nativeExitCode
}

$env:CARGO_TARGET_DIR = "target-nightly"
$env:ZKTORCH_MIRA_TRACE = $TracePath

$start = Get-Date
$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

$exitCode = 1

try {
  Write-LogLine ""
  Write-LogLine "============================================================"
  Write-LogLine "zk_torch run started: $($start.ToString('yyyy-MM-dd HH:mm:ss'))"
  Write-LogLine "config: $ConfigPath"
  Write-LogLine "toolchain: $Toolchain"
  Write-LogLine "trace: $TracePath"
  Write-LogLine "============================================================"

  $exitCode = Invoke-LoggedProcess -FileName "cargo" -Arguments @(
    $Toolchain,
    "run",
    "--release",
    "--bin",
    "zk_torch",
    "--features",
    "fold",
    "--",
    $ConfigPath
  )
} catch {
  Write-LogLine "script error: $($_.Exception.Message)"
}

$stopwatch.Stop()
$end = Get-Date

Remove-Item Env:\ZKTORCH_MIRA_TRACE -ErrorAction SilentlyContinue

Write-LogLine "============================================================"
Write-LogLine "zk_torch run finished: $($end.ToString('yyyy-MM-dd HH:mm:ss'))"
Write-LogLine "exit code: $exitCode"
Write-LogLine ("elapsed: {0:hh\:mm\:ss\.fff}" -f $stopwatch.Elapsed)
Write-LogLine "============================================================"

exit $exitCode
