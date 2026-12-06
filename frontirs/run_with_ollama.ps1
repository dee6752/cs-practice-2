param(
    [Parameter(Mandatory = $true)]
    [string]$Script,

    [string]$Model = "qwen2.5:3b",

    [string]$EmbeddingModel = "bge-m3"
)

$ErrorActionPreference = "Stop"

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

$frontirs = $PSScriptRoot
$root = Split-Path $frontirs -Parent
$python = Join-Path $root ".venv-1\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Не найден Python: $python"
}

$scriptPath = Join-Path $frontirs $Script

if (-not (Test-Path $scriptPath)) {
    throw "Не найден скрипт: $scriptPath"
}

try {
    Invoke-RestMethod -Uri "http://localhost:11434/api/tags" -TimeoutSec 3 | Out-Null
}
catch {
    throw "Ollama не запущена. Запусти её из меню Пуск или выполни: ollama serve"
}

$env:LLM_API_KEY = "ollama"
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = $Model
$env:EMBEDDING_MODEL = $EmbeddingModel

Write-Host "Ollama:      $env:LLM_BASE_URL"
Write-Host "Модель:      $env:LLM_MODEL"
Write-Host "Эмбеддинги:  $env:EMBEDDING_MODEL"
Write-Host ""

& $python $scriptPath
exit $LASTEXITCODE
