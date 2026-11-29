<#
.SYNOPSIS
  Одна команда: bare-metal ОС llm.asm (Qwen3 на чистом ассемблере) в QEMU внутри WSL2,
  OpenAI-мост к её serial-консоли и подключение к Magnitude.

.DESCRIPTION
  1. Проверяет/ставит WSL2 Ubuntu, внутри: nasm, qemu, сборка ядра llm.asm (25 КБ).
  2. Модель на выбор: маркет Hugging Face (пресеты или свой репозиторий) или локальные файлы
     (.asmbin или папка с safetensors). Выбор запоминается.
  3. Прописывает провайдера в %USERPROFILE%\.magnitude\config.json и запускает Magnitude.
  4. Запускает мост в этом окне. Ctrl+C останавливает ОС и мост.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\asm-llm-magnitude.ps1
.EXAMPLE
  .\asm-llm-magnitude.ps1 -Source hf -Repo Qwen/Qwen3-1.7B
.EXAMPLE
  .\asm-llm-magnitude.ps1 -Source local -Path D:\models\Qwen3-0.6B
.EXAMPLE
  .\asm-llm-magnitude.ps1 -Reconfigure        # выбрать модель заново
#>
[CmdletBinding()]
param(
  [ValidateSet('local', 'hf')][string]$Source = '',
  [string]$Path = '',
  [string]$Repo = '',
  [string]$Revision = 'main',
  [string]$HfEndpoint = '',
  [string]$HfToken = '',
  [int]$Port = 8099,
  [int]$Ctx = 2048,
  [int]$MaxTokens = 512,
  [string]$Distro = '',
  [switch]$Reconfigure,
  [switch]$WithMagnitude,      # also install Magnitude and register the model as its custom provider
  [switch]$NoMagnitude,        # kept for compatibility: Magnitude is off unless -WithMagnitude
  [switch]$SmokeTest,          # self-check: run everything, ask the model once via the API, stop, exit 0/1
  [switch]$Yes                 # accept prompts (WSL memory) without asking
)

$ErrorActionPreference = 'Stop'
$env:WSL_UTF8 = '1'
try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding $false } catch {}

$App = Join-Path $env:LOCALAPPDATA 'asm-llm-magnitude'
$StateFile = Join-Path $App 'state.json'
$Remote = '/opt/asm-llm'
$ModelId = 'qwen3-asm'
New-Item -ItemType Directory -Force -Path $App | Out-Null

function Say([string]$m)  { Write-Host "[asm-llm] $m" -ForegroundColor Cyan }
function Warn([string]$m) { Write-Host "[asm-llm] $m" -ForegroundColor Yellow }
function Die([string]$m)  { Write-Host "[asm-llm] ОШИБКА: $m" -ForegroundColor Red; exit 1 }

# ------------------------------------------------------------------ embedded Linux-side files
# __EMBEDDED_FILES__
foreach ($name in $Files.Keys) {
  [IO.File]::WriteAllBytes((Join-Path $App $name), [Convert]::FromBase64String($Files[$name]))
}

# ------------------------------------------------------------------ state
$St = $null
if (Test-Path $StateFile) {
  try { $St = Get-Content $StateFile -Raw -Encoding UTF8 | ConvertFrom-Json } catch { $St = $null }
}
function StateValue([string]$k) { if ($St -and ($St.PSObject.Properties.Name -contains $k)) { return $St.$k }; return '' }

# ------------------------------------------------------------------ WSL2
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { Die 'wsl.exe не найден. Нужна Windows 10 2004+ или Windows 11.' }

function Get-Distros {
  $ErrorActionPreference = 'Continue'
  $out = & wsl.exe -l -q 2>$null
  if ($LASTEXITCODE -ne 0 -or -not $out) { return @() }
  return @($out | ForEach-Object { ($_ -replace "`0", '').Trim() } | Where-Object { $_ })
}

# native stderr must not become a terminating error in Windows PowerShell 5.1
function W { $ErrorActionPreference = 'Continue'; & wsl.exe -d $script:Distro -u root --exec @args }

# First output line of a WSL command. Collect everything first: piping a native command into
# Select-Object -First 1 stops it early in PowerShell 5.1 and leaves a bogus non-zero $LASTEXITCODE.
function W1 {
  $out = @(W @args)
  $script:W1Code = $LASTEXITCODE
  foreach ($l in $out) { $t = "$l".Trim(); if ($t) { return $t } }
  return ''
}

function ToWsl([string]$winPath) {
  $p = W1 wslpath -a $winPath
  if ($script:W1Code -eq 0 -and $p -like '/*') { return $p }
  # fallback for local drives with the default automount root
  if ($winPath -match '^([A-Za-z]):\\(.*)$') {
    $guess = '/mnt/' + $Matches[1].ToLower() + '/' + ($Matches[2] -replace '\\', '/')
    W test -d ($guess -replace '/[^/]*$', '') | Out-Null    # the file itself may not exist yet
    if ($LASTEXITCODE -eq 0) { return $guess }
  }
  Die "не удалось перевести путь в WSL: $winPath (wslpath: '$p', код $script:W1Code)"
}

if (-not $Distro) { $Distro = StateValue 'distro' }
$distros = Get-Distros
if ($Distro -and ($distros -notcontains $Distro)) { $Distro = '' }
if (-not $Distro) { $Distro = $distros | Where-Object { $_ -match '^Ubuntu' } | Select-Object -First 1 }
if (-not $Distro) {
  Say 'Ubuntu в WSL не найдена. Ставлю Ubuntu-24.04 (Windows спросит права администратора).'
  $ErrorActionPreference = 'Continue'
  & wsl.exe --install -d Ubuntu-24.04 --no-launch
  $ErrorActionPreference = 'Stop'
  if ($LASTEXITCODE -ne 0) { Die 'wsl --install не прошёл. Открой терминал от имени администратора и повтори команду.' }
  if ((Get-Distros) -notcontains 'Ubuntu-24.04') {
    Warn 'WSL установлен, нужна перезагрузка. Перезагрузи компьютер и запусти эту же команду ещё раз.'
    exit 3
  }
  $Distro = 'Ubuntu-24.04'
}
Say "WSL: $Distro - запускаю (первый запуск дистрибутива может занять 1-2 минуты)"

# First contact in the same console, output visible: a never-opened distro finishes installing here and may
# ask for a UNIX user name. Bounded wait, so a stuck WSL ends with instructions instead of a silent hang.
$probe = Start-Process -FilePath wsl.exe -ArgumentList @('-d', $Distro, '-u', 'root', '--exec', 'true') -NoNewWindow -PassThru
$null = $probe.Handle   # keeps ExitCode readable after exit
if (-not $probe.WaitForExit(180000)) {
  try { $probe.Kill() } catch { }
  Die ("WSL не ответил за 3 минуты. Открой '$Distro' из меню Пуск и дождись приглашения командной строки " +
       "(если спросит имя пользователя и пароль, задай их), закрой окно и запусти снова. " +
       "Если и там висит: выполни 'wsl --shutdown' в PowerShell и повтори.")
}
if ($probe.ExitCode -ne 0) {
  Die "дистрибутив $Distro не запускается (код $($probe.ExitCode)). Открой его один раз из меню Пуск (создай пользователя), закрой и повтори."
}
Say 'WSL отвечает'
$kernel = W1 uname -r
if ($kernel -notmatch 'WSL2|microsoft-standard') {
  Say "$Distro работает в WSL1, перевожу в WSL2 (несколько минут)"
  $ErrorActionPreference = 'Continue'
  & wsl.exe --set-version $Distro 2
  $ErrorActionPreference = 'Stop'
  if ($LASTEXITCODE -ne 0) { Die "не удалось перевести $Distro в WSL2. Включи виртуализацию в BIOS и компонент 'Платформа виртуальной машины'." }
}

$AppL = ToWsl $App
W bash "$AppL/setup.sh" $AppL
if ($LASTEXITCODE -ne 0) { Die 'подготовка WSL не удалась (подробности выше).' }

# ------------------------------------------------------------------ model: market or local
function Pick-LocalModel {
  Write-Host ''
  Write-Host 'Выбери файл модели в окне: .asmbin, или config.json / *.safetensors внутри папки модели Hugging Face.'
  try {
    Add-Type -AssemblyName System.Windows.Forms
    $dlg = New-Object System.Windows.Forms.OpenFileDialog
    $dlg.Title = 'Модель: .asmbin или файл из папки Hugging Face (config.json / *.safetensors)'
    $dlg.Filter = 'Модель (*.asmbin;config.json;*.safetensors)|*.asmbin;config.json;*.safetensors|Все файлы (*.*)|*.*'
    $dl = Join-Path $env:USERPROFILE 'Downloads'
    if (Test-Path $dl) { $dlg.InitialDirectory = $dl }
    $owner = New-Object System.Windows.Forms.Form -Property @{ TopMost = $true }
    $ok = $dlg.ShowDialog($owner)
    $owner.Dispose()
    if ($ok -eq [System.Windows.Forms.DialogResult]::OK) { return $dlg.FileName }
  } catch { }
  return (Read-Host 'Путь к .asmbin или к папке модели').Trim().Trim('"')
}

$Model = ''; $Label = ''
$saved = StateValue 'model'
if (-not $Source -and -not $Reconfigure -and $saved) {
  W test -f $saved | Out-Null
  if ($LASTEXITCODE -eq 0) { $Model = $saved; $Label = StateValue 'label'; Say "Модель: $Label (сменить: -Reconfigure)" }
}

if (-not $Model) {
  if (-not $Source) {
    Write-Host ''
    Write-Host 'Откуда взять модель? (ОС считает только на CPU; размер = файл Q8_0 = нужная RAM)' -ForegroundColor White
    Write-Host '  Маркет Hugging Face:                    файл    скачать  RAM в WSL'
    Write-Host '  [1] Qwen3-0.6B  (рекомендуется)         0.6 ГБ  1.5 ГБ   от 2 ГБ'
    Write-Host '  [2] Qwen3-1.7B                          1.8 ГБ  4 ГБ     от 5 ГБ'
    Write-Host '  [3] Qwen3-4B                            4.3 ГБ  8 ГБ     от 6 ГБ'
    Write-Host '  [4] Qwen3-8B                            8.7 ГБ  16 ГБ    от 11 ГБ'
    Write-Host '  [5] Qwen3-14B                           16 ГБ   30 ГБ    от 18 ГБ'
    Write-Host '  [6] Qwen3-32B  (медленно на CPU)        35 ГБ   66 ГБ    от 38 ГБ'
    Write-Host '  [7] свой репозиторий owner/name (обычный Qwen3 в safetensors, до 64 ГБ)'
    Write-Host '  Локально:'
    Write-Host '  [8] уже скачанная модель (.asmbin или папка с safetensors)'
    $choice = (Read-Host 'Номер [1]').Trim()
    $presets = @{ '' = 'Qwen/Qwen3-0.6B'; '1' = 'Qwen/Qwen3-0.6B'; '2' = 'Qwen/Qwen3-1.7B'; '3' = 'Qwen/Qwen3-4B'
                  '4' = 'Qwen/Qwen3-8B'; '5' = 'Qwen/Qwen3-14B'; '6' = 'Qwen/Qwen3-32B' }
    if ($presets.ContainsKey($choice)) { $Source = 'hf'; $Repo = $presets[$choice] }
    elseif ($choice -eq '7') { $Source = 'hf'; $Repo = (Read-Host 'Репозиторий, например Qwen/Qwen3-8B').Trim() }
    elseif ($choice -eq '8') { $Source = 'local' }
    else { Die "нет такого варианта: $choice" }
  }
  if ($Source -eq 'hf') {
    if (-not $Repo) { $Repo = 'Qwen/Qwen3-0.6B' }
    $Repo = ($Repo -replace '^https?://[^/]+/', '').Trim('/')
    if ($Repo -notmatch '^[\w.-]+/[\w.-]+$') { Die "репозиторий должен выглядеть как owner/name: $Repo" }
    if (-not $HfToken -and $env:HF_TOKEN) { $HfToken = $env:HF_TOKEN }
    if ($HfToken) {
      $env:HF_TOKEN = $HfToken
      $env:WSLENV = (@($env:WSLENV, 'HF_TOKEN/u') | Where-Object { $_ }) -join ':'
    }
  } else {
    if (-not $Path) { $Path = Pick-LocalModel }
    if (-not $Path) { Die 'модель не выбрана.' }
    if ($Path -like '\\*') { Die 'сетевые пути не поддерживаются: скопируй модель на локальный диск.' }
    if (-not (Test-Path -LiteralPath $Path)) { Die "не найдено: $Path" }
    $Path = (Resolve-Path -LiteralPath $Path).ProviderPath
  }

  $result = Join-Path $App 'model-result.json'
  Remove-Item $result -ErrorAction SilentlyContinue
  $prep = @('python3', "$Remote/bin/prepare_model.py", '--result', (ToWsl $result))
  if ($Source -eq 'hf') {
    $prep += @('--hf', $Repo, '--revision', $Revision)
    if ($HfEndpoint) { $prep += @('--endpoint', $HfEndpoint) }
  } else {
    $prep += @('--local', (ToWsl $Path))
  }
  W @prep
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $result)) { Die 'модель не подготовлена (подробности выше).' }
  $r = Get-Content $result -Raw -Encoding UTF8 | ConvertFrom-Json
  $Model = $r.model; $Label = $r.label
}

[IO.File]::WriteAllText($StateFile, (@{ distro = $Distro; model = $Model; label = $Label } | ConvertTo-Json),
  (New-Object Text.UTF8Encoding $false))

# ------------------------------------------------------------------ WSL memory for big models
# Weights are mapped from the page cache, so WSL needs RAM for the whole file plus the KV cache.
function Set-WslMemory([int]$gb) {
  $path = Join-Path $env:USERPROFILE '.wslconfig'
  $lines = @()
  if (Test-Path $path) {
    $lines = @(Get-Content $path -Encoding UTF8)
    if (-not (Test-Path "$path.bak-asmllm")) { Copy-Item $path "$path.bak-asmllm" }
  }
  $out = New-Object System.Collections.Generic.List[string]
  $inWsl2 = $false; $done = $false; $hasSection = $false
  foreach ($l in $lines) {
    if ($l -match '^\s*\[(.+)\]\s*$') {
      if ($inWsl2 -and -not $done) { $out.Add("memory=${gb}GB"); $done = $true }
      $inWsl2 = ($Matches[1].Trim() -ieq 'wsl2'); if ($inWsl2) { $hasSection = $true }
      $out.Add($l); continue
    }
    if ($inWsl2 -and $l -match '^\s*memory\s*=') { if (-not $done) { $out.Add("memory=${gb}GB"); $done = $true }; continue }
    $out.Add($l)
  }
  if ($inWsl2 -and -not $done) { $out.Add("memory=${gb}GB"); $done = $true }
  if (-not $hasSection) { $out.Add('[wsl2]'); $out.Add("memory=${gb}GB") }
  [IO.File]::WriteAllText($path, (($out -join "`r`n") + "`r`n"), (New-Object Text.UTF8Encoding $false))
}

$modelMiB = [int64](W1 stat -c %s $Model) / 1MB
$wslMiB = [int64](W1 awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
$needMiB = [int64]($modelMiB + 2560)
if ($wslMiB -lt $needMiB) {
  $hostGB = [int][math]::Floor((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
  $wantGB = [int][math]::Ceiling($needMiB / 1024) + 2
  $maxGB = $hostGB - 4
  Write-Host ''
  Warn ("Модели нужно ~{0} ГБ RAM в WSL, а у WSL сейчас {1} ГБ (по умолчанию Windows даёт WSL половину памяти)." -f [math]::Ceiling($needMiB / 1024), [math]::Round($wslMiB / 1024))
  if ($wantGB -gt $maxGB) {
    Warn "На компьютере $hostGB ГБ: модель не помещается в память целиком, веса будут читаться с диска на каждом токене (очень медленно). Лучше выбрать модель поменьше (-Reconfigure)."
  } else {
    $ans = if ($Yes) { 'y' } else { (Read-Host "Разрешить WSL использовать $wantGB ГБ? Запишу memory=${wantGB}GB в %USERPROFILE%\.wslconfig (копия .bak-asmllm) и выполню 'wsl --shutdown': остановятся все дистрибутивы WSL и Docker Desktop [Y/n]").Trim() }
    if ($ans -eq '' -or $ans -match '^[yYдД]') {
      Set-WslMemory $wantGB
      $ErrorActionPreference = 'Continue'; & wsl.exe --shutdown; $ErrorActionPreference = 'Stop'
      Start-Sleep -Seconds 3
      W true | Out-Null
      $wslMiB = [int64](W1 awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo)
      Say ("WSL теперь видит {0} ГБ" -f [math]::Round($wslMiB / 1024))
    } else {
      Warn 'Оставляю как есть: модель будет частично читаться с диска, это сильно медленнее.'
    }
  }
}

# ------------------------------------------------------------------ Magnitude
function Test-Port([int]$p) {
  $c = New-Object Net.Sockets.TcpClient
  try { return ($c.ConnectAsync('127.0.0.1', $p).Wait(400) -and $c.Connected) } catch { return $false } finally { $c.Close() }
}

# Add/replace providers.asmllm in Magnitude's config.json, keeping every other key; one-time backup.
function Merge-MagnitudeConfig([string]$cfgPath, [int]$port, [string]$modelId, [string]$label, [int]$ctx, [int]$maxTok) {
  New-Item -ItemType Directory -Force -Path (Split-Path $cfgPath) | Out-Null
  $cfg = New-Object PSObject
  if (Test-Path $cfgPath) {
    $raw = Get-Content $cfgPath -Raw -Encoding UTF8
    if ($raw -and $raw.Trim()) { $cfg = $raw | ConvertFrom-Json }   # throws on broken JSON: caller decides
    $bak = "$cfgPath.bak-asmllm"
    if (-not (Test-Path $bak)) { Copy-Item $cfgPath $bak }
  }
  if (-not ($cfg.PSObject.Properties.Name -contains 'providers') -or -not $cfg.providers) {
    $cfg | Add-Member -NotePropertyName providers -NotePropertyValue (New-Object PSObject) -Force
  }
  $provider = [ordered]@{
    displayName = 'Bare-metal Qwen3 (llm.asm)'
    connection  = [ordered]@{ baseUrl = "http://127.0.0.1:$port/v1"; authentication = @{ type = 'none' } }
    models      = @{ $modelId = [ordered]@{ displayName = "$label - asm OS"; contextWindow = $ctx; maxOutputTokens = $maxTok } }
  }
  $cfg.providers | Add-Member -NotePropertyName asmllm -NotePropertyValue $provider -Force
  [IO.File]::WriteAllText($cfgPath, ($cfg | ConvertTo-Json -Depth 32), (New-Object Text.UTF8Encoding $false))
}

function Find-Magnitude {
  $cmd = Get-Command magnitude -ErrorAction SilentlyContinue
  if ($cmd) { return $cmd.Source }
  foreach ($p in @("$env:LOCALAPPDATA\Programs\Magnitude\resources\magnitude.exe",
                   "$env:LOCALAPPDATA\Programs\Magnitude CLI\magnitude.exe")) {
    if (Test-Path $p) { return $p }
  }
  return $null
}

$OpenUrl = "http://127.0.0.1:$Port/"
if ($WithMagnitude -and -not $NoMagnitude) {
  $mag = Find-Magnitude
  if (-not $mag) {
    Say 'Magnitude не установлен. Ставлю CLI с magnitude.dev (официальный установщик).'
    # separate process: the installer may call exit, which would end this script
    $p = Start-Process -FilePath powershell.exe -Wait -PassThru -NoNewWindow -ArgumentList @(
      '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', 'irm https://magnitude.dev/install.ps1 | iex')
    if ($p.ExitCode -ne 0) { Warn "установщик Magnitude завершился с кодом $($p.ExitCode)" }
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $mag = Find-Magnitude
  }

  $cfgPath = Join-Path (Join-Path $env:USERPROFILE '.magnitude') 'config.json'
  try { Merge-MagnitudeConfig $cfgPath $Port $ModelId $Label $Ctx $MaxTokens }
  catch { Die "не читается $cfgPath (битый JSON?): $($_.Exception.Message). Исправь или удали файл." }
  Say "Magnitude: провайдер 'asmllm' записан в $cfgPath"
  Warn ("Чат Magnitude 0.3.8 показывает только модели своего движка: '$Label - asm OS' там не появится. " +
        "Провайдер доступен агентам Magnitude; для разговора открывается встроенный чат.")
  if ($mag -and -not (Test-Port 10100)) {
    Say 'запускаю magnitude serve (свёрнутое окно)'
    Start-Process -FilePath $mag -ArgumentList 'serve' -WindowStyle Minimized
  }
}

# ------------------------------------------------------------------ bridge (foreground)
W pkill -f "$Remote/bin/bridge.py" | Out-Null
W pkill -f 'asm-llm-os.elf' | Out-Null
Start-Sleep -Milliseconds 300
if (Test-Port $Port) { Die "порт $Port занят другой программой. Запусти с -Port 8100." }

$bridgeArgs = @('python3', '-u', "$Remote/bin/bridge.py", '--model', $Model,
  '--kernel', "$Remote/llm.asm/build/asm-llm-os.elf", '--port', "$Port", '--ctx', "$Ctx",
  '--max-tokens', "$MaxTokens", '--model-id', $ModelId, '--label', $Label)

# Start-Process joins -ArgumentList with plain spaces in PowerShell 5.1: quote what needs it
function Join-NativeArgs([string[]]$list) {
  ($list | ForEach-Object { if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ } }) -join ' '
}

if ($SmokeTest) {
  Say 'самопроверка: запускаю ОС, задаю один вопрос через API, останавливаю'
  $log = Join-Path $App 'smoke-bridge.log'
  $bridge = Start-Process -FilePath wsl.exe -PassThru -NoNewWindow -RedirectStandardError $log `
    -ArgumentList (Join-NativeArgs (@('-d', $Distro, '-u', 'root', '--exec') + $bridgeArgs))
  $ok = $false; $h = $null
  $deadline = (Get-Date).AddMinutes(30)
  while ((Get-Date) -lt $deadline -and -not $bridge.HasExited) {
    try { $h = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3 } catch { $h = $null }
    if ($h -and $h.state -eq 'ready') { break }
    if ($h -and $h.state -eq 'error') { break }
    Start-Sleep -Seconds 3
  }
  try {
    if ($h -and $h.state -eq 'ready') {
      Say ("ОС загрузилась за {0} с ({1}, {2} vCPU, ctx {3})" -f $h.boot_s, $h.accel, $h.smp, $h.ctx)
      $body = @{ model = $ModelId; messages = @(@{ role = 'user'; content = 'What is the capital of France? Answer in one word.' }) } |
        ConvertTo-Json -Depth 5
      $t0 = Get-Date
      $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method Post -ContentType 'application/json; charset=utf-8' `
        -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 1800
      $answer = $r.choices[0].message.content
      Say ("ответ за {0:N1} с: {1}" -f ((Get-Date) - $t0).TotalSeconds, $answer)
      Say ("токенов: {0}, {1} tok/s" -f $r.usage.completion_tokens, $r.usage.decode_tok_s)
      $ok = [bool]$answer -and $r.usage.completion_tokens -gt 0
    } else {
      Warn ("ОС не поднялась: " + ($(if ($h) { $h.error } else { 'мост не ответил' })))
    }
  } catch {
    Warn "запрос к мосту не прошёл: $($_.Exception.Message)"
  } finally {
    W pkill -f "$Remote/bin/bridge.py" | Out-Null
    Start-Sleep -Seconds 2
    if (-not $bridge.HasExited) { try { $bridge.Kill() } catch { } }
    if (Test-Path $log) { Write-Host '--- bridge log (tail) ---'; Get-Content $log -Tail 80 -Encoding UTF8 | ForEach-Object { Write-Host $_ } }
  }
  if ($ok) { Say 'САМОПРОВЕРКА ПРОЙДЕНА'; exit 0 }
  Write-Host '[asm-llm] САМОПРОВЕРКА НЕ ПРОЙДЕНА' -ForegroundColor Red
  exit 1
}

Start-Job -ArgumentList $Port, $OpenUrl -ScriptBlock {
  param($port, $url)
  for ($i = 0; $i -lt 900; $i++) {
    try {
      $h = Invoke-RestMethod "http://127.0.0.1:$port/health" -TimeoutSec 2
      if ($h.state -eq 'ready') { Start-Process $url; return }
    } catch { }
    Start-Sleep -Seconds 2
  }
} | Out-Null

Write-Host ''
Say "Модель:   $Label"
Say "API:      http://127.0.0.1:$Port/v1   (модель '$ModelId')"
Say "Чат:      http://127.0.0.1:$Port/"
Say 'Чат откроется в браузере, когда ОС загрузится. Остановить: Ctrl+C'
Write-Host ''

W @bridgeArgs
Get-Job | Remove-Job -Force -ErrorAction SilentlyContinue
