# Acceptance A5: the launcher keeps the user's existing config. Runs on Windows PowerShell 5.1 (CI).
# Loads Merge-MagnitudeConfig and Set-WslMemory from the built script via the PowerShell AST.
$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot '..\dist\asm-llm-magnitude.ps1'
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $script), [ref]$null, [ref]$null)
foreach ($name in 'Merge-MagnitudeConfig', 'Set-WslMemory') {
  $fn = $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true) |
    Select-Object -First 1
  if (-not $fn) { throw "function $name not found in $script" }
  . ([scriptblock]::Create($fn.Extent.Text))
}

$fails = 0
function Check([string]$name, [bool]$ok, $info = '') {
  if ($ok) { Write-Host "PASS $name" } else { Write-Host "FAIL $name -> $info"; $script:fails++ }
}

$tmp = Join-Path $env:TEMP ("asmllm-merge-" + [guid]::NewGuid())
New-Item -ItemType Directory $tmp | Out-Null
$env:USERPROFILE = $tmp

# --- Magnitude config.json with the user's own settings
$cfgPath = Join-Path $tmp '.magnitude\config.json'
New-Item -ItemType Directory (Split-Path $cfgPath) | Out-Null
$user = @'
{
  "onboarding": "Completed",
  "modelsDirectory": "D:\\models",
  "providers": {
    "openrouter": { "displayName": "OpenRouter",
      "connection": { "baseUrl": "https://openrouter.ai/api/v1",
        "authentication": { "type": "bearer", "credential": { "type": "environment", "variable": "OPENROUTER_API_KEY" } } },
      "models": { "z-ai/glm-5.2": { "displayName": "GLM 5.2", "contextWindow": 1048576, "maxOutputTokens": 128000,
        "capabilities": { "reasoning": { "efforts": ["high", "xhigh"], "defaultEffort": "high" } } } } }
  },
  "chatModelDefaults": { "x": { "temperature": 0.7 } }
}
'@
[IO.File]::WriteAllText($cfgPath, $user)
Merge-MagnitudeConfig $cfgPath 8099 'qwen3-asm' 'Qwen/Qwen3-8B' 2048 512
Merge-MagnitudeConfig $cfgPath 8099 'qwen3-asm' 'Qwen/Qwen3-8B' 2048 512   # second run
$c = Get-Content $cfgPath -Raw | ConvertFrom-Json
Check 'config: user keys kept' ($c.onboarding -eq 'Completed' -and $c.modelsDirectory -eq 'D:\models' -and $c.chatModelDefaults.x.temperature -eq 0.7)
Check 'config: other provider kept intact' ($c.providers.openrouter.connection.authentication.credential.variable -eq 'OPENROUTER_API_KEY' -and
  @($c.providers.openrouter.models.'z-ai/glm-5.2'.capabilities.reasoning.efforts).Count -eq 2)
Check 'config: asmllm added' ($c.providers.asmllm.connection.baseUrl -eq 'http://127.0.0.1:8099/v1' -and
  $c.providers.asmllm.models.'qwen3-asm'.contextWindow -eq 2048)
Check 'config: exactly two providers after two runs' (@($c.providers.PSObject.Properties).Count -eq 2) (@($c.providers.PSObject.Properties.Name) -join ',')
$bak = Get-Content "$cfgPath.bak-asmllm" -Raw
Check 'config: backup is the original file' ($bak -eq $user)

# empty / missing config
Remove-Item $cfgPath, "$cfgPath.bak-asmllm"
Merge-MagnitudeConfig $cfgPath 8100 'qwen3-asm' 'm' 1024 256
$c = Get-Content $cfgPath -Raw | ConvertFrom-Json
Check 'config: created when missing' ($c.providers.asmllm.connection.baseUrl -eq 'http://127.0.0.1:8100/v1')
[IO.File]::WriteAllText($cfgPath, '{ broken')
$threw = $false; try { Merge-MagnitudeConfig $cfgPath 8100 'qwen3-asm' 'm' 1024 256 } catch { $threw = $true }
Check 'config: broken JSON -> error, file untouched' ($threw -and (Get-Content $cfgPath -Raw) -eq '{ broken')

# --- .wslconfig
$wsl = Join-Path $tmp '.wslconfig'
[IO.File]::WriteAllText($wsl, "[wsl2]`r`nprocessors=8`r`nmemory=16GB`r`nswap=0`r`n`r`n[experimental]`r`nautoMemoryReclaim=gradual`r`n")
Set-WslMemory 40
$t = Get-Content $wsl -Raw
Check 'wslconfig: memory replaced in [wsl2]' ($t -match '(?m)^memory=40GB\r?$' -and $t -notmatch 'memory=16GB')
Check 'wslconfig: other keys and sections kept' ($t -match 'processors=8' -and $t -match 'swap=0' -and $t -match '\[experimental\]' -and $t -match 'autoMemoryReclaim=gradual')
Check 'wslconfig: one memory line' (([regex]::Matches($t, '(?m)^memory=')).Count -eq 1)
Check 'wslconfig: backup of the original' ((Get-Content "$wsl.bak-asmllm" -Raw) -match 'memory=16GB')

[IO.File]::WriteAllText($wsl, "[wsl2]`r`nprocessors=4`r`n[boot]`r`nsystemd=true`r`n")
Remove-Item "$wsl.bak-asmllm"
Set-WslMemory 24
$t = Get-Content $wsl -Raw
$wslPart = ($t -split '\[boot\]')[0]
Check 'wslconfig: memory added inside [wsl2], before the next section' ($wslPart -match 'memory=24GB' -and $t -match 'systemd=true')

[IO.File]::WriteAllText($wsl, "[boot]`r`nsystemd=true`r`n")
Set-WslMemory 12
$t = Get-Content $wsl -Raw
Check 'wslconfig: [wsl2] section created when missing' ($t -match '\[wsl2\]\r?\nmemory=12GB' -and $t -match 'systemd=true')

Remove-Item $wsl, "$wsl.bak-asmllm" -ErrorAction SilentlyContinue
Set-WslMemory 8
Check 'wslconfig: created when missing' ((Get-Content $wsl -Raw) -match '\[wsl2\]\r?\nmemory=8GB')

Remove-Item -Recurse -Force $tmp
if ($fails) { Write-Host "$fails FAILED"; exit 1 }
Write-Host 'ALL PASSED'
