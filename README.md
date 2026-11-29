# asm-llm × Magnitude: запуск одной командой на Windows 11

Bare-metal ОС [llm.asm / 02-baremetal-os](https://github.com/alesha-pro/llm.asm/tree/main/02-baremetal-os)
(Qwen3 на чистом x86-64 ассемблере, ядро 25 КБ, без Linux) запускается в QEMU внутри WSL2.
Мост превращает её serial-консоль в OpenAI API, а [Magnitude](https://github.com/magnitudedev/magnitude)
подключает этот API как свою модель.

```
Magnitude (127.0.0.1:10100) ──/v1/chat/completions──► bridge.py (WSL, :8099) ──COM1/stdio──► QEMU ► asm-llm-os.elf + .asmbin
```

## Запуск

Одна строка в PowerShell (Windows Terminal → PowerShell), скачает сценарий и запустит его:

```powershell
irm https://raw.githubusercontent.com/v0vandemort/osForLLM/main/dist/asm-llm-magnitude.ps1 -OutFile $env:TEMP\asm-llm.ps1; powershell -ExecutionPolicy Bypass -File $env:TEMP\asm-llm.ps1
```

Или скачай `dist\asm-llm-magnitude.ps1` (и, по желанию, `dist\run.cmd`) в любую папку и выполни:

```powershell
powershell -ExecutionPolicy Bypass -File .\asm-llm-magnitude.ps1
```

Или дважды щёлкни `run.cmd`. При первом запуске сценарий:

1. Найдёт или поставит WSL2 Ubuntu-24.04. Если WSL ставится впервые, понадобится перезагрузка, после неё повтори ту же команду.
2. Внутри WSL поставит nasm и qemu, соберёт ядро llm.asm на закреплённом коммите и проверит AVX2/FMA/F16C и KVM.
3. Спросит, откуда взять модель:
   - `[1]` Hugging Face: Qwen3-0.6B, рекомендуется (закреплённая ревизия, проверка SHA-256)
   - `[2]` Hugging Face: Qwen3-1.7B
   - `[3]` Hugging Face: любой репозиторий `owner/name` с обычным Qwen3 в safetensors
   - `[4]` Локально: окно выбора файла: готовый `.asmbin`, или `config.json` / `*.safetensors` в папке модели
4. Сконвертирует модель в `.asmbin` (в WSL: `/opt/asm-llm/models`), пропишет провайдера `asmllm` в
   `%USERPROFILE%\.magnitude\config.json` (резервная копия: `config.json.bak-asmllm`), при необходимости поставит
   Magnitude CLI и запустит `magnitude serve`.
5. Запустит мост в этом окне. Когда ОС загрузится, браузер откроет Magnitude: там в списке моделей
   выбери «… - asm OS». Встроенный чат без Magnitude открывается по адресу http://127.0.0.1:8099/.

Выбор запоминается, следующие запуски идут без вопросов. `Ctrl+C` останавливает мост и ОС.

## Параметры

| Параметр | Что делает |
|---|---|
| `-Reconfigure` | выбрать модель заново |
| `-Source hf -Repo Qwen/Qwen3-1.7B [-Revision <sha>]` | маркет без меню |
| `-Source local -Path D:\models\Qwen3-0.6B` | локальная модель без меню (папка или `.asmbin`) |
| `-HfEndpoint https://hf-mirror.com` | зеркало, если huggingface.co недоступен |
| `-HfToken hf_...` | для закрытых репозиториев (передаётся в WSL через переменную окружения, не через аргументы) |
| `-Port 8100`, `-Ctx 1024`, `-MaxTokens 256` | порт моста, контекст, лимит ответа |
| `-NoMagnitude` | не трогать Magnitude, только мост и встроенный чат |
| `-Distro Ubuntu` | конкретный дистрибутив WSL |

## Ограничения (из устройства llm.asm, не обходятся)

- **Модели.** Только обычный Qwen3 с общими эмбеддингами в safetensors: 0.6B и 1.7B. 4B+ не помещаются,
  потому что ядро отображает только первые 4 ГиБ RAM. GGUF не поддерживается, в том числе модели из папки Magnitude.
- **Процессор.** AVX2 + FMA + F16C (Intel Haswell / AMD Zen и новее).
- **KVM.** Без вложенной виртуализации WSL QEMU работает в программной эмуляции, это в десятки раз медленнее.
  Включи VT-x/AMD-V в BIOS; если `/dev/kvm` всё равно нет, добавь в `%USERPROFILE%\.wslconfig`
  `[wsl2]` / `nestedVirtualization=true` и выполни `wsl --shutdown`.
- **Одна строка до 1000 байт** на сообщение, контекст 2048 токенов, `max_tokens` задаётся при загрузке ОС.
  Системный промпт отбрасывается. Пока Magnitude продолжает тот же диалог, мост отправляет только новую реплику
  (KV-кэш ОС хранит историю); при расхождении истории мост делает `/clear`.
- Работает только обычный чат. Агентов с инструментами 0.6B не тянет, к тому же их промпт длиннее контекста.

## Разработка

```bash
python3 build.py                 # src/* -> dist/asm-llm-magnitude.ps1 (UTF-8 BOM, CRLF) + dist/run.cmd
python3 tests/test_all.py        # мост против фейковой ОС по HTTP + юнит-тесты
python3 tests/test_hf_live.py    # маркет: отказ до скачивания весов, SHA-256 пресета
docker run --rm -v "$PWD":/work:ro ubuntu:24.04 bash /work/tests/e2e_docker.sh   # сборка ядра + QEMU + мост
```

`src/setup.sh`, `src/bridge.py` и `src/prepare_model.py` встраиваются в `.ps1` в base64; при запуске сценарий
распаковывает их в `%LOCALAPPDATA%\asm-llm-magnitude`.
