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
2. Внутри WSL поставит nasm и qemu, возьмёт llm.asm на закреплённом коммите, наложит патч
   [`patches/llm-asm-bigmem.patch`](patches/README.md) (модели до 64 ГБ), соберёт ядро и проверит AVX2/FMA/F16C и KVM.
3. Спросит, откуда взять модель:
   - `[1]`–`[6]` Hugging Face: Qwen3 0.6B / 1.7B / 4B / 8B / 14B / 32B (у 0.6B и 1.7B закреплённые ревизии
     со встроенным SHA-256, у остальных файлы сверяются с SHA-256, который сообщает Hugging Face)
   - `[7]` Hugging Face: любой репозиторий `owner/name` с обычным Qwen3 в BF16/FP16 safetensors, до 64 ГБ после конвертации
   - `[8]` Локально: окно выбора файла: готовый `.asmbin`, или `config.json` / `*.safetensors` в папке модели
   Если модели не хватает памяти WSL (по умолчанию это половина RAM компьютера), предложит поднять
   `memory=` в `%USERPROFILE%\.wslconfig` (с копией `.bak-asmllm`) и перезапустить WSL.
4. Сконвертирует модель в `.asmbin` (в WSL: `/opt/asm-llm/models`), пропишет провайдера `asmllm` в
   `%USERPROFILE%\.magnitude\config.json` (резервная копия: `config.json.bak-asmllm`), при необходимости поставит
   Magnitude CLI и запустит `magnitude serve`.
5. Запустит мост в этом окне. Когда ОС загрузится, браузер откроет Magnitude: там в списке моделей
   выбери «… - asm OS». Встроенный чат без Magnitude открывается по адресу http://127.0.0.1:8099/.

Выбор запоминается, следующие запуски идут без вопросов. `Ctrl+C` останавливает мост и ОС.

При первом открытии Magnitude покажет экран начальной настройки и предложит скачать свою модель. Её можно
пропустить: модель «… - asm OS» уже есть в списке моделей чата.

Самопроверка без браузера: `-SmokeTest` проходит все шаги, задаёт модели один вопрос через API, печатает ответ
и `САМОПРОВЕРКА ПРОЙДЕНА` или `НЕ ПРОЙДЕНА`. Критерии приёмки и их статус: [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md).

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

## Какие модели и сколько памяти

| Модель | `.asmbin` (Q8_0) | Скачать (BF16) | RAM в WSL | Эмбеддинги |
|---|---:|---:|---:|---|
| Qwen3-0.6B | 0.6 ГБ | 1.5 ГБ | от 2 ГБ | общие |
| Qwen3-1.7B | 1.8 ГБ | 4 ГБ | от 5 ГБ | общие |
| Qwen3-4B | 4.3 ГБ | 8 ГБ | от 6 ГБ | общие |
| Qwen3-8B | 8.7 ГБ | 16 ГБ | от 11 ГБ | раздельные |
| Qwen3-14B | 16 ГБ | 30 ГБ | от 18 ГБ | раздельные |
| Qwen3-32B | 35 ГБ | 66 ГБ | от 38 ГБ | раздельные |

Как это работает: QEMU подключает файл `.asmbin` как память гостя (`memory-backend-file` + `pc-dimm`,
только чтение, без копирования) выше обычной RAM. Ядро находит его по сигнатуре `ASML` на границах 1 ГиБ.
В RAM гостя лежит только KV-кэш (~1 ГБ на 2048 токенов у 32B), а веса читаются из page cache WSL.
Поэтому WSL нужно столько памяти, сколько весит файл, плюс пара гигабайт.

Скорость ограничена пропускной способностью памяти: каждый токен читает все веса. Оценка, не замер:
при 50–100 ГБ/с это примерно 10–20 токенов в секунду для 4B, 5–10 для 8B и 1.5–3 для 32B.
На диске WSL нужно место под загрузку и результат одновременно (для 32B ~100 ГБ, загрузка потом удаляется).

## Ограничения

- **Модели.** Только обычный (dense) Qwen3 в BF16/FP16 safetensors. MoE (Qwen3-30B-A3B, 235B), уже квантованные
  (FP8, AWQ, GPTQ) и GGUF, в том числе модели из папки Magnitude, не поддерживаются.
- **GPU не используется.** В bare-metal ОС нет драйверов PCI/GPU, считает только CPU (AVX2). Для GPU есть
  сам Magnitude: там одна модель занимает одну видеокарту.
- **Предел 64 ГБ** на файл модели: ядро отображает 128 ГиБ физической памяти, туда должны поместиться RAM гостя и модель.
- **Процессор.** AVX2 + FMA + F16C (Intel Haswell / AMD Zen и новее).
- **KVM.** Без вложенной виртуализации WSL QEMU работает в программной эмуляции, это в десятки раз медленнее.
  Включи VT-x/AMD-V в BIOS; если `/dev/kvm` всё равно нет, добавь в `%USERPROFILE%\.wslconfig`
  `[wsl2]` / `nestedVirtualization=true` и выполни `wsl --shutdown`.
- **Одна строка до 1000 байт** на сообщение, контекст 2048 токенов, `max_tokens` задаётся при загрузке ОС.
  Системный промпт отбрасывается. Пока Magnitude продолжает тот же диалог, мост отправляет только новую реплику
  (KV-кэш ОС хранит историю); при расхождении истории мост делает `/clear`.
- Работает только обычный чат: промпт агентов с инструментами длиннее контекста 2048 токенов.

## Разработка

```bash
python3 build.py                 # src/* -> dist/asm-llm-magnitude.ps1 (UTF-8 BOM, CRLF) + dist/run.cmd
python3 tests/test_all.py        # мост против фейковой ОС по HTTP + юнит-тесты
python3 tests/test_hf_live.py    # маркет: отказ до скачивания весов, SHA-256 пресета
docker run --rm -v "$PWD":/work:ro ubuntu:24.04 bash /work/tests/e2e_docker.sh   # сборка ядра + QEMU + мост
tests/run_kernel_parity.sh       # патч ядра: upstream vs патч, Linux vs numpy, bare-metal vs Linux (нужен образ asmllm-dev)
```

`src/setup.sh`, `src/bridge.py`, `src/prepare_model.py` и `patches/llm-asm-bigmem.patch` встраиваются в `.ps1`
в base64; при запуске сценарий распаковывает их в `%LOCALAPPDATA%\asm-llm-magnitude`.
