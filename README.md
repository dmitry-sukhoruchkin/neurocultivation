# Neurocultivation — Consciousness–AI Coupling Framework (CACF v1.0)

Портативный исследовательский и коммерческий стенд для сборки, тестирования и абляции **живых сопряжённых когнитивных систем (`LCCS = Человек + Neural FM + General FM + Агент + WM Core + Среда`)** со строгим **эмбеддинг-уровнем стыковки** (`inputs_embeds`, без text-only обёрток и без Ollama).

---

## Ключевой архитектурный инвариант: Стыковка на уровне эмбеддингов

В CACF **запрещено** передавать ЭЭГ в агента текстом/JSON через закрытые чат-API или Ollama (`COUPLED_SYSTEM_VALID = 0`, жёсткая блокировка в `POST /v1/lccs/deploy`).

Вместо этого:
1. **Neural Foundation Models** (`PRT-WM Core 140-D`, `NeuroLM ICLR 2025`, `REVE NeurIPS 2025`, `LaBraM-Base ICLR 2024`, `CBraMod ICLR 2025`, `EEGPT NeurIPS 2024`, `MEG-Mamba`, `OmniEEG`, `UBM`, `Descartes`) формируют непрерывный нейронный вектор `Z_neural`.
2. **Обучаемый мост проекции** в PyTorch (`CrossModalNeuralProjector` MLP или `QFormerNeuralBridge` с кросс-вниманием) переводит `Z_neural` в `K = 4` непрерывных мягких токена `[1, 4, D_llm]`, нормированных под матрицу эмбеддингов открытой LLM.
3. **Открытая PyTorch / HuggingFace General FM** (`Qwen2.5-3B-Instruct` на RTX 3060 12 ГБ или `Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct` на RunPod 4090/5090) запускается напрямую через `model.generate(inputs_embeds=torch.cat([neural_prefix, text_embeds], dim=1))`.
4. **Онлайн-выравнивание и причинная абляция:** кнопка **«Шаг обучения проектора (Align)»** (`POST /v1/projector/align`) обновляет веса проектора через PyTorch AdamW при замороженной LLM, а каждый шаг агента проверяет реальный вклад нейроэмбеддингов в логиты (`ablation_logit_l2`).

---

## 1. Запуск в 1 команду через Docker (без Dockerfile и пересборки PyTorch)

`docker-compose.yml` использует готовые образы (`node:20-bookworm-slim` и `pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime`) и **не требует файлов `Dockerfile`** в архиве. Весь кэш (`cacf_hf_models_cache`, `cacf_py_deps_cache`, `cacf_node_modules`) хранится в глобальных Docker-томах и сохраняется даже при распаковке нового архива.

```bash
# Локальная RTX 3060 / 4090 (CUDA 12.6 + PyTorch v1.6, автоподключение без ключей):
docker compose up

# Локальная RTX 5090 Blackwell (CUDA 12.8):
SANDBOX_IMAGE=pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime docker compose up

# Без NVIDIA GPU (CPU-режим):
docker compose --profile cpu up cacf-frontend-cpu cacf-sandbox-cpu
```

1. Откройте **http://localhost:3000** — фронтенд автоматически найдёт и подключит GPU-сэндбокс (`internal://local-sandbox`, без копирования Bearer-ключей).
2. Уже скачанные модели в кэше загружаются в VRAM без повторной скачки (`local_files_only=True`), а при правке скриптов в `sandbox/` пересборка Docker не требуется.
3. Во вкладке **«FreeEEG16»** автономный мост `BLE → LSL` и приём LSL запускаются автоматически по умолчанию.

---

## 2. Запуск на RunPod All-in-One (RTX 5090 32 ГБ / RTX 4090 24 ГБ)

В репозиторий встроен `Dockerfile.runpod` (CUDA 12.8 + PyTorch + HuggingFace Transformers + Next.js) и скрипт `scripts/runpod-all-in-one.sh`, который при старте автоматически генерирует общий защищённый токен между фронтендом и сэндбоксом:

1. Включите GitHub Actions в форке (`.github/workflows/publish-runpod-image.yml` автоматически собирает `ghcr.io/<ваш_логин>/<репо>-runpod:latest`).
2. Создайте Pod в RunPod (**RTX 5090 32 ГБ** или **RTX 4090 24 ГБ**):
   - **Container Image:** `ghcr.io/<ваш_логин>/<репо>-runpod:latest`
   - **Expose HTTP Ports:** `3000, 8765`
3. Откройте **`https://<POD_ID>-3000.proxy.runpod.net`** — интерфейс сам подключится к локальному PyTorch-сэндбоксу внутри пода и предложит 1-клик загрузку `Qwen2.5-7B-Instruct` + `CrossModalProjector` / `QFormerNeuralBridge`.

---

## 3. Самый быстрый локальный запуск без Docker (`npm run dev:all`)

Одной командой поднимаются сразу и фронтенд (`http://localhost:3000`), и локальный GPU-воркер (`http://127.0.0.1:8765`, с автопереключением Blue-Green `8765 ↔ 8766` при правке файлов и без Bearer-ключей):

```bash
npm install
npm run dev:all
```

---

## 4. Тесты и безопасность

```bash
# Юнит-тесты байесовского WM Core, 4 задач, DAG, FreeEEG16 BLE/DSP/ciPLV, LCCS и SSRF-прокси
npx --yes tsx --test lib/wm-estimator.test.ts

# Проверка синтаксиса PyTorch-сэндбокса
python3 -m py_compile sandbox/cacf_sandbox_worker.py

# Проверка production-сборки
npm run build
```

- Контейнеры работают от непривилегированного пользователя (`USER 10001:10001`), с `read_only: true`, `cap_drop: [ALL]` и `no-new-privileges:true`.
- `CACF_LOCAL_SANDBOX_TOKEN` никогда не передаётся в браузер и подставляется строго серверным прокси `/api/sandbox/proxy` только для внутреннего маршрута `internal://local-sandbox`.
- `POST /v1/sandbox/provision` разрешает загрузку только моделей из строгого allowlist HuggingFace (`Qwen/Qwen2.5-0.5B/1.5B/3B/7B-Instruct`) без произвольных shell-команд (`shell=False`).
- `POST /v1/lccs/deploy` жёстко отклоняет (HTTP 400) любые text-only / Ollama обёртки.
