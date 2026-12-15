# MedVision: Chest X-Ray Analysis System

**Version:** 1.1.0  
**Status:** Research Prototype  

An intelligent Clinical Decision Support System (CDSS) for the analysis of chest X-ray scans. The system performs binary classification (Normal vs. Pneumonia), provides Explainable AI (XAI) insights via Grad-CAM heatmaps, and estimates prediction uncertainty using MC Dropout.

---

## Key Features

- **Explainable AI (XAI):** Visualization of model attention regions using Grad-CAM to support clinical interpretation.
- **Uncertainty Estimation:** MC Dropout mode to identify ambiguous scans that require mandatory physician review. Correctly implemented with selective Dropout activation (BatchNorm remains in eval mode).
- **Batch Processing:** Support for ZIP archives and multiple file uploads (JPG, PNG, DICOM) with asynchronous backend processing and incremental frontend updates.
- **Resource Efficiency:** Lazy Loading architecture prevents browser memory exhaustion when analyzing hundreds of scans by fetching heavy data (heatmaps) on demand.
- **Containerized Deployment:** Docker + Docker Compose setup with health checks and separated backend/frontend dependencies.
- **Configuration via Environment:** All sensitive and environment-specific settings managed through `.env` with `pydantic-settings`.

## Architecture

- **ML Backend:** PyTorch (ResNet18 with Transfer Learning), `pytorch-grad-cam`, `pydicom`, `scikit-image`.
- **API:** FastAPI (asynchronous REST API with background task execution via `BackgroundTasks`).
- **Frontend:** Gradio (interactive web interface with custom HTML/JS for incremental, non-blocking DOM rendering).
- **Containerization:** Docker with `uv` package manager for fast builds, CPU-optimized PyTorch, separated backend/frontend dependencies.
- **Monitoring:** Docker healthcheck endpoint for reliable service orchestration.

## Dataset

The model was trained and validated on the following open-source dataset:

- **Name:** Chest X-Ray Images (Pneumonia)
- **Author:** Paul Mooney
- **Link:** [Kaggle Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

---

## Quick Start

### Option 1: Docker (Recommended)

**Prerequisites:**
- Docker and Docker Compose installed

**Steps:**

1. Clone the repository:
   ```bash
   git clone https://github.com/cucurbitapepo/medical-xray-analysis.git
   cd medical-xray-analysis
   ```

2. Configure environment:
   ```bash
   cp .env.example .env  # or create .env manually
   ```
   Edit `.env` to match your setup (see [Configuration](#configuration) section).

3. Place the trained model weights in `models/best_model.pth`.

4. Build and start:
   ```bash
   docker compose up --build
   ```

5. Open your browser at `http://localhost:7860`.

**First build** takes 2-3 minutes (downloading dependencies). Subsequent builds use Docker BuildKit cache and take 10-30 seconds.

### Option 2: Local Development

**Prerequisites:**
- Python 3.10 or 3.11
- Git

**Steps:**

1. Clone and set up:
   ```bash
   git clone https://github.com/cucurbitapepo/medical-xray-analysis.git
   cd medical-xray-analysis
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Create `.env` file (see [Configuration](#configuration)).

3. Place the trained model weights in `models/best_model.pth`.

4. Open **two separate terminals**:

   **Terminal 1: Start the API**
   ```bash
   uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
   ```

   **Terminal 2: Start the UI**
   ```bash
   python src/gradio_app.py
   ```

5. Open your browser at `http://localhost:7860`.

---

## Configuration

All environment-specific settings are managed through `.env` file in the project root.

### Example `.env`

```env
# Backend settings
BACKEND_HOST_INTERNAL=backend
BACKEND_HOST_EXTERNAL=localhost
BACKEND_PORT=8000

# Frontend settings
FRONTEND_HOST=0.0.0.0
FRONTEND_PORT=7860

# Model
MODEL_PATH=models/best_model.pth
MC_DROPOUT_SAMPLES=5

# CORS (comma-separated list of allowed origins)
CORS_ORIGINS=["http://localhost:7860","http://127.0.0.1:7860"]
CORS_ALLOW_CREDENTIALS=true
CORS_ALLOW_METHODS=["GET","POST","PUT","DELETE","OPTIONS"]
CORS_ALLOW_HEADERS=["*"]
```

### Settings Reference

| Variable                 | Description | Default |
|--------------------------|-------------|---------|
| `BACKEND_HOST_<>`        | Backend hostname (use `backend` in Docker, `localhost` locally) | - |
| `BACKEND_PORT`           | Backend port | `8000` |
| `FRONTEND_HOST`          | Frontend bind address | `0.0.0.0` |
| `FRONTEND_PORT`          | Frontend port | `7860` |
| `MODEL_PATH`             | Path to model weights | `models/best_model.pth` |
| `MC_DROPOUT_SAMPLES`     | Default number of MC Dropout passes | `5` |
| `CORS_ORIGINS`           | JSON array of allowed origins | - |
| `CORS_ALLOW_CREDENTIALS` | Allow credentials in CORS | `true` |
| `CORS_ALLOW_METHODS`     | JSON array of allowed HTTP methods | - |
| `CORS_ALLOW_HEADERS`     | JSON array of allowed headers | - |

**Note:** Fields without defaults are **required**. The application will not start if they are missing from `.env`.

---

## Technical Notes

### MC Dropout Implementation

The MC Dropout implementation follows the canonical approach from Gal & Ghahramani (2016). A critical implementation detail: **only Dropout layers are switched to train mode**, while BatchNorm layers remain in eval mode. A naive `model.train()` call would corrupt BatchNorm running statistics on single-image inference, permanently degrading model quality until restart.

### ROI Cropping (Optional)

The pipeline includes an optional heuristic lung segmentation module (`crop_to_lungs`) based on Otsu thresholding and morphological operations. It is currently **disabled by default** for inference speed but can be re-enabled in `src/ml/pipeline.py` for improved Grad-CAM localization on non-standard X-rays (with black borders, markers, etc.).

### Lazy Loading Architecture

Heavy data (base64-encoded heatmaps and original images) is fetched on-demand via `/task/{task_id}/detail/{filename}` endpoint, preventing browser memory exhaustion during batch processing of hundreds of scans.

---

## Roadmap

- [x] **v1.0.0:** Baseline classification, Grad-CAM, MC Dropout, batch processing, Lazy Loading UI.
- [x] **v1.1.0:** Containerization (Docker + Docker Compose), environment-based configuration, health checks, MC Dropout BatchNorm fix, ROI cropping module.
- [ ] **v1.2.0:** Advanced DICOM support (extraction and utilization of metadata: patient age, view position).
- [ ] **v1.3.0:** Automated generation of structured clinical text reports.
- [ ] **v2.0.0:** MLOps: Data Drift Detection, persistent task storage (Redis/PostgreSQL), GPU support.

---

## License and Disclaimer

This project is distributed for research and educational purposes only. It is not a certified medical device and does not replace professional medical diagnosis or the expertise of a qualified physician.

---

---

# MedVision: Система анализа рентгеновских снимков грудной клетки

**Версия:** 1.1.0  
**Статус:** Исследовательский прототип  

Интеллектуальная система поддержки принятия врачебных решений (CDSS) для анализа рентгеновских снимков. Система выполняет бинарную классификацию (Норма / Пневмония), предоставляет объяснимый ИИ (Explainable AI) через тепловые карты Grad-CAM и оценивает неопределенность предсказаний с помощью MC Dropout.

---

## Ключевые возможности

- **Explainable AI (XAI):** Визуализация областей интереса модели с помощью Grad-CAM.
- **Оценка неопределенности:** Режим MC Dropout для выявления снимков, требующих обязательного осмотра врачом. Корректная реализация с селективной активацией Dropout (BatchNorm остаётся в eval-режиме).
- **Пакетная обработка:** Поддержка загрузки ZIP-архивов и множественных файлов (JPG, PNG, DICOM) с асинхронной обработкой и инкрементальным обновлением UI.
- **Экономия ресурсов:** Архитектура Lazy Loading предотвращает переполнение памяти браузера при анализе сотен снимков.
- **Контейнеризация:** Развёртывание через Docker + Docker Compose с health checks и разделёнными зависимостями.
- **Конфигурация через окружение:** Все настройки управляются через `.env` с использованием `pydantic-settings`.

## Архитектура

- **ML Backend:** PyTorch (ResNet18 с Transfer Learning), `pytorch-grad-cam`, `pydicom`, `scikit-image`.
- **API:** FastAPI (асинхронный REST API с фоновыми задачами через `BackgroundTasks`).
- **Frontend:** Gradio (интерактивный веб-интерфейс с кастомным HTML/JS для инкрементального рендеринга).
- **Контейнеризация:** Docker с пакетным менеджером `uv` для быстрой сборки, CPU-оптимизированный PyTorch, разделение зависимостей backend/frontend.
- **Мониторинг:** Healthcheck endpoint для надёжной оркестрации сервисов.

## Использованный датасет

Для обучения и валидации модели использован открытый датасет:

- **Название:** Chest X-Ray Images (Pneumonia)
- **Автор:** Paul Mooney
- **Ссылка:** [Kaggle Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

---

## Быстрый старт

### Вариант 1: Docker (рекомендуется)

**Требования:**
- Установленные Docker и Docker Compose

**Шаги:**

1. Клонируйте репозиторий:
   ```bash
   git clone https://github.com/cucurbitapepo/medical-xray-analysis.git
   cd medical-xray-analysis
   ```

2. Настройте окружение:
   ```bash
   cp .env.example .env  # или создайте .env вручную
   ```
   Отредактируйте `.env` под вашу конфигурацию (см. раздел [Конфигурация](#конфигурация)).

3. Поместите обученные веса модели в `models/best_model.pth`.

4. Соберите и запустите:
   ```bash
   docker compose up --build
   ```

5. Откройте браузер по адресу `http://localhost:7860`.

**Первая сборка** занимает 2-3 минуты (загрузка зависимостей). Последующие сборки используют кэш Docker BuildKit и занимают 10-30 секунд.

### Вариант 2: Локальная разработка

**Требования:**
- Python 3.10 или 3.11
- Git

**Шаги:**

1. Клонируйте и настройте:
   ```bash
   git clone https://github.com/cucurbitapepo/medical-xray-analysis.git
   cd medical-xray-analysis
   python -m venv .venv
   source .venv/bin/activate  # Для Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Создайте файл `.env` (см. раздел [Конфигурация](#конфигурация)).

3. Поместите обученные веса модели в `models/best_model.pth`.

4. Откройте **два отдельных терминала**:

   **Терминал 1: Запуск API**
   ```bash
   uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
   ```

   **Терминал 2: Запуск UI**
   ```bash
   python src/gradio_app.py
   ```

5. Откройте браузер по адресу `http://localhost:7860`.

---

## Конфигурация

Все настройки, зависящие от окружения, управляются через файл `.env` в корне проекта.

### Пример `.env`

```env
# Настройки backend
BACKEND_HOST_INTERNAL=backend
BACKEND_HOST_EXTERNAL=localhost
BACKEND_PORT=8000

# Настройки frontend
FRONTEND_HOST=0.0.0.0
FRONTEND_PORT=7860

# Модель
MODEL_PATH=models/best_model.pth
MC_DROPOUT_SAMPLES=5

# CORS (список разрешённых origin через запятую в формате JSON)
CORS_ORIGINS=["http://localhost:7860","http://127.0.0.1:7860"]
CORS_ALLOW_CREDENTIALS=true
CORS_ALLOW_METHODS=["GET","POST","PUT","DELETE","OPTIONS"]
CORS_ALLOW_HEADERS=["*"]
```

### Справочник переменных

| Переменная               | Описание | По умолчанию |
|--------------------------|----------|--------------|
| `BACKEND_HOST_<>`        | Имя хоста backend (`backend` в Docker, `localhost` локально) | - |
| `BACKEND_PORT`           | Порт backend | `8000` |
| `FRONTEND_HOST`          | Адрес привязки frontend | `0.0.0.0` |
| `FRONTEND_PORT`          | Порт frontend | `7860` |
| `MODEL_PATH`             | Путь к весам модели | `models/best_model.pth` |
| `MC_DROPOUT_SAMPLES`     | Количество проходов MC Dropout по умолчанию | `5` |
| `CORS_ORIGINS`           | JSON-массив разрешённых origin | - |
| `CORS_ALLOW_CREDENTIALS` | Разрешить credentials в CORS | `true` |
| `CORS_ALLOW_METHODS`     | JSON-массив разрешённых HTTP-методов | - |
| `CORS_ALLOW_HEADERS`     | JSON-массив разрешённых заголовков | - |

**Важно:** Поля без значений по умолчанию являются **обязательными**. Приложение не запустится, если они отсутствуют в `.env`.

---

## Технические заметки

### Реализация MC Dropout

Реализация MC Dropout следует каноническому подходу Gal & Ghahramani (2016). Критически важная деталь реализации: **в train-режим переключаются только слои Dropout**, тогда как BatchNorm остаётся в eval-режиме. Наивный вызов `model.train()` испортил бы накопленные статистики BatchNorm на инференсе одного снимка, необратимо ухудшив качество модели до перезапуска.

### ROI-кроппинг (опционально)

Пайплайн включает опциональный модуль эвристической сегментации лёгких (`crop_to_lungs`) на основе порога Оцу и морфологических операций. По умолчанию **отключён** для скорости инференса, но может быть включён в `src/ml/pipeline.py` для улучшения локализации Grad-CAM на нестандартных рентгенах (с чёрными рамками, маркерами и т.д.).

### Архитектура Lazy Loading

Тяжёлые данные (base64-тепловые карты и исходные изображения) подгружаются по требованию через endpoint `/task/{task_id}/detail/{filename}`, что предотвращает переполнение памяти браузера при пакетной обработке сотен снимков.

---

## Дорожная карта

- [x] **v1.0.0:** Базовая классификация, Grad-CAM, MC Dropout, пакетная обработка, Lazy Loading UI.
- [x] **v1.1.0:** Контейнеризация (Docker + Docker Compose), конфигурация через окружение, health checks, исправление BatchNorm в MC Dropout, модуль ROI-кроппинга.
- [ ] **v1.2.0:** Расширенная поддержка DICOM (извлечение и использование метаданных: возраст, проекция).
- [ ] **v1.3.0:** Генерация структурированного текстового отчёта для врача.
- [ ] **v2.0.0:** MLOps: детекция дрейфа данных, персистентное хранилище задач (Redis/PostgreSQL), поддержка GPU.

---

## Лицензия и отказ от ответственности

Проект распространяется в исследовательских и образовательных целях. Не является сертифицированным медицинским изделием и не заменяет профессиональную медицинскую диагностику или экспертизу квалифицированного врача.