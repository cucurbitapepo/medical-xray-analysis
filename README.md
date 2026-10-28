# MedVision: Chest X-Ray Analysis System

---

## EN

---

**Version:** 1.0.0 (MVP)  
**Status:** Research Prototype  

An intelligent Clinical Decision Support System (CDSS) for the analysis of chest X-ray scans. The system performs binary classification (Normal vs. Pneumonia), provides Explainable AI (XAI) insights via Grad-CAM heatmaps, and estimates prediction uncertainty using MC Dropout.

## Key Features
- **Explainable AI (XAI):** Visualization of model attention regions using Grad-CAM to support clinical interpretation.
- **Uncertainty Estimation:** MC Dropout mode to identify ambiguous scans that require mandatory physician review.
- **Batch Processing:** Support for ZIP archives and multiple file uploads (JPG, PNG, DICOM) with asynchronous backend processing and incremental frontend updates.
- **Resource Efficiency:** Lazy Loading architecture prevents browser memory exhaustion when analyzing hundreds of scans by fetching heavy data (heatmaps) on demand.

## Dataset
The model was trained and validated on the following open-source dataset:
- **Name:** Chest X-Ray Images (Pneumonia)
- **Author:** Paul Mooney
- **Link:** [Kaggle Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

## Architecture
- **ML Backend:** PyTorch (ResNet18 with Transfer Learning), `pytorch-grad-cam`, `pydicom`.
- **API:** FastAPI (asynchronous REST API with background task execution).
- **Frontend:** Gradio (interactive web interface with custom HTML/JS for incremental, non-blocking DOM rendering).

## Quick Start

### 1. Prerequisites
- Python 3.10 or 3.11
- Git

### 2. Installation
```bash
# Clone the repository
git clone <YOUR_REPOSITORY_URL>
cd medical-xray-analysis

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Data and Model Preparation
1. Download the dataset from Kaggle and extract it to `data/raw/chest_xray/`. The directory structure must contain: `train/`, `val/`, and `test/`.
2. Train the model by executing the `notebooks/02_training_pipeline.ipynb` notebook.
3. Ensure the trained weights file `best_model.pth` is saved in the `models/` directory.

### 4. Running the Application
Open **two separate terminals** in the project root directory:

**Terminal 1: Start the API**
```bash
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2: Start the UI**
```bash
python src/gradio_app.py
```
Open your browser and navigate to: `http://localhost:7860`

## Production Configuration

Version 1.0.0 contains settings optimized for local development. Before deploying to a production server, the following adjustments are required:

1. **CORS Policy:** In `src/main.py`, replace `allow_origins=["*"]` with the specific frontend domain (e.g., `["https://medvision.example.com"]`).
2. **Host Configuration:** Replace hardcoded `http://127.0.0.1:8000` URLs in `src/gradio_app.py` with the actual production API endpoint.
3. **Environment Variables:** It is highly recommended to manage model paths, hosts, and ports via a `.env` file using a library like `pydantic-settings`.
4. **Task Storage:** The current `src/main.py` uses an in-memory dictionary (`task_store`). For production, this must be replaced with a persistent store like Redis or PostgreSQL.

## Roadmap
- [x] **v1.0.0:** Baseline classification, Grad-CAM, MC Dropout, batch processing, Lazy Loading UI.
- [ ] **v1.1.0:** ROI Cropping (lung segmentation to eliminate shortcut learning on image artifacts).
- [ ] **v1.2.0:** Advanced DICOM support (extraction and utilization of metadata: patient age, view position).
- [ ] **v1.3.0:** Automated generation of structured clinical text reports.
- [ ] **v2.0.0:** MLOps: Implementation of Data Drift Detection and full containerization (Docker + Docker Compose).

## License and Disclaimer
This project is distributed for research and educational purposes only. It is not a certified medical device and does not replace professional medical diagnosis or the expertise of a qualified physician.

---

## RU

---

**Версия:** 1.0.0 (MVP)  
**Статус:** Исследовательский прототип  

Интеллектуальная система поддержки принятия врачебных решений (CDSS) для анализа рентгеновских снимков. Система выполняет бинарную классификацию (Норма / Пневмония), предоставляет объяснимый ИИ (Explainable AI) через тепловые карты Grad-CAM и оценивает неопределенность предсказаний с помощью MC Dropout.

## Ключевые возможности
- **Explainable AI (XAI):** Визуализация областей интереса модели с помощью Grad-CAM.
- **Оценка неопределенности:** Режим MC Dropout для выявления снимков, требующих обязательного осмотра врачом.
- **Пакетная обработка:** Поддержка загрузки ZIP-архивов и множественных файлов (JPG, PNG, DICOM) с асинхронной обработкой и инкрементальным обновлением UI.
- **Экономия ресурсов:** Архитектура Lazy Loading (подгрузка тяжелых данных по требованию) предотвращает переполнение памяти браузера при анализе сотен снимков.

## Использованный датасет
Для обучения и валидации модели использован открытый датасет:
- **Название:** Chest X-Ray Images (Pneumonia)
- **Автор:** Paul Mooney
- **Ссылка:** [Kaggle Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

## Архитектура
- **ML Backend:** PyTorch (ResNet18 с Transfer Learning), `pytorch-grad-cam`, `pydicom`.
- **API:** FastAPI (асинхронный REST API с фоновыми задачами через `BackgroundTasks`).
- **Frontend:** Gradio (интерактивный веб-интерфейс с кастомным HTML/JS для инкрементального рендеринга).

## Быстрый старт

### 1. Требования
- Python 3.10 или 3.11
- Git

### 2. Установка
```bash
# Клонируйте репозиторий
git clone <URL_ВАШЕГО_РЕПОЗИТОРИЯ>
cd medical-xray-analysis

# Создайте и активируйте виртуальное окружение
python -m venv .venv
source .venv/bin/activate  # Для Windows: .venv\Scripts\activate

# Установите зависимости
pip install -r requirements.txt
```

### 3. Подготовка данных и модели
1. Скачайте датасет с Kaggle и распакуйте его в папку `data/raw/chest_xray/`. Структура должна быть: `train/`, `val/`, `test/`.
2. Обучите модель, запустив ноутбук `notebooks/02_training_pipeline.ipynb`.
3. Убедитесь, что файл весов `best_model.pth` сохранен в папке `models/`.

### 4. Запуск приложения
Откройте **два** отдельных терминала в корне проекта:

**Терминал 1: Запуск API**
```bash
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

**Терминал 2: Запуск UI**
```bash
python src/gradio_app.py
```
Откройте браузер по адресу: `http://localhost:7860`

## Конфигурация и переход в Production

Текущая версия (1.0.0) содержит настройки, оптимизированные для локальной разработки. Перед развертыванием на сервере необходимо:

1. **CORS:** В файле `src/main.py` параметр `allow_origins=["*"]` следует заменить на конкретный домен фронтенда (например, `["https://medvision.example.com"]`).
2. **Хосты:** Заменить `http://127.0.0.1:8000` в `src/gradio_app.py` на реальный URL вашего API-сервера.
3. **Переменные окружения:** Рекомендуется вынести пути к модели, хосты и порты в файл `.env` с использованием библиотеки `pydantic-settings`.
4. **Хранилище задач:** В `src/main.py` используется in-memory словарь `task_store`. Для продакшена его стоит заменить на Redis или PostgreSQL.

## Дорожная карта (Roadmap)
- [x] **v1.0.0:** Базовая классификация, Grad-CAM, MC Dropout, пакетная обработка, Lazy Loading UI.
- [ ] **v1.1.0:** ROI Cropping (сегментация легких для устранения shortcut learning на артефактах снимка).
- [ ] **v1.2.0:** Расширенная поддержка DICOM (извлечение и использование метаданных: возраст, проекция).
- [ ] **v1.3.0:** Генерация структурированного текстового отчета для врача.
- [ ] **v2.0.0:** MLOps: внедрение Data Drift Detection и полная контейнеризация (Docker + Docker Compose).

## Лицензия
Проект распространяется в исследовательских целях. Не является медицинским изделием и не заменяет профессиональную диагностику.
```