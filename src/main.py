import io
import uuid
import zipfile
import time
from typing import Dict, Any, List
from fastapi import FastAPI, File, UploadFile, HTTPException, Query, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from src.ml.pipeline import ChestXRayPipeline
from pydantic import ConfigDict, field_validator
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    model_config = ConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    backend_host_internal: str
    backend_host_external: str
    backend_port: int
    model_path: str
    mc_dropout_samples: int

    cors_origins: list[str]
    cors_allow_credentials: bool
    cors_allow_methods: list[str]
    cors_allow_headers: list[str]

settings = Settings()

app = FastAPI(
    title="MedVision X-Ray API",
    description="API для анализа рентгеновских снимков с Explainable AI и пакетной обработкой",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=settings.cors_allow_methods,
    allow_headers=settings.cors_allow_headers,
)

pipeline: ChestXRayPipeline = None

# might change to redis or postgresql in the future
task_store: Dict[str, Dict[str, Any]] = {}


@app.on_event("startup")
async def startup_event():
    global pipeline
    print(f"Загрузка модели из {settings.model_path}...")
    pipeline = ChestXRayPipeline(
        model_path=settings.model_path,
        device="cpu",
        mc_dropout_samples=settings.mc_dropout_samples
    )
    print("Модель успешно загружена!")

def process_batch_task(task_id: str, zip_bytes: bytes, mc_dropout_samples: int):
    task_store[task_id]["status"] = "processing"
    use_mc_dropout = mc_dropout_samples > 0

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zip_ref:
            file_infos = [f for f in zip_ref.infolist()
                          if not f.is_dir() and not f.filename.startswith('__MACOSX')
                          and f.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.dcm'))]

            total = len(file_infos)
            task_store[task_id]["total_files"] = total
            task_store[task_id]["summary"] = []
            task_store[task_id]["details"] = {}

            for idx, file_info in enumerate(file_infos):
                image_bytes = zip_ref.read(file_info.filename)
                start_time = time.perf_counter()

                try:
                    full_result = pipeline.predict(
                        image_bytes,
                        use_mc_dropout=use_mc_dropout,
                        mc_dropout_samples=mc_dropout_samples
                    )
                    inference_time = round((time.perf_counter() - start_time) * 1000, 2)

                    filename = file_info.filename

                    task_store[task_id]["summary"].append({
                        "filename": filename,
                        "prediction": full_result["prediction"],
                        "confidence": full_result["confidence"],
                        "has_warning": bool(full_result.get("warning")),
                        "status": "completed"
                    })

                    full_result["filename"] = filename
                    full_result["inference_time_ms"] = inference_time
                    task_store[task_id]["details"][filename] = full_result

                except Exception as e:
                    task_store[task_id]["summary"].append({
                        "filename": filename,
                        "status": "error",
                        "error": str(e)
                    })
                    task_store[task_id]["details"][filename] = {"filename": filename, "error": str(e)}

                task_store[task_id]["total_processed"] = idx + 1
                task_store[task_id]["total_time_ms"] = task_store[task_id].get("total_time_ms", 0) + inference_time

        task_store[task_id]["status"] = "completed"

    except Exception as e:
        task_store[task_id]["status"] = "failed"
        task_store[task_id]["error"] = str(e)


@app.get("/")
async def root():
    return {"message": "MedVision API v2.0 is running. Use lazy-loading endpoints."}

@app.get("/health")
async def health_check():
    if pipeline is not None:
        return {"status": "healthy", "model_loaded": True}
    return {"status": "unhealthy", "model_loaded": False}


# ==========================================
# endpoints
# ==========================================
@app.post("/predict")
async def predict_xray(
        file: UploadFile = File(...),
        mc_dropout_samples: int = Query(0, ge=0, le=25, description="Количество проходов MC Dropout (0 = отключено)")
):
    """single-file prediction"""
    allowed_types = ["image/jpeg", "image/png", "image/jpg", "application/dicom", "application/octet-stream"]
    if file.content_type not in allowed_types and not file.filename.lower().endswith('.dcm'):
        raise HTTPException(status_code=400, detail="Неподдерживаемый формат файла.")

    try:
        image_bytes = await file.read()
        start_time = time.perf_counter()

        result = pipeline.predict(
            image_bytes,
            use_mc_dropout=(mc_dropout_samples > 0),
            mc_dropout_samples=mc_dropout_samples
        )

        result["inference_time_ms"] = round((time.perf_counter() - start_time) * 1000, 2)
        result["mc_dropout_enabled"] = mc_dropout_samples > 0
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка обработки: {str(e)}")

@app.post("/predict-batch")
async def predict_batch(
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        mc_dropout_samples: int = Query(0, ge=0, le=25, description="Количество проходов MC Dropout (0 = отключено)")
):
    if not file.filename.lower().endswith('.zip'):
        raise HTTPException(status_code=400, detail="Требуется файл в формате .zip")

    task_id = str(uuid.uuid4())
    task_store[task_id] = {
        "status": "queued",
        "total_files": 0,
        "total_processed": 0,
        "summary": [],
        "details": {},
        "mc_dropout_samples": mc_dropout_samples
    }

    zip_bytes = await file.read()
    background_tasks.add_task(process_batch_task, task_id, zip_bytes, mc_dropout_samples)

    return {"task_id": task_id, "status": "queued"}


@app.get("/task/{task_id}/summary")
async def get_task_summary(task_id: str):
    """does not return base64 strings"""
    if task_id not in task_store:
        raise HTTPException(status_code=404, detail="Задача не найдена")

    task = task_store[task_id]
    return {
        "status": task["status"],
        "total_files": task.get("total_files", 0),
        "total_processed": task.get("total_processed", 0),
        "total_time_ms": task.get("total_time_ms", 0),
        "summary": task.get("summary", []),
        "error": task.get("error")
    }


@app.get("/task/{task_id}/detail/{filename:path}")
async def get_task_detail(task_id: str, filename: str):
    """returns base64 string and other data for a particular filename"""
    if task_id not in task_store:
        raise HTTPException(status_code=404, detail="Задача не найдена")

    task = task_store[task_id]
    details = task.get("details", {})

    import urllib.parse
    decoded_filename = urllib.parse.unquote(filename)

    if decoded_filename not in details:
        raise HTTPException(status_code=404, detail="Детали для этого файла не найдены")

    return details[decoded_filename]


@app.delete("/task/{task_id}")
async def delete_task(task_id: str):
    if task_id in task_store:
        del task_store[task_id]
        return {"message": "Task deleted"}
    raise HTTPException(status_code=404, detail="Task not found")