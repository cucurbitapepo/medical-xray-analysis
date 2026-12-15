import gradio as gr
import requests
import io
import time as time_module
import numpy as np
import zipfile
from PIL import Image
from ui.report_renderer import render_summary_report
from pydantic import ConfigDict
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
    frontend_host: str
    frontend_port: int

settings = Settings()

API_URL_SINGLE = f"http://{settings.backend_host_internal}:{settings.backend_port}/predict"
API_URL_BATCH = f"http://{settings.backend_host_internal}:{settings.backend_port}/predict-batch"
API_URL_TASK_SUMMARY = f"http://{settings.backend_host_internal}:{settings.backend_port}/task"


def _get_btn_state(running: bool):
    if running:
        return gr.update(interactive=False, variant="secondary", value="⏳ Обработка...")
    else:
        return gr.update(interactive=True, variant="primary", value="🚀 Запустить обработку")


def update_preview(filepath):
    if filepath is None:
        return None

    try:
        if filepath.lower().endswith('.dcm'):
            import pydicom
            dicom_data = pydicom.dcmread(filepath)
            pixel_array = dicom_data.pixel_array

            if pixel_array.dtype != np.uint8:
                pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min()) * 255
                pixel_array = pixel_array.astype(np.uint8)

            if len(pixel_array.shape) == 2:
                pixel_array = np.stack([pixel_array] * 3, axis=-1)

            return pixel_array

        else:
            image = Image.open(filepath).convert('RGB')
            return np.array(image)

    except Exception as e:
        print(f"[WARNING] Не удалось создать предпросмотр: {e}")
        return None


def analyze_single_xray(filepath, mc_enabled: bool, mc_samples: int):
    if filepath is None:
        return "Загрузите файл", None, None, None

    try:
        with open(filepath, 'rb') as f:
            image_bytes = f.read()

        if filepath.lower().endswith('.png'):
            content_type = 'image/png'
        elif filepath.lower().endswith(('.jpg', '.jpeg')):
            content_type = 'image/jpeg'
        elif filepath.lower().endswith('.dcm'):
            content_type = 'application/dicom'
        else:
            content_type = 'application/octet-stream'

        files = {'file': (filepath.split('\\')[-1].split('/')[-1], image_bytes, content_type)}
        params = {'mc_dropout_samples': mc_samples if mc_enabled else 0}

        response = requests.post(API_URL_SINGLE, files=files, params=params)
        response.raise_for_status()
        result = response.json()

        heatmap_image = None
        if 'heatmap_base64' in result and result['heatmap_base64']:
            import base64
            heatmap_bytes = base64.b64decode(result['heatmap_base64'])
            heatmap_image = Image.open(io.BytesIO(heatmap_bytes))

        output_text = f"Диагноз: {result['prediction']}\nУверенность: {result['confidence']:.2%}"
        if result.get('uncertainty') is not None and result.get('uncertainty') > 0:
            output_text += f"\nНеопределенность: {result['uncertainty']:.4f}"
        if result.get('warning'):
            output_text += f"\n{result['warning']}"

        return output_text, heatmap_image, result['probabilities'], result.get('inference_time_ms', 0)
    except Exception as e:
        return f"Ошибка: {str(e)}", None, None, None


def analyze_multiple_files(files, mc_enabled: bool, mc_samples: int):
    if not files:
        yield render_summary_report("", [], 0, 0), _get_btn_state(False)
        return

    try:
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for file in files:
                with open(file.name, 'rb') as f:
                    filename = file.name.split('\\')[-1].split('/')[-1]
                    zip_file.writestr(filename, f.read())
        zip_buffer.seek(0)

        files_dict = {'file': ('batch.zip', zip_buffer, 'application/zip')}
        params = {'mc_dropout_samples': mc_samples if mc_enabled else 0}

        response = requests.post(API_URL_BATCH, files=files_dict, params=params)
        response.raise_for_status()
        task_id = response.json()['task_id']

        status_resp = requests.get(f"{API_URL_TASK_SUMMARY}/{task_id}/summary")
        total_files = status_resp.json().get('total_files', len(files))

        initial_html = render_summary_report(task_id, [], total_files, 0.0)

        yield initial_html, _get_btn_state(True)

        while True:
            try:
                status_resp = requests.get(f"{API_URL_TASK_SUMMARY}/{task_id}/summary")
                data = status_resp.json()

                if data['status'] == 'completed':
                    yield gr.update(), _get_btn_state(False)
                    break
                elif data['status'] == 'failed':
                    yield gr.update(), _get_btn_state(False)
                    break
                else:
                    yield gr.update(), gr.update()

                time_module.sleep(1)
            except Exception as e:
                print(f"[WARNING] Polling error: {e}")
                yield gr.update(), _get_btn_state(False)
                break

    except Exception as e:
        yield render_summary_report("", [{"filename": "System", "status": "error", "error": str(e)}], 0,
                                    0), _get_btn_state(False)


def analyze_batch_xray(zip_file, mc_enabled: bool, mc_samples: int):
    if zip_file is None:
        yield render_summary_report("", [], 0, 0), _get_btn_state(False)
        return

    try:
        with open(zip_file.name, 'rb') as f:
            files = {'file': ('batch.zip', f.read(), 'application/zip')}
            params = {'mc_dropout_samples': mc_samples if mc_enabled else 0}

            response = requests.post(API_URL_BATCH, files=files, params=params)
            response.raise_for_status()
            task_id = response.json()['task_id']

            status_resp = requests.get(f"{API_URL_TASK_SUMMARY}/{task_id}/summary")
            total_files = status_resp.json().get('total_files', 0)

            initial_html = render_summary_report(task_id, [], total_files, 0.0)
            yield initial_html, _get_btn_state(True)

            while True:
                try:
                    status_resp = requests.get(f"{API_URL_TASK_SUMMARY}/{task_id}/summary")
                    data = status_resp.json()

                    if data['status'] == 'completed':
                        yield gr.update(), _get_btn_state(False)
                        break
                    elif data['status'] == 'failed':
                        yield gr.update(), _get_btn_state(False)
                        break
                    else:
                        yield gr.update(), gr.update()

                    time_module.sleep(1)
                except Exception as e:
                    print(f"[WARNING] Polling error: {e}")
                    yield gr.update(), _get_btn_state(False)
                    break

    except Exception as e:
        yield render_summary_report("", [{"filename": "System", "status": "error", "error": str(e)}], 0,
                                    0), _get_btn_state(False)


# ==========================================
# JavaScript
# ==========================================
custom_js = f"""
window.medvisionTasks = window.medvisionTasks || {{}};

function getTaskState(taskId) {{
    if (!window.medvisionTasks[taskId]) {{
        window.medvisionTasks[taskId] = {{
            isProcessing: false,
            processedFilenames: new Set(),
            pollTimeout: null
        }};
    }}
    return window.medvisionTasks[taskId];
}}

window.loadDetails = function(summaryEl, taskId) {{
    if (!summaryEl || !taskId) return;
    const detailsEl = summaryEl.parentElement;
    const contentDiv = detailsEl.querySelector('.detail-content');
    if (!contentDiv) return;

    const filename = contentDiv.getAttribute('data-filename');
    if (contentDiv.getAttribute('data-loaded') === 'true' || contentDiv.getAttribute('data-loaded') === 'loading') return;

    contentDiv.setAttribute('data-loaded', 'loading');
    const spinner = contentDiv.querySelector('.loading-spinner');
    if (spinner) spinner.style.display = 'flex';

    const url = `http://{settings.backend_host_external}:{settings.backend_port}/task/${{taskId}}/detail/${{encodeURIComponent(filename)}}`;

    fetch(url)
        .then(res => {{
            if (!res.ok) throw new Error(`HTTP ${{res.status}}`);
            return res.json();
        }})
        .then(data => {{
            let htmlString = '';
            if (data.error) {{
                htmlString = `<div class="error-text">❌ ${{data.error}}</div>`;
            }} else {{
                const warningHtml = data.warning ? `<div class="warning-text">⚠️ ${{data.warning}}</div>` : '';
                const uncertaintyHtml = data.uncertainty && data.uncertainty > 0 ? `<div class="prob-row"><span>📊 Неопределённость:</span><b>${{data.uncertainty.toFixed(4)}}</b></div>` : '';
                htmlString = `${{warningHtml}}
                    <div class="prob-row"><span>✅ НОРМА:</span><b style="color: var(--badge-normal-text)">${{(data.probabilities.NORMAL * 100).toFixed(2)}}%</b></div>
                    <div class="prob-row"><span>🔴 ПНЕВМОНИЯ:</span><b style="color: var(--badge-pneumonia-text)">${{(data.probabilities.PNEUMONIA * 100).toFixed(2)}}%</b></div>
                    <div class="prob-row"><span>⏱️ Время:</span><b>${{data.inference_time_ms}} мс</b></div>
                    ${{uncertaintyHtml}}
                    <div class="images-row">
                        <div class="image-block"><div class="image-label">📷 Исходный</div><img src="data:image/png;base64,${{data.original_image_base64}}" class="image-img"></div>
                        <div class="image-block"><div class="image-label">🔥 Heatmap</div><img src="data:image/png;base64,${{data.heatmap_base64}}" class="image-img"></div>
                    </div>`;
            }}
            contentDiv.innerHTML = htmlString;
            contentDiv.setAttribute('data-loaded', 'true');
        }})
        .catch(err => {{
            contentDiv.innerHTML = `<div class="error-text">❌ Ошибка: ${{err.message}}</div>`;
            contentDiv.setAttribute('data-loaded', 'false');
        }});
}}

window.collapseAllDetails = function(btnElement) {{
    const root = btnElement ? btnElement.closest('.report-container') : document;
    const container = root.querySelector('.results-container');
    if (container) {{
        container.querySelectorAll('details').forEach(el => {{
            el.removeAttribute('open');
            const c = el.querySelector('.detail-content');
            if (c) {{
                c.setAttribute('data-loaded', 'false');
            }}
        }});
    }}
}}

async function pollAndUpdate(taskId, rootElement) {{
    const state = getTaskState(taskId);
    if (!state.isProcessing) return;

    if (!rootElement || rootElement.getAttribute('data-task-id') !== taskId) {{
        state.isProcessing = false;
        if (state.pollTimeout) clearTimeout(state.pollTimeout);
        return;
    }}

    try {{
        const res = await fetch(`http://{settings.backend_host_external}:{settings.backend_port}/task/${{taskId}}/summary`);
        const data = await res.json();

        const statTotal = rootElement.querySelector('.stat-total');
        const statProcessed = rootElement.querySelector('.stat-processed');
        const statTime = rootElement.querySelector('.stat-time');
        const statNormal = rootElement.querySelector('.stat-normal');
        const statPneumonia = rootElement.querySelector('.stat-pneumonia');
        const statReview = rootElement.querySelector('.stat-review');
        const container = rootElement.querySelector('.results-container');

        if (statTotal) statTotal.textContent = data.total_files;
        if (statProcessed) statProcessed.textContent = data.total_processed;
        if (statTime) statTime.textContent = (data.total_time_ms / 1000).toFixed(1) + ' сек';

        let normalCount = 0, pneumoniaCount = 0, reviewCount = 0;

        data.summary.forEach(item => {{
            if (!state.processedFilenames.has(item.filename)) {{
                state.processedFilenames.add(item.filename);

                if (item.status === 'completed') {{
                    if (item.prediction === 'NORMAL') normalCount++;
                    else pneumoniaCount++;
                    if (item.has_warning) reviewCount++;
                }}

                const badgeClass = item.prediction === 'NORMAL' ? 'badge-normal' : 'badge-pneumonia';
                const icon = item.prediction === 'NORMAL' ? '✅' : '⚠️';
                const conf = (item.confidence * 100).toFixed(0);
                const safeId = item.filename.replace(/[^a-zA-Z0-9]/g, '_');
                const warningMarker = item.has_warning ? '<span style="margin-left:8px;font-size:1.1em;" title="Требуется осмотр врача">👁️</span>' : '';

                const cardHTML = `
                <div class="item-card" id="card-${{safeId}}">
                    <details>
                        <summary class="item-header" onclick="window.loadDetails(this, '${{taskId}}')">
                            <span class="filename">${{item.filename}}</span>
                            <span>
                                <span class="badge ${{badgeClass}}">${{icon}} ${{item.prediction}} (${{conf}}%)</span>
                                ${{warningMarker}}
                            </span>
                        </summary>
                        <div class="detail-content" data-filename="${{item.filename}}" data-loaded="false">
                            <div class="loading-spinner" style="display:flex"><div class="spinner"></div><span>⏳ Загрузка...</span></div>
                        </div>
                    </details>
                </div>`;

                if (container) container.insertAdjacentHTML('beforeend', cardHTML);
            }} else {{
                if (item.status === 'completed') {{
                    if (item.prediction === 'NORMAL') normalCount++;
                    else pneumoniaCount++;
                    if (item.has_warning) reviewCount++;
                }}
            }}
        }});

        if (statNormal) statNormal.textContent = normalCount;
        if (statPneumonia) statPneumonia.textContent = pneumoniaCount;
        if (statReview) statReview.textContent = reviewCount;

        if (data.status === 'completed' || data.status === 'failed') {{
            state.isProcessing = false;
            if (state.pollTimeout) clearTimeout(state.pollTimeout);
        }} else {{
            state.pollTimeout = setTimeout(() => pollAndUpdate(taskId, rootElement), 1000);
        }}
    }} catch (e) {{
        console.error("Polling error:", e);
        state.pollTimeout = setTimeout(() => pollAndUpdate(taskId, rootElement), 2000);
    }}
}}

const observer = new MutationObserver((mutations) => {{
    const roots = document.querySelectorAll('.report-container[data-task-id]');
    roots.forEach(root => {{
        const taskId = root.getAttribute('data-task-id');
        if (taskId && !root.dataset.initialized) {{
            root.dataset.initialized = 'true';
            const state = getTaskState(taskId);

            state.isProcessing = true;
            state.processedFilenames.clear();
            if (state.pollTimeout) clearTimeout(state.pollTimeout);

            const container = root.querySelector('.results-container');
            if (container) container.innerHTML = '';

            const statProcessed = root.querySelector('.stat-processed');
            const statNormal = root.querySelector('.stat-normal');
            const statPneumonia = root.querySelector('.stat-pneumonia');
            const statReview = root.querySelector('.stat-review');

            if (statProcessed) statProcessed.textContent = '0';
            if (statNormal) statNormal.textContent = '0';
            if (statPneumonia) statPneumonia.textContent = '0';
            if (statReview) statReview.textContent = '0';

            setTimeout(() => pollAndUpdate(taskId, root), 500);
        }}
    }});
}});

observer.observe(document.body, {{ 
    childList: true, 
    subtree: true, 
    attributes: true, 
    attributeFilter: ['data-task-id'] 
}});
"""

with gr.Blocks(title="MedVision X-Ray Analyzer") as demo:
    gr.Markdown("# 🩺 MedVision: Анализ рентгеновских снимков")
    gr.Markdown("Интеллектуальная система поддержки принятия врачебных решений с Explainable AI (Grad-CAM).")

    with gr.Tabs():
        with gr.TabItem("🔍 Одиночный анализ"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.File(
                        label="Рентгеновский снимок (JPG, PNG или DICOM)",
                        file_types=[".jpg", ".jpeg", ".png", ".dcm"],
                        type="filepath"
                    )
                    preview_image = gr.Image(
                        label="Предпросмотр",
                        type="numpy",
                        interactive=False
                    )
                    single_mc_enabled = gr.Checkbox(label="Включить оценку неопределённости (MC Dropout)", value=False)
                    single_mc_slider = gr.Slider(minimum=2, maximum=25, step=1, value=5, label="Количество проходов",
                                                 interactive=False)
                    analyze_btn = gr.Button("Анализировать", variant="primary")
                with gr.Column():
                    prediction_output = gr.Textbox(label="Результат анализа", lines=5)
                    heatmap_output = gr.Image(label="Тепловая карта (Grad-CAM)")
                    with gr.Accordion("Детали", open=False):
                        probabilities_output = gr.JSON(label="Вероятности классов")
                        time_output = gr.Number(label="Время обработки (мс)")

            image_input.change(
                fn=update_preview,
                inputs=[image_input],
                outputs=[preview_image]
            )

            single_mc_enabled.change(fn=lambda x: gr.update(interactive=x), inputs=[single_mc_enabled],
                                     outputs=[single_mc_slider])

            analyze_btn.click(
                fn=analyze_single_xray,
                inputs=[image_input, single_mc_enabled, single_mc_slider],
                outputs=[prediction_output, heatmap_output, probabilities_output, time_output]
            )

        with gr.TabItem("📦 Пакетная обработка (ZIP)"):
            gr.Markdown("Загрузите ZIP-архив со снимками. Система обработает их в фоновом режиме.")
            with gr.Row():
                with gr.Column(scale=1):
                    batch_btn = gr.Button("🚀 Запустить обработку", variant="primary")
                    batch_mc_enabled = gr.Checkbox(label="Включить оценку неопределённости (MC Dropout)", value=False)
                    batch_mc_slider = gr.Slider(minimum=2, maximum=25, step=1, value=5, label="Количество проходов",
                                                interactive=False)
                    zip_input = gr.File(label="ZIP-архив со снимками", file_types=[".zip"])
                with gr.Column(scale=2):
                    batch_html_output = gr.HTML(label="Интерактивный отчёт")

            batch_mc_enabled.change(fn=lambda x: gr.update(interactive=x), inputs=[batch_mc_enabled],
                                    outputs=[batch_mc_slider])

            batch_btn.click(
                fn=analyze_batch_xray,
                inputs=[zip_input, batch_mc_enabled, batch_mc_slider],
                outputs=[batch_html_output, batch_btn]
            )

        with gr.TabItem("📁 Множественная загрузка"):
            gr.Markdown("Загрузите несколько снимков одновременно (JPG, PNG, DICOM).")
            with gr.Row():
                with gr.Column(scale=1):
                    multi_btn = gr.Button("🚀 Запустить обработку", variant="primary")
                    multi_mc_enabled = gr.Checkbox(label="Включить оценку неопределённости (MC Dropout)", value=False)
                    multi_mc_slider = gr.Slider(minimum=2, maximum=25, step=1, value=5, label="Количество проходов",
                                                interactive=False)
                    files_input = gr.File(label="Выберите файлы", file_count="multiple",
                                          file_types=[".jpg", ".jpeg", ".png", ".dcm"])
                with gr.Column(scale=2):
                    multi_html_output = gr.HTML(label="Интерактивный отчёт")

            multi_mc_enabled.change(fn=lambda x: gr.update(interactive=x), inputs=[multi_mc_enabled],
                                    outputs=[multi_mc_slider])

            multi_btn.click(
                fn=analyze_multiple_files,
                inputs=[files_input, multi_mc_enabled, multi_mc_slider],
                outputs=[multi_html_output, multi_btn]
            )

    gr.Markdown("---")
    gr.Markdown(
        "**Примечание:** Этот инструмент является исследовательским прототипом и не заменяет профессиональную медицинскую диагностику.")

if __name__ == "__main__":
    demo.launch(
        server_name=settings.frontend_host,
        server_port=settings.frontend_port,
        theme=gr.themes.Soft(),
        js=custom_js
    )