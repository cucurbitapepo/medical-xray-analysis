from pathlib import Path
from jinja2 import Environment, FileSystemLoader
from typing import List

TEMPLATES_DIR = Path(__file__).parent


def get_filename_from_path(filepath: str) -> str:
    if '\\' in filepath:
        return filepath.split('\\')[-1]
    elif '/' in filepath:
        return filepath.split('/')[-1]
    return filepath


def render_summary_report(task_id: str, summary: List[dict], total_files: int = 0, total_time_ms: float = 0.0) -> str:
    if not summary and total_files == 0:
        return "<p style='text-align:center; color: #9ca3af;'>Нет данных для отображения.</p>"

    env = Environment(loader=FileSystemLoader(TEMPLATES_DIR))
    template = env.get_template('summary_template.html')

    normalized_summary = []
    for item in summary:
        item_copy = dict(item)
        item_copy['filename'] = get_filename_from_path(item.get('filename', 'Unknown'))
        normalized_summary.append(item_copy)

    return template.render(
        task_id=task_id,
        summary=normalized_summary,
        total_files=total_files,
        total_time_ms=total_time_ms
    )


def render_progress(current: int, total: int) -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES_DIR))
    template = env.get_template('progress_template.html')
    percent = round(current / total * 100) if total > 0 else 0
    return template.render(
        current=current, total=total, percent=percent,
        processed=current, remaining=total - current
    )