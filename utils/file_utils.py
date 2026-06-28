"""上传文件保存、目录初始化和安全路径处理。"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from werkzeug.utils import secure_filename


IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
LABEL_EXTENSIONS = {"txt"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_LABEL_BYTES = 1024 * 1024


def ensure_project_directories(base_dir: Path) -> dict[str, Path]:
    """创建运行所需目录，并返回统一路径映射。"""
    paths = {
        "models": base_dir / "models",
        "uploads": base_dir / "static" / "uploads",
        "results": base_dir / "static" / "results",
        "exports": base_dir / "static" / "exports",
        "charts": base_dir / "static" / "assets" / "charts",
        "examples": base_dir / "static" / "assets" / "examples",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def file_extension(filename: str) -> str:
    """返回不带点号的小写扩展名。"""
    return Path(filename).suffix.lower().lstrip(".")


def validate_upload(
    storage: Any,
    allowed_extensions: set[str],
    field_label: str,
) -> str:
    """验证 FileStorage 文件名与扩展名，返回安全文件名。"""
    original_name = storage.filename or ""
    safe_name = secure_filename(original_name)
    if not safe_name:
        raise ValueError(f"未选择{field_label}。")
    if file_extension(safe_name) not in allowed_extensions:
        allowed = "、".join(sorted(allowed_extensions))
        raise ValueError(f"{field_label}格式不支持，仅允许：{allowed}。")
    return safe_name


def save_upload(
    storage: Any,
    destination: Path,
    allowed_extensions: set[str],
    max_bytes: int,
    field_label: str,
    *,
    name_prefix: str | None = None,
) -> Path:
    """流式保存上传文件，并对单文件大小做硬限制。"""
    safe_name = validate_upload(storage, allowed_extensions, field_label)
    extension = Path(safe_name).suffix.lower()
    prefix = name_prefix or uuid4().hex
    output_path = destination / f"{prefix}{extension}"
    destination.mkdir(parents=True, exist_ok=True)

    total_size = 0
    try:
        with output_path.open("wb") as output:
            while True:
                chunk = storage.stream.read(1024 * 1024)
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > max_bytes:
                    raise ValueError(
                        f"{field_label}不能超过 {max_bytes // (1024 * 1024)} MB。"
                    )
                output.write(chunk)
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    return output_path


def static_relative_path(base_dir: Path, path: Path) -> str:
    """把 static 内的绝对路径转换为可供 url_for 使用的 POSIX 相对路径。"""
    static_dir = (base_dir / "static").resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(static_dir).as_posix()
    except ValueError as exc:
        raise ValueError(f"文件不在 static 目录中：{path}") from exc
