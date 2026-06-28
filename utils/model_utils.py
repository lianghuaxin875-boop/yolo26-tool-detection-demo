"""模型注册、可用性检查、缓存与按需加载。"""

from __future__ import annotations

import json
import threading
from copy import deepcopy
from pathlib import Path
from typing import Any


class ModelRegistry:
    """读取 model_registry.json，并缓存已加载的 Ultralytics 模型。"""

    def __init__(self, base_dir: Path, registry_path: Path) -> None:
        self.base_dir = base_dir.resolve()
        self.registry_path = registry_path.resolve()
        self._models: dict[str, dict[str, Any]] = {}
        self._cache: dict[str, Any] = {}
        self._load_lock = threading.RLock()
        self.reload()

    def reload(self) -> None:
        """重新读取注册表；文件缺失或格式错误时给出明确异常。"""
        if not self.registry_path.is_file():
            raise FileNotFoundError(f"模型注册表不存在：{self.registry_path}")

        try:
            payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"模型注册表读取失败：{exc}") from exc

        entries = payload.get("models")
        if not isinstance(entries, list):
            raise RuntimeError("model_registry.json 必须包含 models 数组。")

        models: dict[str, dict[str, Any]] = {}
        for raw in entries:
            if not isinstance(raw, dict) or not raw.get("id") or not raw.get("path"):
                raise RuntimeError("模型注册项必须包含 id 和 path。")
            model_id = str(raw["id"])
            if model_id in models:
                raise RuntimeError(f"模型 id 重复：{model_id}")
            models[model_id] = deepcopy(raw)
        self._models = models

    def _resolve_path(self, entry: dict[str, Any]) -> Path:
        path = (self.base_dir / str(entry["path"])).resolve()
        try:
            path.relative_to(self.base_dir)
        except ValueError as exc:
            raise RuntimeError(f"模型路径越界：{entry['path']}") from exc
        return path

    def list_models(self) -> list[dict[str, Any]]:
        """返回前端可安全展示的模型信息，并实时检查文件是否存在。"""
        return [self.public_model(model_id) for model_id in self._models]

    def public_model(self, model_id: str) -> dict[str, Any]:
        entry = self.get_entry(model_id)
        model_path = self._resolve_path(entry)
        return {
            "id": str(entry["id"]),
            "name": str(entry.get("name") or entry["id"]),
            "path": str(entry["path"]).replace("\\", "/"),
            "description": str(entry.get("description") or ""),
            "metrics": {
                "precision": entry.get("precision"),
                "recall": entry.get("recall"),
                "map50": entry.get("map50"),
                "map5095": entry.get("map5095"),
            },
            "tag": str(entry.get("tag") or ""),
            "available": model_path.is_file(),
            "status": "可用" if model_path.is_file() else "模型文件未找到",
        }

    def get_entry(self, model_id: str) -> dict[str, Any]:
        try:
            return self._models[model_id]
        except KeyError as exc:
            raise KeyError(f"未知模型：{model_id}") from exc

    def default_model_id(self) -> str | None:
        """final_mixed 优先，其次 best，最后选择首个可用模型。"""
        for model_id in ("final_mixed", "best"):
            if model_id in self._models and self.public_model(model_id)["available"]:
                return model_id
        for model_id in self._models:
            if self.public_model(model_id)["available"]:
                return model_id
        return None

    def load(self, model_id: str) -> Any:
        """按需加载模型并缓存，避免每次请求重复初始化权重。"""
        if model_id in self._cache:
            return self._cache[model_id]

        entry = self.get_entry(model_id)
        model_path = self._resolve_path(entry)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"模型文件未找到：{entry['path']}。请将权重放入 models/ 文件夹。"
            )

        with self._load_lock:
            if model_id in self._cache:
                return self._cache[model_id]
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "未安装 ultralytics，请先执行 pip install -r requirements.txt。"
                ) from exc
            self._cache[model_id] = YOLO(str(model_path))
            return self._cache[model_id]

    def cached_model_ids(self) -> list[str]:
        return sorted(self._cache)
