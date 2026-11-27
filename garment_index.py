# -*- coding: utf-8 -*-
"""本地成品服装图片库：加载描述、构建向量索引、按提示词语义检索。

图片按「category」字段分目录存放：
  static/garment_images/physical/  —— 实体成品服装（实拍/设计图）
  static/garment_images/virtual/   —— 虚拟成品服装（游戏/虚拟人服装）

garment_images.json 里每条记录有 category 字段 + filename（含子目录）。
"""
import json
import os
from urllib.parse import quote

import numpy as np

import rag_core

IMAGE_RECORDS = []
IMAGE_EMBEDDINGS = None

# 分类常量：前端下拉框 / 后端过滤都用这一组
CATEGORIES = [
    {"key": "all",      "label": "全部"},
    {"key": "physical", "label": "实体成品服装"},
    {"key": "virtual",  "label": "虚拟成品服装（游戏/虚拟人）"},
]


def _record_text(record):
    """把标题、描述、属性和分类拼成可检索文本。"""
    parts = [record.get("category", ""), record.get("title", ""), record.get("description", "")]
    attributes = record.get("attributes") or {}
    if isinstance(attributes, dict):
        parts.extend(f"{key}：{value}" for key, value in attributes.items() if value)
    return "；".join(str(part).strip() for part in parts if str(part).strip())


def load_records(json_path, image_dir):
    """加载服装图片描述，只保留能找到真实图片文件的记录。
    filename 可以包含子目录，如 'physical/xxx.png'。"""
    if not os.path.isfile(json_path):
        return []
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []

    records = []
    for item in data:
        if not isinstance(item, dict):
            continue
        filename = str(item.get("filename", "")).strip()
        if not filename:
            continue
        file_path = os.path.join(image_dir, filename)
        if not os.path.isfile(file_path):
            continue
        category = str(item.get("category", "physical")).strip() or "physical"
        title = str(item.get("title", "")).strip() or os.path.splitext(os.path.basename(filename))[0]
        description = str(item.get("description", "")).strip()
        attributes = item.get("attributes") if isinstance(item.get("attributes"), dict) else {}
        # URL 用 forward slash，浏览器友好，filename 里已带子目录
        url = "/static/garment_images/" + quote(filename, safe="/.")
        record = {
            "filename": filename,
            "category": category,
            "title": title,
            "description": description,
            "attributes": attributes,
            "url": url,
            "text": "",
        }
        record["text"] = _record_text(record)
        if record["text"]:
            records.append(record)
    return records


def index(records):
    """给本地服装图片描述建立向量索引。"""
    global IMAGE_RECORDS, IMAGE_EMBEDDINGS
    IMAGE_RECORDS = records
    if not records:
        IMAGE_EMBEDDINGS = None
        return 0
    IMAGE_EMBEDDINGS = rag_core.embed_texts([r["text"] for r in records])
    return len(records)


def search(query, top_k=4, category=None):
    """按提示词语义检索，可选 category 过滤。
    category=None 或 'all' 表示不限；其他值只返回匹配分类的结果。"""
    if not query.strip() or IMAGE_EMBEDDINGS is None or not IMAGE_RECORDS:
        return []
    # 选索引范围
    if category and category != "all":
        indices = [i for i, r in enumerate(IMAGE_RECORDS) if r.get("category") == category]
        if not indices:
            return []
        emb = IMAGE_EMBEDDINGS[indices]
    else:
        indices = list(range(len(IMAGE_RECORDS)))
        emb = IMAGE_EMBEDDINGS

    q_vec = rag_core.embed_texts([query])[0]
    sims = emb @ q_vec
    order = np.argsort(-sims)[:top_k]
    results = []
    for local_i in order:
        global_i = indices[local_i]
        record = IMAGE_RECORDS[global_i]
        score = float(sims[local_i])
        if score < 0.15:
            continue
        results.append({
            "category": record["category"],
            "title": record["title"],
            "description": record["description"],
            "attributes": record["attributes"],
            "url": record["url"],
            "score": round(score, 3),
            "match_percent": int(max(0, min(100, score * 100))),
        })
    return results
