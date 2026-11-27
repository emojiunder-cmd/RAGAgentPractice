# -*- coding: utf-8 -*-
"""
RAG 核心：知识库加载、分块、embedding、检索。
与 Web 层解耦，便于用 test_rag.py 单独测试。

设计原则（教学用）：
- 每个知识块 = "一段可独立读懂的文字 + 一段来源说明"
- 检索用 numpy 余弦相似度，代码透明，便于讲解
- embedding 用本地 bge-small-zh，不依赖第二个云服务
"""
import os
import re
import numpy as np

# ---------- 知识块结构 ----------
# 每个块是一个 dict：{"text": 正文, "source": 来源说明}
# text 用于算向量和喂给 LLM，source 用于在回答里标注出处（利于教学展示"检索到了什么"）

CHUNKS = []          # 全局知识块列表
EMBEDDINGS = None    # 形状 (N, dim) 的 numpy 数组
_embedder = None     # sentence-transformers 模型，懒加载


def get_embedder():
    """懒加载本地 embedding 模型（首次调用会下载，约 100MB）。"""
    global _embedder
    if _embedder is None:
        # 国内访问 HuggingFace 官方源常被墙/超时，优先走镜像 hf-mirror.com
        if not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    return _embedder


def embed_texts(texts):
    """把一串文本转成向量。返回 (N, dim) numpy 数组。"""
    model = get_embedder()
    # bge 系列建议查询时加前缀，这里对知识块和查询统一处理，简单起见不区分
    vecs = model.encode(texts, normalize_embeddings=True)
    return np.asarray(vecs, dtype="float32")


# ================= 知识库加载：knowledge/ 下的 Excel 与 Markdown =================

def _cell_text(value):
    """把单元格值转成干净文本，空值返回空串。"""
    return "" if value is None else str(value).replace("\r", " ").replace("\n", " / ").strip()


def _load_table(path):
    """加载一个 Excel：每个 sheet 的第一行当表头，一行数据 = 一个知识块。
    不依赖固定列名和列顺序，新增表格/改表头都不用改代码。"""
    import openpyxl
    filename = os.path.basename(path)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    chunks = []
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        if len(rows) < 2:
            continue
        headers = [_cell_text(h) for h in rows[0]]
        for row in rows[1:]:
            parts = []
            for h, v in zip(headers, row):
                val = _cell_text(v)
                if h and val:
                    parts.append(f"{h}：{val}")
            if not parts:
                continue
            key = _cell_text(row[0]) if row else ""
            source = f"{filename} · {ws.title}"
            if key:
                source += f" · {key}"
            chunks.append({"text": f"【{ws.title}】" + "；".join(parts), "source": source})
    wb.close()
    return chunks


def _load_markdown(path):
    """加载一个 Markdown：一个二级/三级标题 = 一个块，跳过文档标题与元信息块。"""
    filename = os.path.basename(path)
    with open(path, encoding="utf-8") as f:
        content = f.read()
    parts = re.split(r"\n#{2,3} ", content)
    SKIP = ("复核提醒", "版本记录", "资料来源", "数据来源")
    chunks = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        title = p.split("\n", 1)[0].strip()
        if p.startswith("# ") or title.startswith("# "):
            continue
        if any(title.startswith(k) for k in SKIP):
            continue
        chunks.append({"text": p, "source": f"{filename} · {title}"})
    return chunks


def build_knowledge_base(knowledge_dir):
    """扫描 knowledge/ 目录，加载全部 .xlsx 与 .md，返回分块列表。
    文件名前缀（01_、02_…）只用于排序，不影响加载。"""
    chunks = []
    for name in sorted(os.listdir(knowledge_dir)):
        if name.startswith("~$"):
            continue
        # 只加载「01_」「02_」这类编号文件，避免把备份/临时表格混进知识库
        if not re.match(r"^\d{2}_", name):
            continue
        path = os.path.join(knowledge_dir, name)
        if not os.path.isfile(path):
            continue
        if name.lower().endswith(".xlsx"):
            chunks += _load_table(path)
        elif name.lower().endswith(".md"):
            chunks += _load_markdown(path)
    return chunks


def index(chunks):
    """对知识块算向量，建立索引。"""
    global CHUNKS, EMBEDDINGS
    CHUNKS = chunks
    EMBEDDINGS = embed_texts([c["text"] for c in chunks])
    return len(CHUNKS)


def retrieve(query, top_k=3):
    """检索：返回最相似的 top_k 个知识块（含相似度分数）。"""
    q_vec = embed_texts([query])[0]
    sims = EMBEDDINGS @ q_vec  # 已 normalize，点积即余弦相似度
    order = np.argsort(-sims)[:top_k]
    results = []
    for i in order:
        results.append({
            "text": CHUNKS[i]["text"],
            "source": CHUNKS[i]["source"],
            "score": float(sims[i]),
        })
    return results
