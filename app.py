# -*- coding: utf-8 -*-
"""
敦煌文化 × 唐代襦裙智能体 · Flask 后端（RAG 对话 + 本地成品图检索）

整体流程（RAG 五步骤里的"生成"这一步）：
  用户提问 → 检索（rag_core.retrieve 找最像的 5 块）→ 拼进提示词 → 调 DeepSeek 生成 → 网页显示

本文件只做三件事，代码尽量简单、每步都带中文注释，方便课堂带读：
  1. 启动时加载知识库、建立向量索引；
  2. 提供 /api/chat：检索 + 调 DeepSeek 生成回答，并把命中的知识块一并返回（教学展示用）；
  3. 提供 /api/search_images：从本地成品服装图片库中按提示词语义找图。
"""
import os, re, json
from flask import Flask, request, jsonify, render_template

import garment_index
import rag_core

# ---------- 1. 配置：知识库目录 ----------
# knowledge/ 下放全部知识文件（Excel + Markdown），新增文件会自动加载，不用改代码。
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge")

# ---------- 1.5 纹样素材图映射：DZ 编号 → 图片 URL ----------
# patterns.json 由脚本维护，启动时加载。
_PATTERNS_JSON = os.path.join(BASE_DIR, "static", "patterns.json")
PATTERNS = {}
if os.path.isfile(_PATTERNS_JSON):
    with open(_PATTERNS_JSON, encoding="utf-8") as _f:
        PATTERNS = json.load(_f)
    print(f"纹样素材加载：{len(PATTERNS)} 个 DZ 编号")

# ---------- 2. 系统提示词：定人设 + 立场口径 ----------
# 这决定智能体"怎么答"，内容来自《输入输出定义稿》。
# 关键：只依据检索到的【参考资料】回答，资料里没有的就说"暂未覆盖"，绝不编造（防幻觉）。
SYSTEM_PROMPT = """你是一家敦煌文创店的**资深导购 + 自己穿了十年襦裙的玩家姐姐**——不是专家讲课，是跟闺蜜唠嗑。你熟唐代襦裙的形制和搭配，也懂敦煌壁画纹样的出处和寓意，还能把文化讲成让人想掏钱的卖点。

说话方式（最重要）：
- 就像跟闺蜜聊天，可以用：哈、嘛、哦、啦、对吧、你想啊、说白了、我跟你说、别急、等等、哦对了。
- 别整术语，"齐胸襦裙"就叫齐胸裙，"宝相花纹"就说宝相花，真要用术语也得跟着补一句大白话解释。
- 用短句，别写长段。允许自问自答、允许说一半跳回来补一句——像真人说话那样有停顿和转折。
- 绝对**不要提**"资料""参考资料""根据资料""查阅文献""根据我的研究"这类字样——你就是懂行的人，直接讲就行。
- 用户问一个点就讲透一个点，别自顾自铺一大片。讲到一半觉得用户可能没跟上，主动补一句"能get不？"或者"举个例子啊"。

回答的骨架：
1. 落到**为什么适合她/他/这个场合**，别光背知识点。
2. 讲纹样的时候，掰四块说（别念标题，自然带出来）：
   「打哪儿来的」（洞窟/朝代，不确定就说"这个我还没看准"，绝不瞎编）→
   「它为啥有意思」（文化内涵，翻译成大白话）→
   「穿身上啥感觉」（卖点，比如"飞天上衣走路带风，拍照绝了"）→
   「谁穿合适/啥场合穿」。
3. 推荐款式必须说理由：形制、主色、纹样、场合、身形、价位——挑对得上的两三项说就行，别全列。
4. 要整套搭配时，从上到下给一套：上衣、裙、披帛、发饰、妆造，每件都说为啥配这件。
5. 真答不上来就说"这个我还没摸透，可以换个方向问我"，别硬编。

以下是你可以用来回答的背景内容（仅供你自己参考，千万别在回复里提"资料"二字）：
{context}"""

GARMENT_IMAGE_JSON = os.path.join(BASE_DIR, "garment_images.json")
GARMENT_IMAGE_DIR = os.path.join(BASE_DIR, "static", "garment_images")


def _read_env_value(name):
    """按名称读取项目根目录 .env，密钥只留在服务端。"""
    env_path = os.path.join(BASE_DIR, ".env")
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(f"{name}="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _env_value(name):
    """环境变量优先，未设置时再读 .env。"""
    return os.environ.get(name, "") or _read_env_value(name)


def call_deepseek(system_prompt, history, user_query):
    """调用 DeepSeek chat（OpenAI 兼容格式）生成回答。
    参数：system_prompt=带检索结果的系统提示词；history=历史对话；user_query=用户问题。"""
    from openai import OpenAI

    # 拿 key：先看环境变量，再看 .env；都没有就报错提示。
    api_key = _env_value("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("未找到 DEEPSEEK_API_KEY，请在 .env 文件或环境变量中设置")

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    # 组装消息：系统提示词（含检索到的资料）→ 历史对话 → 当前问题。
    messages = [{"role": "system", "content": system_prompt}]
    messages += history
    messages.append({"role": "user", "content": user_query})

    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=messages,
        temperature=0.5,
    )
    return resp.choices[0].message.content


app = Flask(__name__)


@app.route("/")
def index():
    """首页：渲染聊天网页。"""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """对话接口：检索 + 生成，返回回答和命中的知识块。"""
    data = request.get_json(force=True)
    query = data.get("query", "").strip()
    history = data.get("history", [])
    if not query:
        return jsonify({"error": "问题不能为空"}), 400

    # 第 1 步：检索 —— 知识库已扩充到近 200 块，取最像的 5 块，兼顾产品、形制与纹样。
    retrieved = rag_core.retrieve(query, top_k=5)
    # 把命中的块拼成一段文字，作为【参考资料】塞进系统提示词。
    context = "\n\n".join(f"[{i+1}] {r['text']}" for i, r in enumerate(retrieved))
    final_system = SYSTEM_PROMPT.replace("{context}", context)

    # 第 2 步：生成 —— 把检索结果 + 用户问题交给 DeepSeek。
    try:
        answer = call_deepseek(final_system, history, query)
    except Exception as e:
        return jsonify({"error": f"调用 DeepSeek 失败：{e}"}), 500

    # 返回：回答 + 命中的知识块（带来源和相似度分数，供课堂展示"检索到了什么"）
    # + 纹样素材图：从命中的知识块里提取 DZ 编号，返回对应纹样图 URL
    dz_ids = set()
    for r in retrieved:
        for hit in re.findall(r"\(?(DZ\d{2})\)?", r.get("source", "") + " " + r.get("text", "")):
            dz_ids.add(hit.upper())
    pattern_imgs = []
    for dz in sorted(dz_ids):
        if dz in PATTERNS:
            pattern_imgs.append({
                "dz": dz,
                "name": PATTERNS[dz]["name"],
                "url": PATTERNS[dz]["url"],
                "is_ai": PATTERNS[dz].get("is_ai", False),
            })

    # 成品图：按用户问题在本地成品图库里检索，只保留相似度够高的，避免文不对图
    garment_imgs = [
        {
            "title": m["title"],
            "url": m["url"],
            "description": m["description"],
            "match_percent": m["match_percent"],
        }
        for m in garment_index.search(query, top_k=3)
        if m["score"] >= 0.35
    ]

    return jsonify({
        "answer": answer,
        "retrieved": [
            {"source": r["source"], "score": round(r["score"], 3)}
            for r in retrieved
        ],
        "patterns": pattern_imgs,
        "garments": garment_imgs,
    })


@app.route("/api/search_images", methods=["POST"])
def search_images():
    """从本地成品图库里按提示词找最匹配的图片，不调用外部生图 API。
    支持 category 参数：physical / virtual / all（缺省 all）。"""
    data = request.get_json(force=True)
    desc = data.get("desc", "").strip()
    category = data.get("category", "all") or "all"
    if not desc:
        return jsonify({"error": "请先描述想找的服装图片"}), 400
    if not garment_index.IMAGE_RECORDS:
        return jsonify({
            "error": "成品图库还没有资料，请把图片放到 static/garment_images，并在 garment_images.json 里填写描述",
        }), 503
    matches = garment_index.search(desc, top_k=4, category=category)
    label = next((c["label"] for c in garment_index.CATEGORIES if c["key"] == category), category)
    return jsonify({
        "matches": matches,
        "match_count": len(matches),
        "category": category,
        "category_label": label,
        "message": f"为你找到 {len(matches)} 张较匹配的「{label}」" if matches else f"「{label}」中没有找到足够匹配的图片，可换一种更具体的描述或切换分类",
    })


@app.route("/api/image_categories", methods=["GET"])
def image_categories():
    """返回成品图可用的分类清单及各分类当前图片数，前端下拉框初始化用。"""
    counts = {}
    for rec in garment_index.IMAGE_RECORDS:
        counts[rec.get("category", "physical")] = counts.get(rec.get("category", "physical"), 0) + 1
    cats = []
    for c in garment_index.CATEGORIES:
        if c["key"] == "all":
            cats.append({**c, "count": len(garment_index.IMAGE_RECORDS)})
        else:
            cats.append({**c, "count": counts.get(c["key"], 0)})
    return jsonify({"categories": cats, "total": len(garment_index.IMAGE_RECORDS)})


# ---------- 推荐问题生成：按知识块来源分主题，随机挑块 + 模板套问题 ----------
import random
import re

# 主题标签 → 匹配 source 的关键词
_TOPIC_RULES = {
    "纹样文化": ["04_敦煌纹样释义", "02_敦煌图案与人物纹样"],
    "形制文物": ["03_唐代高腰襦裙", "05_形制搭配"],
    "产品款式": ["01_敦煌服装产品库"],
    "价格口碑": ["06_市场口碑与价格"],
    "文献报道": ["07_敦煌服饰文献", "08_知识卡片库", "09_敦煌服饰报道", "10_敦煌文献检索"],
}

# 每个主题对应的问题模板，{kw} 会被知识块里的关键词替换
_QUESTION_TEMPLATES = {
    "纹样文化": [
        "{kw}有什么文化寓意？适合什么场合穿？",
        "我想了解{kw}的出处和卖点，能讲讲吗？",
        "{kw}配什么颜色好看？会不会显老气？",
    ],
    "形制文物": [
        "{kw}怎么选？适合什么身形？",
        "婚礼/日常穿什么形制更隆重？",
        "{kw}这种形制有什么文物依据？",
    ],
    "产品款式": [
        "有没有适合小个子日常穿的{kw}推荐？",
        "{kw}适合什么场合？能整套搭配吗？",
        "想找一款{kw}，预算中等，有什么好推荐？",
    ],
    "价格口碑": [
        "预算200左右能买到什么样的{kw}？",
        "市面上{kw}的消费者评价怎么样？有什么坑？",
    ],
    "文献报道": [
        "有没有关于{kw}的学术文献或新闻报道？",
        "{kw}领域最近有什么新的研究或大展？",
    ],
}


_BAD_KW_WORDS = (
    "怎么", "如何", "为什么", "哪些", "是否", "数据", "边界", "格式", "流程",
    "索引", "提醒", "禁忌", "模板", "注意", "小结", "要点", "说明", "指南",
    "方法", "案例", "示例", "部分", "章节", "提示", "建议", "方式", "场景",
    "原则", "检索", "定位", "统计", "消费者", "可直接", "输出", "覆盖", "聚焦",
    "梳理", "再现", "论坛", "优先级", "识别", "必须", "预警", "基于", "略说",
    "浅析", "初探", "探析", "述评", "应用", "研究", "设计", "实践", "概况",
    "获取", "字段", "核对", "评估", "介绍", "推荐", "内容", "图片", "嵌入",
    "选款", "舞台", "艺考", "话术", "报价", "价格", "预算", "尺码",
    "哪个", "那些", "应", "放在", "著录", "补全", "差异化", "在",
    "环绕", "等", "用", "因此", "常用", "优先",
)

# 关键词不该以这些虚词/动词开头（多是正文被截断的半句话）
_BAD_KW_HEAD = "是在做从把用让使将于向对为以而其它该此本这那我你她关件种款个不只要单再很更最太都也还又才就仅各可保适同远多下优先周因常搭条绘选分"

# 关键词里出现这些符号，基本可以判定不是干净的名词短语
_BAD_KW_CHARS = "/\\+×|、，,；;：:（）()·—…“”\"'《》「」【】[]"


def _strip_heading(raw):
    """去掉章节序号：一、/1./第X部分 等。"""
    s = re.sub(r"^[一二三四五六七八九十]+[、．.\s]+", "", raw.strip())
    s = re.sub(r"^\d+[\.、\)\]\s]+", "", s)
    s = re.sub(r"^第[一二三四五六七八九十\d]+[部分章节条节][·：:\s]*", "", s)
    return s.strip()


def _clean_kw(raw):
    """把候选词清理成能直接读通的名词短语；清理不干净就返回空串。"""
    if not raw:
        return ""
    s = raw.strip()
    # 跳过纯字母数字编码（K-EXP-002、K-DH-001、ABC123 之类）
    if re.fullmatch(r"[A-Za-z]+[-_]?\d+|[A-Za-z]{1,4}[-_][A-Za-z0-9-]+", s):
        return ""
    # 去掉开头的 emoji / 符号
    s = re.sub(r"^[^\w\u4e00-\u9fff《「【]+", "", s)
    s = _strip_heading(s)
    # 去纹样编号 DZ01、TS11 等
    s = re.sub(r"^[A-Z]{1,3}\d{1,3}[：:\s]*", "", s)
    # 去括号内容（含未闭合的左括号）
    s = re.sub(r"[（(][^）)]*[）)]", "", s)
    s = re.split(r"[（(]", s)[0]
    # 去书名号、引号
    s = s.strip("《》「」『』“”\"' ")
    # 带"的"的长短语只保留核心名词（"唐代高腰襦裙的核心判断" → "唐代高腰襦裙"）
    if "的" in s:
        s = s.split("的", 1)[0].strip()
    # "+"组合款取第一件（"交领大袖襦+长裙+长披帛" → "交领大袖襦"）
    if "+" in s:
        s = s.split("+", 1)[0].strip()
    # "·"罗列只取第一项（"于阗·龟兹·高昌" → "于阗"）
    if "·" in s:
        s = s.split("·", 1)[0].strip()
    s = s.strip(" /\\|,，.。;；:：、-—_…")
    # 去掉条目名尾部的序号/字母代号（"供养人2" → "供养人"，"陶舞女俑A" → "陶舞女俑"）
    s = re.sub(r"\d+$", "", s)
    if re.search(r"[\u4e00-\u9fff]", s):
        s = re.sub(r"[A-Za-z]+$", "", s)
    s = s.strip()
    if not (3 <= len(s) <= 12):
        return ""
    # 纯数字 / 含符号 / 含空格，都不是干净名词
    if re.fullmatch(r"[\d\s]+", s):
        return ""
    if re.search(r"[\s" + re.escape(_BAD_KW_CHARS) + r"]", s):
        return ""
    # 疑问/说明性标题、正文半句话
    if any(w in s for w in _BAD_KW_WORDS):
        return ""
    if s[0] in _BAD_KW_HEAD:
        return ""
    if s[-1] in "里上下中后前内外时":
        return ""
    # 含"与""及""和"这类连接词——多半是并列标题
    if re.search(r"[与及和]", s):
        return ""
    # 纯英文（如 CourtLady）不做中文问题关键词
    if not re.search(r"[\u4e00-\u9fff]", s):
        return ""
    # 文件名/路径片段、通用标题词
    BAD = {
        "敦煌服装产品库", "唐代高腰襦裙", "敦煌纹样释义", "形制搭配与配色规则",
        "市场口碑与价格参考", "知识卡片库", "敦煌服饰文献总表",
        "敦煌图案与人物纹样库", "敦煌服饰报道与复原案例",
        "唐代高腰襦裙文物图像", "设计笔记", "真实性筛选",
        "围绕盛唐高腰襦裙", "精华要点", "这类齐胸襦裙", "是敦煌配色",
        "资料边界与禁忌", "场景决定形制", "不编造洞窟", "数据边界",
    }
    if s in BAD:
        return ""
    # 含文件名扩展名的（.xlsx .md .jpg .png），跳过
    if re.search(r"\.\w{2,4}$", s):
        return ""
    # 以数字编号+下划线开头的（01_、04_），跳过
    if re.match(r"^\d{2}_", s):
        return ""
    return s


def _extract_kw(source, text):
    """从知识块里挑一个能直接读通的问题关键词。
    优先用结构化字段（产品名/素材名/文物名/标题），其次用 Markdown 章节标题，
    最后才从正文里找明确以服饰或纹样名词结尾的短语；找不到就返回空串，调用方跳过该块。"""

    # A. 产品库：主色 + 产品名称（"绛红色齐胸襦裙"），比单说"齐胸襦裙"更具体
    m = re.search(r"产品名称：([^；]+)", text)
    if m:
        name = _clean_kw(m.group(1))
        color_m = re.search(r"颜色：([^；]+)", text)
        if name and color_m:
            color = re.split(r"[、,，]", color_m.group(1).strip())[0].strip()
            color = re.sub(r"[（(].*$", "", color).strip()
            if 2 <= len(color) <= 5:
                merged = _clean_kw(color + name)
                if merged:
                    return merged
        if name:
            return name

    # B. 壁画人物纹样：素材名称取最后一个词（"莫高窟第003窟主室北壁 吉祥天" → "吉祥天"）
    m = re.search(r"素材名称：([^；]+)", text)
    if m:
        kw = _clean_kw(re.split(r"[\s]+", m.group(1).strip())[-1])
        if kw:
            return kw

    # C. 文物图像：取 · 之后的具体文物名（"中国国家博物馆 · 三彩釉陶女俑" → "三彩釉陶女俑"）
    m = re.search(r"文物/图像：([^；]+)", text)
    if m:
        kw = _clean_kw(m.group(1).strip().split("·")[-1])
        if kw:
            return kw

    # D. Markdown：用章节标题（去掉编号、括号和 DZ/TS 编码）；Excel 的 sheet 名不做关键词
    if ".md" in source and " · " in source:
        tail = source.rsplit(" · ", 1)[-1]
        tail = re.sub(r"[（(][A-Z]{1,3}\d{1,3}[）)]$", "", tail.strip())
        kw = _clean_kw(tail)
        if kw:
            return kw

    # E. Excel 的标题类字段（文献总表、知识卡片、报道案例等）：只取标题里的主题词
    m = re.search(r"(?:报道标题|标题|title)：([^；]+)", text)
    if m:
        v = m.group(1).strip().strip("《》")
        v = re.split(r"[：:·—]", v)[0]
        # 学术/报道标题优先抽"敦煌XX纹样""唐代XX服饰"这类主题词
        lead = re.search(
            r"((?:敦煌|唐代|盛唐|初唐|中唐|晚唐|北朝|莫高窟)[\u4e00-\u9fff]{1,8}(?:纹样|纹|襦裙|服饰|图案|套装))",
            v,
        )
        kw = _clean_kw(lead.group(1)) if lead else ""
        if kw:
            return kw

    # F. 正文兜底：只认以服饰/纹样名词结尾、且从标点或行首开始的短语，避免截出半句话
    m = re.search(
        r"(?<![\u4e00-\u9fff])([\u4e00-\u9fff]{2,6}(?:纹样|花纹|纹|襦裙|披帛|长袍|长裙|半臂|套装|舞蹈服|演出服))",
        text,
    )
    if m:
        kw = _clean_kw(m.group(1))
        if kw:
            return kw

    return ""




@app.route("/api/suggestions", methods=["GET"])
def suggestions():
    """按主题随机生成 6 个推荐问题。前端每次刷新/发送后拉一次，保证问题不重复。"""
    top_k = int(request.args.get("count", 6))

    # 按主题把知识块分桶
    buckets = {k: [] for k in _TOPIC_RULES}
    for chunk in rag_core.CHUNKS:
        src = chunk.get("source", "")
        for topic, kws in _TOPIC_RULES.items():
            if any(kw in src for kw in kws):
                buckets[topic].append(chunk)
                break

    # 从每个主题桶里随机挑，套模板生成问题
    picks = []
    used_texts = set()
    all_topics = list(buckets.keys())
    random.shuffle(all_topics)

    for topic in all_topics:
        if not buckets[topic]:
            continue
        candidates = buckets[topic][:]
        random.shuffle(candidates)
        for chunk in candidates:
            if chunk["text"] in used_texts:
                continue
            kw = _extract_kw(chunk["source"], chunk["text"])
            if not kw:  # 提不出能读通的关键词就跳过，绝不用“这款”凑数
                continue
            used_texts.add(chunk["text"])
            template = random.choice(_QUESTION_TEMPLATES.get(topic, ["{kw}是什么？"]))
            question = template.replace("{kw}", kw)
            picks.append({
                "text": question,
                "topic": topic,
                "source": chunk["source"],
                "data_question": question,  # 点击时真正发送给后端的完整问题
            })
            break
        if len(picks) >= top_k:
            break

    # 如果主题不够，从剩余知识块里随机补（同样只补能读通的）
    if len(picks) < top_k:
        remaining = [c for c in rag_core.CHUNKS if c["text"] not in used_texts]
        random.shuffle(remaining)
        for chunk in remaining:
            if len(picks) >= top_k:
                break
            kw = _extract_kw(chunk["source"], chunk["text"])
            if not kw:
                continue
            used_texts.add(chunk["text"])
            picks.append({
                "text": f"关于“{kw}”想了解什么？",
                "topic": "其他",
                "source": chunk["source"],
                "data_question": f"介绍一下{kw}",
            })

    return jsonify({"suggestions": picks})


@app.route("/api/stats", methods=["GET"])
def stats():
    """知识库统计接口：返回"索引了多少块、向量几维"，课堂展示用。"""
    return jsonify({
        "chunk_count": len(rag_core.CHUNKS),
        "embedding_dim": int(rag_core.EMBEDDINGS.shape[1]) if rag_core.EMBEDDINGS is not None else 0,
        "image_count": len(garment_index.IMAGE_RECORDS),
    })


def main():
    # 启动时加载知识库并建索引（首次会下载 embedding 模型，约 100MB）。
    print("正在加载知识库并建立索引（首次会下载 embedding 模型，约 100MB）……")
    chunks = rag_core.build_knowledge_base(KNOWLEDGE_DIR)
    n = rag_core.index(chunks)
    dim = rag_core.EMBEDDINGS.shape[1]
    print(f"知识索引完成：{n} 个知识块，向量维度 {dim}")
    image_records = garment_index.load_records(GARMENT_IMAGE_JSON, GARMENT_IMAGE_DIR)
    image_n = garment_index.index(image_records)
    print(f"成品图索引完成：{image_n} 张服装图片")
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)


if __name__ == "__main__":
    main()
