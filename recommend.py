# -*- coding: utf-8 -*-
"""
显式规则推荐：自然语言 → 结构化槽位 → 硬约束过滤 → 加权打分。

设计原则（教学用）：
- 不调用大模型：规则可解释、结果可复现、能单独测试（不花钱）；
- 硬约束（预算/形制/季节）先过滤，打分项（场合/纹样/身形/颜色）后排序；
- 权重与知识库《形制与配色对照表 · 推荐权重规则》保持一致。
"""
import re

# 用户说法 → 数据里的标准场合词（命中即算）
OCCASION_WORDS = {
    "通勤": ["通勤", "上班", "工作", "上学", "上课"],
    "婚礼": ["婚礼", "结婚", "婚宴", "嫁衣"],
    "宴会": ["宴会", "晚宴", "酒会"],
    "旅拍": ["旅拍", "拍照", "拍摄", "出片", "写真"],
    "演出": ["演出", "舞台", "表演"],
    "典礼": ["典礼", "仪式"],
    "节庆": ["节庆", "节日", "过节"],
    "聚会": ["聚会", "派对"],
    "茶会": ["茶会"],
    "日常": ["日常", "平时", "随便穿"],
    "亲子": ["亲子", "带孩子"],
    "踏青": ["踏青", "春游"],
    "年节": ["年节", "春节", "过年", "走亲"],
}

FORMS = ["齐胸", "交领", "半臂", "坦领", "对襟", "齐腰"]
MOTIFS = ["藻井纹", "卷草纹", "宝相花", "飞天", "九色鹿", "团花纹", "联珠纹", "云纹"]
SEASONS = ["春", "夏", "秋", "冬"]
COLORS = ["石榴红", "松花绿", "绛红", "绛紫", "石青", "石绿", "土红", "月白",
          "藕荷", "宝蓝", "官绿", "豆绿", "靛青", "茶白", "鹅黄", "黛蓝", "缃色"]
BODY_WORDS = {
    "娇小": ["娇小", "小个子", "矮", "155", "158", "160"],
    "高挑": ["高挑", "个子高", "170", "175", "178"],
    "丰满": ["丰满", "微胖", "胖"],
    "标准": ["标准身材", "正常身材"],
}

# 与知识库「推荐权重规则」一致，总分 100
WEIGHTS = {"场合": 40, "纹样": 30, "身形": 15, "颜色": 15}


def extract_slots(query):
    """从用户问题里抽槽位；抽不到就是没提这个条件。"""
    q = query or ""
    slots = {}

    for canon, words in OCCASION_WORDS.items():
        if any(w in q for w in words):
            slots["occasion"] = canon
            break
    for f in FORMS:
        if f in q:
            slots["form"] = f
            break
    for m in MOTIFS:
        if m in q:
            slots["motif"] = m
            break
    for s in SEASONS:
        if s in q:
            slots["season"] = s
            break
    for b, words in BODY_WORDS.items():
        if any(w in q for w in words):
            slots["body"] = b
            break
    for c in COLORS:
        if c in q:
            slots["color"] = c
            break

    # 预算：要求带"预算/价位/价格"或"元/块/以内/以下"，避免把身高 158 当预算
    m = (re.search(r"(?:预算|价位|价格)[^\d]{0,4}(\d{2,6})", q)
         or re.search(r"(\d{2,6})\s*(?:元|块)", q)
         or re.search(r"(\d{2,6})\s*(?:以内|以下)", q))
    if m:
        v = int(m.group(1))
        if 50 <= v <= 20000:
            slots["budget"] = v
    return slots


def _price_range(text):
    """把 '899-1299' 解析成 (899, 1299)。"""
    nums = [int(x) for x in re.findall(r"\d+", str(text).replace(",", ""))]
    if not nums:
        return (0, 10 ** 9)
    return (min(nums), max(nums))


def recommend(records, slots, top_n=3):
    """硬约束过滤 + 加权打分，返回 Top N 与命中理由。"""
    if not slots:
        return {"slots": slots, "relaxed": False, "results": []}

    # 第 1 步：硬约束（超预算 / 形制不符 / 季节不符 → 直接剔除）
    candidates = []
    for rec in records:
        low, high = _price_range(rec["价位（元）"])
        if slots.get("budget") and low > slots["budget"]:
            continue
        if slots.get("form") and slots["form"] not in rec["形制"]:
            continue
        if slots.get("season"):
            season_text = rec["适用季节"]
            if "四季" not in season_text and slots["season"] not in season_text:
                continue
        candidates.append((rec, low, high))

    # 过滤后为空时放宽为"只打分"，避免一个问题都答不上来
    relaxed = False
    if not candidates:
        relaxed = True
        candidates = [(r, *_price_range(r["价位（元）"])) for r in records]

    # 第 2 步：加权打分（权重见 WEIGHTS）
    scored = []
    for rec, low, high in candidates:
        score = 0
        reasons = []
        if slots.get("occasion") and slots["occasion"] in rec["适用场合"]:
            score += WEIGHTS["场合"]
            reasons.append(f"场合匹配（{slots['occasion']}）")
        if slots.get("motif") and slots["motif"] in rec["纹样"]:
            score += WEIGHTS["纹样"]
            reasons.append(f"纹样匹配（{slots['motif']}）")
        if slots.get("body") and (slots["body"] in rec["适用身形"] or "全身形" in rec["适用身形"]):
            score += WEIGHTS["身形"]
            reasons.append(f"身形适配（{slots['body']}）")
        if slots.get("color") and slots["color"] in rec["主色"]:
            score += WEIGHTS["颜色"]
            reasons.append(f"配色匹配（{slots['color']}）")
        scored.append({
            "name": rec["款式名称"],
            "form": rec["形制"],
            "color": rec["主色"],
            "motif": rec["纹样"],
            "season": rec["适用季节"],
            "occasion": rec["适用场合"],
            "price": rec["价位（元）"],
            "body": rec["适用身形"],
            "score": score,
            "reasons": reasons,
        })

    scored.sort(key=lambda x: (-x["score"], x["price"]))
    return {"slots": slots, "relaxed": relaxed, "results": scored[:top_n]}


def format_rules_text(result):
    """把规则推荐结果拼成一段文字，塞进大模型的【参考资料】。"""
    lines = ["【规则推荐结果（硬约束过滤 + 加权打分）】"]
    slot_text = "；".join(f"{k}：{v}" for k, v in result.get("slots", {}).items())
    lines.append(f"识别到的条件：{slot_text or '无'}")
    if result.get("relaxed"):
        lines.append("说明：严格条件下无匹配，以下为放宽条件后的推荐。")
    for i, r in enumerate(result.get("results", []), 1):
        reason = "、".join(r["reasons"]) or "无明显加分项"
        lines.append(
            f"{i}. {r['name']}｜形制：{r['form']}｜主色：{r['color']}｜纹样：{r['motif']}"
            f"｜价位：{r['price']}元｜适用场合：{r['occasion']}｜评分：{r['score']}/100｜命中：{reason}"
        )
    return "\n".join(lines)
