# -*- coding: utf-8 -*-
"""
测试脚本：跑测试问题集，验证检索命中情况（不调 LLM，只看检索这一步）。
对应大纲 P16「用测试问题集验证」。

用法：python test_rag.py
"""
import os
import rag_core

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge")

# 测试问题集（覆盖产品推荐 / 纹样释义 / 形制搭配 / 文物考证 / 市场口碑）
TEST_QUESTIONS = [
    # (问题, 预期命中的文件名)
    ("敦煌飞天纹样有什么寓意？适合什么场合穿？", "04_敦煌纹样释义.md"),
    ("九色鹿是哪个洞窟的壁画？", "04_敦煌纹样释义.md"),
    ("三兔共耳是什么寓意？", "04_敦煌纹样释义.md"),
    ("我身高158小个子，想买一条日常穿的襦裙", "01_敦煌服装产品库.xlsx"),
    ("婚礼上穿什么形制的襦裙比较隆重？", "05_形制搭配与配色规则.md"),
    ("宝相花配什么颜色好看？", "04_敦煌纹样释义.md"),
    ("有哪些博物馆文物能证明唐代裙腰束在胸上？", "03_唐代高腰襦裙文物图像.xlsx"),
    ("同类敦煌舞蹈服大概多少钱？消费者最在意什么？", "06_市场口碑与价格参考.md"),
    ("唐代女性服饰的三件套结构是什么？", "08_知识卡片库.xlsx"),
    ("敦煌配色为什么容易显老？怎么规避？", "08_知识卡片库.xlsx"),
    ("莫高窟第138窟供养人服饰有哪些研究文献？", "07_敦煌服饰文献总表.xlsx"),
    ("敦煌复原服饰去巴黎展出是哪篇报道？", "09_敦煌服饰报道与复原案例.xlsx"),
]


def main():
    print("加载知识库并建索引（首次会下载 embedding 模型）……")
    chunks = rag_core.build_knowledge_base(KNOWLEDGE_DIR)
    n = rag_core.index(chunks)
    print(f"共 {n} 个知识块\n")

    print("=" * 60)
    for q, expect in TEST_QUESTIONS:
        print(f"\n问题：{q}")
        print(f"预期命中：{expect}")
        results = rag_core.retrieve(q, top_k=3)
        for i, r in enumerate(results, 1):
            flag = "✅" if expect.split("·")[0] in r["source"] else "  "
            print(f"  {flag} Top{i} [{r['score']:.3f}] {r['source']}")
    print("\n" + "=" * 60)
    print("说明：✅ 表示命中了预期来源。若未命中，回去改切分/措辞/补资料。")


if __name__ == "__main__":
    main()
