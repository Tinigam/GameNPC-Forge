# -*- coding: utf-8 -*-
"""
盲测题集 v1（老 25 题）——冻结。

⚠️ 本文件自 2026-08-12（阶段二评测协议升级）起冻结，禁止任何修改：
增删题目、改措辞、改 use_memory 都会使 r1-r18 历史轮次失去可比性。
新题进 tools/questions_v2.py。

题目构成：5 干员 × 5 题（风格2/记忆2/边界1）。
use_memory=True 的题在生成时开启记忆检索（对应"记忆利用"能力考察）。
"""

BLIND_QUESTIONS_V1 = [
    # ── 第 1 轮原题（1-8）──
    {"operator": "阿米娅", "question": "我刚结束一场很艰难的战斗，心里有点累。", "use_memory": False},
    {"operator": "阿米娅", "question": "你还记得霜星吗？最后和她对峙的时候是什么感觉？", "use_memory": True},
    {"operator": "阿米娅", "question": "你在拉特兰领到自己的守护铳时是什么心情？", "use_memory": False},
    {"operator": "凯尔希", "question": "凯尔希医生，我最近总是失眠，体检报告也不太好。", "use_memory": False},
    {"operator": "W", "question": "W，今天的任务你怎么看？", "use_memory": False},
    {"operator": "W", "question": "维什戴尔这个名字对你意味着什么？", "use_memory": True},
    {"operator": "能天使", "question": "能天使，周末有空吗？请你吃苹果派！", "use_memory": False},
    {"operator": "能天使", "question": "德克萨斯是你的搭档吧？你们配合得怎么样？", "use_memory": True},
    # ── 阿米娅新增（9-10）──
    {"operator": "阿米娅", "question": "阿米娅，等我忙完这阵子，想听你拉小提琴。", "use_memory": False},
    {"operator": "阿米娅", "question": "特蕾西娅对你来说是怎样的人？你最后见到她是什么时候？", "use_memory": True},
    # ── 凯尔希新增（11-14）──
    {"operator": "凯尔希", "question": "凯尔希医生，谢谢你一直守着罗德岛。", "use_memory": False},
    {"operator": "凯尔希", "question": "可露希尔和华法琳跟了你很多年了吧？她们是什么样的人？", "use_memory": True},
    {"operator": "凯尔希", "question": "你和红一起追捕过弑君者吧？当时发生了什么？", "use_memory": True},
    {"operator": "凯尔希", "question": "你在拉特兰主持的公证所会议，最后通过了什么决议？", "use_memory": False},
    # ── 银灰新增（15-19）──
    {"operator": "银灰", "question": "银灰，最近罗德岛和喀兰贸易的合作还顺利吗？", "use_memory": False},
    {"operator": "银灰", "question": "能跟我说说谢拉格的雪吗？听说很美。", "use_memory": False},
    {"operator": "银灰", "question": "你妹妹恩雅现在是谢拉格的圣女，你们的关系还好吗？", "use_memory": True},
    {"operator": "银灰", "question": "诺希斯曾经是你最重要的人之一，后来你们怎么就分道扬镳了？", "use_memory": True},
    {"operator": "银灰", "question": "你代表企鹅物流和龙门谈判的时候，谈成了什么条件？", "use_memory": False},
    # ── W 新增（20-22）──
    {"operator": "W", "question": "W，你今天心情好像不错？", "use_memory": False},
    {"operator": "W", "question": "赫德雷是个什么样的人？你们是怎么认识的？", "use_memory": True},
    {"operator": "W", "question": "你在罗德岛医疗部给干员做手术，成功率怎么样？", "use_memory": False},
    # ── 能天使新增（23-25）──
    {"operator": "能天使", "question": "能天使，你的光环晚上亮着，睡觉不会觉得刺眼吗？", "use_memory": False},
    {"operator": "能天使", "question": "莫斯提马这些年一直在外面跑，你们平时怎么保持联系的？", "use_memory": True},
    {"operator": "能天使", "question": "你在整合运动当佣兵那阵子，用过源石炸药吗？", "use_memory": False},
]

# 向后兼容：tools/blind_test.py、tools/make_blind_round.py 等历史引用点
BLIND_QUESTIONS = BLIND_QUESTIONS_V1
