# -*- coding: utf-8 -*-
"""
模块 8：PRTS Wiki 干员数据爬虫
================================

数据来源：https://prts.wiki （明日方舟中文玩家 Wiki）
仅用于学习研究用途，数据版权归原作者（鹰角网络）与 PRTS Wiki 社区所有。

爬取纪律（必须遵守，避免给服务器造成压力）：
    1. 每次 HTTP 请求之间间隔 >= 1 秒（time.sleep(1) 节流）；
    2. 超时 / 5xx 错误最多重试 3 次，每次重试间隔 2 秒；
    3. 404（页面不存在）只记录错误并跳过，不让整个流程崩溃；
    4. 所有请求带 User-Agent，注明学习用途。

解析策略（对应 PLAN.md 风险 R1）：
    优先使用 MediaWiki API 拿 wikitext 源码再用正则提取
        https://prts.wiki/api.php?action=parse&page={name}/语音记录&prop=wikitext&format=json
    wikitext 中语音表格的结构为：
        |标题1=任命助理
        |台词1={{VoiceData/word|中文|博士，您工作辛苦了。}}{{VoiceData/word|日文|...}}...
        |条件1=提升至精英阶段1以查看
    相比解析渲染后的 HTML，wikitext 结构稳定、无音频按钮残留，失败时才降级
    用 BeautifulSoup 解析渲染页面。

运行方式：
    python -m src.crawler.prts_crawler
    （会爬取 阿米娅 / 凯尔希 / 银灰 / W / 能天使 共 5 位干员）
"""

import json
import re
import time
import urllib.parse
from datetime import date
from pathlib import Path

import requests
from bs4 import BeautifulSoup

# 项目根目录 = 本文件向上三级（src/crawler/prts_crawler.py -> 项目根）
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 原始数据落盘目录：data/raw/operators/{干员名}.json
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "operators"

# PRTS Wiki 的 MediaWiki API 与页面 URL 前缀
API_URL = "https://prts.wiki/api.php"
PAGE_URL = "https://prts.wiki/w/"

# 语音标题 -> 类型分类 的映射规则（按优先级顺序匹配，先命中先生效。
# 注意"信赖提升后交谈"同时含"信赖"与"交谈"，按需求归为 trust，故"信赖"排在前面）
TYPE_RULES = [
    ("信赖", "trust"),
    ("任命", "appointment"),   # 任命助理 / 任命队长
    ("作战", "combat"),        # 作战中1~4
    ("闲置", "idle"),
    ("交谈", "conversation"),  # 交谈 / 晋升后交谈
    # 其余（干员报到 / 部署 / 编入队伍 / 问候 / 观看作战记录 / 新年祝福 等）-> other
]
DEFAULT_TYPE = "other"


class PRTSCrawler:
    """PRTS Wiki 干员语音与档案爬虫。

    用法示例：
        crawler = PRTSCrawler()
        voice_lines = crawler.fetch_voice_lines("阿米娅")
        profile = crawler.fetch_profile("阿米娅")
        crawler.save_raw_data("阿米娅", voice_lines, profile)
    """

    def __init__(self, timeout: int = 15, max_retries: int = 3):
        """
        :param timeout:      单次请求超时秒数
        :param max_retries:  超时 / 5xx 时的最大重试次数
        """
        self.timeout = timeout
        self.max_retries = max_retries
        self._last_request_ts = 0.0  # 上次请求时间戳，用于 >=1s 节流

        # 复用 Session（连接池），并统一设置注明学习用途的 User-Agent
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "GameNPC-Forge/0.1 (https://prts.wiki; "
                "student learning project for LoRA/DPO fine-tuning, "
                "non-commercial, rate-limited)"
            )
        })

    # ------------------------------------------------------------------
    # 底层 HTTP：节流 + 重试 + 404 跳过
    # ------------------------------------------------------------------

    def _throttle(self) -> None:
        """保证两次请求间隔 >= 1 秒。"""
        elapsed = time.time() - self._last_request_ts
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)

    def _get(self, url: str) -> requests.Response | None:
        """带节流与重试的 GET 请求。

        - 超时 / 连接错误 / 5xx：最多重试 max_retries 次，间隔 2 秒；
        - 404：打印错误并返回 None（页面不存在，由调用方跳过）；
        - 全部重试失败：返回 None 而不抛异常，保证批量任务不中断。
        """
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, timeout=self.timeout)
                self._last_request_ts = time.time()
            except (requests.exceptions.Timeout,
                    requests.exceptions.ConnectionError) as exc:
                self._last_request_ts = time.time()
                print(f"  [警告] 请求失败（第 {attempt}/{self.max_retries} 次）：{exc}")
                if attempt < self.max_retries:
                    time.sleep(2)
                continue

            if resp.status_code == 404:
                print(f"  [错误] 页面不存在（404），已跳过：{url}")
                return None
            if resp.status_code >= 500:
                print(f"  [警告] 服务器错误 {resp.status_code}"
                      f"（第 {attempt}/{self.max_retries} 次）：{url}")
                if attempt < self.max_retries:
                    time.sleep(2)
                continue

            resp.raise_for_status()  # 其他 4xx 等异常状态直接抛出（属于意外情况）
            return resp

        print(f"  [错误] 重试 {self.max_retries} 次后仍失败，已跳过：{url}")
        return None

    def _fetch_wikitext(self, page: str) -> str | None:
        """通过 MediaWiki API 获取页面 wikitext 源码，失败返回 None。"""
        params = {
            "action": "parse",
            "page": page,
            "prop": "wikitext",
            "format": "json",
        }
        url = f"{API_URL}?{urllib.parse.urlencode(params)}"
        resp = self._get(url)
        if resp is None:
            return None
        try:
            data = resp.json()
        except ValueError:
            print(f"  [错误] API 返回的不是合法 JSON：{page}")
            return None
        if "error" in data:  # 页面不存在时 API 返回 {"error": {...}}
            print(f"  [错误] API 报错：{data['error'].get('info', data['error'])}")
            return None
        return data["parse"]["wikitext"]["*"]

    # ------------------------------------------------------------------
    # 文本清洗小工具
    # ------------------------------------------------------------------

    @staticmethod
    def _strip_templates(text: str) -> str:
        """去除残留的 {{...}} 模板（处理简单嵌套），并清理多余空白。"""
        prev = None
        # 反复去除最内层模板，直到没有 {{ 为止（应对 {{a|{{b}}}} 这类嵌套）
        while prev != text:
            prev = text
            text = re.sub(r"\{\{[^{}]*\}\}", "", text)
        return text.strip()

    @classmethod
    def _clean_line_text(cls, text: str) -> str:
        """清洗单条台词文本：

        - {{DrName}} / {{DrName|前缀=...}} 占位符替换为"博士"；
        - 剔除解锁条件标注（如"（提升至精英阶段1以查看）"）；
        - 剔除剩余模板与多余空白。
        """
        text = re.sub(r"\{\{DrName[^}]*\}\}", "博士", text)
        text = re.sub(r"[（(]\s*提升[^）)]*[）)]", "", text)
        text = cls._strip_templates(text)
        text = re.sub(r"\s+", "", text)  # 台词中的换行/空格都是排版残留
        return text

    @staticmethod
    def _title_to_type(title: str) -> str:
        """按 TYPE_RULES 把语音标题映射为类型分类。"""
        for keyword, type_name in TYPE_RULES:
            if keyword in title:
                return type_name
        return DEFAULT_TYPE

    # ------------------------------------------------------------------
    # 语音台词：API wikitext 优先，BeautifulSoup 降级
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_chinese_word(raw: str) -> str | None:
        """从台词值中提取 {{VoiceData/word|中文|...}} 的中文内容。

        不能用非贪婪正则直接匹配，因为台词正文里可能嵌套 {{DrName}} 等模板
        （如"嘿嘿，{{DrName}}，悄悄告诉你……"），非贪婪匹配会在内层模板的
        第一个 }} 处提前截断。这里用花括号配平的方式手动扫描：从模板头开始，
        {{ 深度 +1、}} 深度 -1，深度归零处才是模板真正的结束。
        """
        prefix = "{{VoiceData/word|中文|"
        start = raw.find(prefix)
        if start == -1:
            return None
        i = start + len(prefix)
        depth, j = 1, i  # 已经进入一层 {{
        while j < len(raw):
            two = raw[j:j + 2]
            if two == "{{":
                depth += 1
                j += 2
            elif two == "}}":
                depth -= 1
                j += 2
                if depth == 0:
                    return raw[i:j - 2]
            else:
                j += 1
        return None  # 括号不配平（页面损坏），视为无中文

    def _parse_voice_wikitext(self, wikitext: str) -> list[dict]:
        """从 wikitext 的 VoiceTable 模板中提取台词。

        结构示例：
            |标题1=任命助理
            |台词1={{VoiceData/word|中文|博士，您工作辛苦了。}}{{VoiceData/word|日文|...}}
        """
        # 标题：|标题N=xxx
        titles = {int(n): t.strip()
                  for n, t in re.findall(r"\|标题(\d+)=([^\n]*)", wikitext)}
        results = []
        # 台词：|台词N=...（同一行内），其中可能含多语种模板，只取中文
        for n, raw in re.findall(r"\|台词(\d+)=([^\n]*)", wikitext):
            n = int(n)
            zh = self._extract_chinese_word(raw)
            if zh is None:
                continue  # 该条没有中文台词（极少数情况），跳过
            text = self._clean_line_text(zh)
            title = titles.get(n, "")
            if not text or not title:
                continue
            results.append({
                "title": title,
                "text": text,
                "type": self._title_to_type(title),
            })
        # 按编号排序，保持页面原始顺序
        return results

    def _parse_voice_html(self, html: str) -> list[dict]:
        """降级方案：用 BeautifulSoup 解析渲染后的语音记录页。

        渲染页是 MediaWiki 表格，结构为 标题单元格 + 台词单元格（含音频按钮、
        多语文本）。提取规则：每个 <tr> 内第一个单元格视为标题，其余单元格文本
        拼接后按清洗规则只保留中文部分。
        """
        soup = BeautifulSoup(html, "html.parser")
        results = []
        # 日语假名正则：用于剔除混入的日语原文
        kana_re = re.compile(r"[ぁ-ゟ゠-ヿ]")
        for row in soup.find_all("tr"):
            cells = row.find_all(["th", "td"])
            if len(cells) < 2:
                continue
            title = cells[0].get_text(strip=True)
            if not title or title in ("标题", "语音记录"):
                continue
            # 去掉音频按钮等残留元素
            for junk in cells[1].find_all(["button", "audio"]):
                junk.decompose()
            raw_text = cells[1].get_text(" ", strip=True)
            # 逐段剔除含假名的片段（日语原文），保留中文
            kept = [seg for seg in re.split(r"[\n/]+", raw_text)
                    if seg and not kana_re.search(seg)]
            text = self._clean_line_text("".join(kept))
            if not text:
                continue
            results.append({
                "title": title,
                "text": text,
                "type": self._title_to_type(title),
            })
        return results

    def fetch_voice_lines(self, operator_name: str) -> list[dict]:
        """抓取某位干员的全部语音台词，返回 List[{title, text, type}]。

        优先 MediaWiki API（wikitext），失败时降级 BeautifulSoup 解析渲染 HTML。
        两种途径都失败则返回空列表（不抛异常，由批量入口记录）。
        """
        page = f"{operator_name}/语音记录"

        # --- 途径 1：MediaWiki API ---
        wikitext = self._fetch_wikitext(page)
        if wikitext:
            lines = self._parse_voice_wikitext(wikitext)
            if lines:
                print(f"  [信息] {operator_name}：API 提取到 {len(lines)} 条台词")
                return lines
            print(f"  [警告] {operator_name}：API 成功但未解析出台词，尝试降级 HTML")

        # --- 途径 2：BeautifulSoup 解析渲染页（URL 需 quote 中文） ---
        url = PAGE_URL + urllib.parse.quote(page)
        resp = self._get(url)
        if resp is None:
            print(f"  [错误] {operator_name}：语音页抓取失败")
            return []
        lines = self._parse_voice_html(resp.text)
        print(f"  [信息] {operator_name}：HTML 降级解析到 {len(lines)} 条台词")
        return lines

    # ------------------------------------------------------------------
    # 干员档案
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_wiki_markup(text: str) -> str:
        """清洗 wikitext 标记：模板、内部链接、HTML 标签、多余空白。"""
        text = re.sub(r"<br\s*/?>", "，", text)          # 换行标签转为逗号
        text = re.sub(r"<[^>]+>", "", text)              # 其余 HTML 标签
        text = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", text)  # [[a|b]] -> b
        text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)            # [[a]] -> a
        # 反复去最内层模板
        prev = None
        while prev != text:
            prev = text
            text = re.sub(r"\{\{[^{}]*\}\}", "", text)
        text = re.sub(r"[ \t]+", "", text)
        return text.strip()

    def _parse_profile_wikitext(self, wikitext: str) -> dict:
        """从干员主页 wikitext 提取档案字段。

        字段来源（CharinfoV2 / 人员档案 模板）：
            codename   <- |干员外文名=
            profession <- |职业=
            faction    <- |所属国家=（为空时依次回退 所属组织/所属团队/所属势力）
            description<- 客观履历 + 基础档案 文本
        """
        def field(name: str) -> str:
            m = re.search(rf"\|{name}=([^\n|]*)", wikitext)
            return self._clean_wiki_markup(m.group(1)) if m else ""

        codename = field("干员外文名")
        profession = field("职业")
        faction = (field("所属国家") or field("所属组织")
                   or field("所属团队") or field("所属势力"))

        # 档案文本：|档案N=标题 ... |档案N文本=多行文本（直到下一个 |档案 或 }}）
        titles = dict(re.findall(r"\|档案(\d+)=([^\n|]*)", wikitext))
        texts = dict(re.findall(
            r"\|档案(\d+)文本=(.*?)(?=\n\|档案\d|\n\}\})",
            wikitext, re.S))
        desc_parts = []
        for n, title in titles.items():
            # 只要"客观履历"和"基础档案"，这两个最接近"干员介绍"
            if title.strip() in ("客观履历", "基础档案") and n in texts:
                cleaned = self._clean_wiki_markup(texts[n])
                if cleaned and not cleaned.startswith("？"):  # 未解密档案全是问号
                    desc_parts.append(cleaned)
        description = "\n".join(desc_parts)

        return {
            "codename": codename,
            "profession": profession,
            "faction": faction,
            "description": description,
        }

    def _parse_profile_html(self, html: str) -> dict:
        """降级方案：BeautifulSoup 解析渲染后的干员主页信息表。"""
        soup = BeautifulSoup(html, "html.parser")
        result = {"codename": "", "profession": "", "faction": "",
                  "description": ""}
        # 信息表通常是键值对表格：th 为字段名，td 为值
        kv = {}
        for row in soup.find_all("tr"):
            th, td = row.find("th"), row.find("td")
            if th and td:
                kv[th.get_text(strip=True)] = td.get_text(strip=True)
        result["profession"] = kv.get("职业", "")
        result["faction"] = kv.get("所属国家", "") or kv.get("所属势力", "")
        # codename 从页面标题区域的外文名兜底
        if soup.title and soup.title.string:
            m = re.search(r"([A-Za-z][A-Za-z' ]*)", soup.title.string)
            if m:
                result["codename"] = m.group(1).strip()
        return result

    def _summarize_personality(self, description: str,
                               profession: str = "") -> str:
        """基于关键词规则，从档案描述概括一段性格描述。

        规则表：档案中出现某些关键词 -> 追加对应的性格短语，去重后拼接成
        一段概括；都没有命中时返回通用的兜底描述。
        """
        rules = [
            (["领袖", "领导", "责任"], "身为领导者，责任感强，深受大家信任"),
            (["温柔", "温和", "关心", "照顾", "守护"], "温柔体贴，总是关心和守护着身边的人"),
            (["冷静", "理性", "严肃", "寡言"], "冷静理性，说话严谨而克制"),
            (["活泼", "开朗", "笑容", "乐观"], "活泼开朗，脸上常挂着笑容"),
            (["成熟", "沉稳"], "性格沉稳，处事老练"),
            (["孤独", "寂寞", "过去", "记忆"], "背负着沉重的过去，偶尔流露出孤独与迷茫"),
            (["战斗", "战场", "厮杀"], "习惯了战场，对战斗有着自己的执着"),
            (["音乐", "小提琴", "歌"], "喜爱音乐，有着文艺细腻的一面"),
        ]
        traits = []
        for keywords, trait in rules:
            if any(k in description for k in keywords) and trait not in traits:
                traits.append(trait)
        # "医者仁心"仅当职业确为医疗相关时才追加，避免非医疗干员
        # 因档案里顺带提到救治/医疗而被误标（如 W 的雇佣兵履历）
        if any(k in profession for k in ("医疗", "医")):
            traits.append("有着医者的仁心，把救治他人视为使命")
        if not traits:
            return "性格鲜明的干员，言语间流露出独特的个人风格。"
        return "。".join(traits[:4]) + "。"  # 最多取 4 条，避免过长

    def fetch_profile(self, operator_name: str) -> dict:
        """抓取干员档案，返回 {codename, profession, faction, description, personality}。

        字段缺失时留空字符串，不抛异常（PLAN.md：档案页字段不全时留空即可）。
        """
        profile = {"codename": "", "profession": "", "faction": "",
                   "description": "", "personality": ""}

        wikitext = self._fetch_wikitext(operator_name)
        if wikitext:
            profile.update(self._parse_profile_wikitext(wikitext))
        else:
            # 降级：渲染 HTML
            url = PAGE_URL + urllib.parse.quote(operator_name)
            resp = self._get(url)
            if resp is None:
                print(f"  [错误] {operator_name}：档案页抓取失败，档案字段留空")
                return profile
            profile.update(self._parse_profile_html(resp.text))

        # personality 由档案描述 + 关键词规则生成（医疗干员才可能带"医者仁心"）
        profile["personality"] = self._summarize_personality(
            profile.get("description", ""), profile.get("profession", ""))
        return profile

    # ------------------------------------------------------------------
    # 落盘与批量入口
    # ------------------------------------------------------------------

    def save_raw_data(self, operator_name: str, voice_lines: list[dict],
                      profile: dict) -> Path:
        """保存原始数据到 data/raw/operators/{operator_name}.json。"""
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        out_path = RAW_DIR / f"{operator_name}.json"
        payload = {
            "name": operator_name,
            "codename": profile.get("codename", ""),
            "profession": profile.get("profession", ""),
            "faction": profile.get("faction", ""),
            "profile": profile.get("description", ""),
            "personality": profile.get("personality", ""),
            "voice_lines": voice_lines,
            "source": "prts.wiki",
            "crawled_at": date.today().isoformat(),
        }
        # Windows 环境统一显式 utf-8；ensure_ascii=False 保留中文原文
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"  [信息] 已保存：{out_path}（{len(voice_lines)} 条台词）")
        return out_path

    def fetch_all(self, operators: list[str]) -> dict[str, Path]:
        """批量爬取并保存，返回 {干员名: 保存路径}（失败的干员不出现在结果中）。"""
        saved = {}
        for name in operators:
            print(f"[爬取] {name}")
            try:
                voice_lines = self.fetch_voice_lines(name)
                profile = self.fetch_profile(name)
                if not voice_lines:
                    print(f"  [错误] {name} 未抓到任何台词，跳过保存")
                    continue
                saved[name] = self.save_raw_data(name, voice_lines, profile)
            except Exception as exc:  # 兜底：单个干员失败不影响其余
                print(f"  [错误] {name} 爬取过程中发生未预期异常：{exc}")
        return saved


if __name__ == "__main__":
    # 目标干员清单（W 的页面名就是单个字母 "W"）
    OPERATORS = ["阿米娅", "凯尔希", "银灰", "W", "能天使"]

    crawler = PRTSCrawler()
    results = crawler.fetch_all(OPERATORS)

    print("\n===== 爬取结果汇总 =====")
    for name in OPERATORS:
        if name in results:
            with open(results[name], encoding="utf-8") as f:
                n = len(json.load(f)["voice_lines"])
            print(f"  {name}: {n} 条台词 -> {results[name]}")
        else:
            print(f"  {name}: 失败")
    print(f"成功 {len(results)}/{len(OPERATORS)} 位干员")
