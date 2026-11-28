#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NLP 總裁攻略文字冒險遊戲（Lab 2.2）
===================================
基於 Python 3、openai==0.28.1（openai.ChatCompletion.create）與 tiktoken 的 CLI 文字冒險遊戲。

核心架構包含：
1. GPT 封裝類別：支援 config.json 模型設定（預設 gpt-5-nano，自動套用 reasoning_effort="minimal"
   與 max_completion_tokens）以及 tiktoken Token 計算與長文本截斷。
2. 主角基礎設定（預設「林知夏」）：支援自訂姓名與顧問專長背景，連動總裁對玩家的稱呼變化。
3. 友善加減分平衡與好感筆記系統：
   - 移除刻板屬性括號標籤；總裁檔案中的「★好感筆記」預設維持開啟，並隨互動持續累積新觀察與忌諱線索。
   - 單回合提供 4 種回應方式：1~3 為 OpenAI 依當下情境動態生成的三個不同面向回覆（專業破局／溫柔體察／機智交鋒），
     4 為玩家自行輸入對話或行動。
   - 通關條件：任意一位總裁達成 affection >= 100 且 trust >= 80。
   - 溫和扣分機制：一般合理互動皆穩定加分，僅在明顯失言或故意踩雷時溫和扣分（單輪最多 -12，解約底線放寬至 -50）。
4. 四階段核心 LLM 任務鏈（含多種任務型態與「消化自身輸出」自我反思／事實校準機制）：
   - 任務 1：情境與三面向選項生成（Scenario & 3-Aspect Options Generation）
   - 任務 2：玩家回應分析、加減分評定與觀察線索提煉（Structured Evaluation — JSON 輸出 + 健壯解析）
   - 任務 3：總裁回應生成 ＋ 自我反思潤飾（Step 3a 初稿 → Step 3b 人設校準）
   - 任務 4：結局專屬回顧生成 ＋ 事實核對（Step 4a 初稿回顧 → Step 4b 比對 state.log 消除幻覺）
"""

import json
import os
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openai
import tiktoken

# 若標準輸出被重導向（如測試管線），確保使用 UTF-8 編碼避免亂碼；
# 在 Windows 互動式終端機保留原生 Console IO 以支援中文輸入與顯示。
if hasattr(sys.stdout, "isatty") and not sys.stdout.isatty():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stdin, "isatty") and not sys.stdin.isatty():
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent


# ==============================================================================
# 工具函式：設定讀取、主角稱呼拆解與健壯 JSON 解析（任務 1 & 任務 2 防呆機制）
# ==============================================================================
def load_config(config_path: Path) -> Dict[str, Any]:
    """讀取 config.json 設定檔，若部分欄位缺漏則補上安全預設值。"""
    default_config: Dict[str, Any] = {
        "model_name": "gpt-5-nano",
        "characters_dir": "static/characters",
        "player_profile_path": "static/player_profile.json",
        "state_dir": "state",
        "output_dir": "output",
        "character_order": ["gu_chen", "shen_muli", "lu_jinghe"],
        "target_affection": 100,
        "target_trust": 80,
        "blacklist_threshold": -30,
        "jealousy_affection_threshold": 50,
        "jealousy_probability": 0.5,
        "jealousy_penalty_min": 3,
        "jealousy_penalty_max": 5,
        "scene_rounds": 3,
        "min_player_input_length": 5,
        "max_log_tokens_for_scenario": 1800,
        "max_log_tokens_for_review": 6000,
    }
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        if "model" in user_cfg and "model_name" not in user_cfg:
            user_cfg["model_name"] = user_cfg["model"]
        default_config.update(user_cfg)
    return default_config


def load_player_template(profile_path: Path) -> Dict[str, Any]:
    """讀取 static/player_profile.json 主角預設模板。"""
    default_template: Dict[str, Any] = {
        "default_name": "林知夏",
        "age": 26,
        "organization": "星衡策略顧問（Stellaris Advisory）",
        "role": "獨立首席專案顧問",
        "background": (
            "海外頂尖商學院碩士畢業，曾參與兩起跨國企業危機救援案並成功逆轉局勢；"
            "今年剛回國受聘於頂尖獨立智庫「星衡策略顧問」，成為公司最年輕的專案負責人。"
        ),
        "core_project": (
            "「亞太智慧綠能園區暨國際城市策展計畫」——今年度商界規模最大的跨集團聯合開發案，"
            "同時牽動曜衡資本、慕鼎重工與景光傳媒三方角力，你是唯一獲准同時對接三位掌權者的核心協調顧問。"
        ),
        "specialties": [
            {
                "id": "finance_risk",
                "name": "財務精算與風險控管出身",
                "trait": "邏輯縝密、對數據與合約漏洞極度敏銳，處事冷靜俐落。",
            },
            {
                "id": "crisis_pr",
                "name": "危機公關與商業談判出身",
                "trait": "擅長察言觀色、輿論拆彈與心理博弈，言辭機敏有分寸。",
            },
            {
                "id": "strategy_ops",
                "name": "產業轉型與策略實戰出身",
                "trait": "沉穩務實、執行力極強，擅長將混亂龐雜的大型專案拆解落地。",
            },
        ],
    }
    if profile_path.exists():
        with open(profile_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        default_template.update(data)
    return default_template


def split_chinese_name(full_name: str) -> Tuple[str, str]:
    """從主角全名拆解姓氏與名字（供總裁依關係階段轉換稱呼，如「林顧問」→「知夏」）。"""
    clean = full_name.strip() or "林知夏"
    compound_surnames = (
        "歐陽", "司馬", "上官", "諸葛", "皇甫", "東方", "獨孤", "南宮", "夏侯", "尉遲", "公孫", "慕容"
    )
    for cs in compound_surnames:
        if clean.startswith(cs) and len(clean) > len(cs):
            return cs, clean[len(cs):]
    if len(clean) >= 3:
        return clean[0], clean[1:]
    if len(clean) == 2:
        return clean[0], clean
    return clean, clean


def enforce_ceo_persona_text(
    text: str, ceo_id: str, affection: int, player_given_name: str = "知夏"
) -> str:
    """
    清理 AI 格式殘留，並針對不苟言笑的角色（如顧琛、低好感沈慕禮）攔截 OOC 的亂笑描寫！
    """
    cleaned = clean_narrative_text(text, player_given_name=player_given_name)
    if not cleaned:
        return cleaned

    # 顧琛（好感 < 75 絕不笑）與沈慕禮（好感 < 50 嚴肅不笑）的防亂笑後處理保險絲
    no_smile = (ceo_id == "gu_chen" and affection < 75) or (
        ceo_id == "shen_muli" and affection < 50
    )
    if no_smile:
        smile_replacements = [
            ("微微一笑，", "神色平靜，"),
            ("微微一笑", "神色微緩"),
            ("溫柔地笑了笑", "目光微動"),
            ("輕笑一聲，", "淡聲開口，"),
            ("輕笑一聲", "神色淡然"),
            ("笑了笑，", "目光平靜地看著你，"),
            ("笑了笑", "略微頷首"),
            ("微笑著說", "語氣平穩地說"),
            ("笑著說", "淡聲說"),
            ("笑著開口", "沉聲開口"),
            ("笑著看向你", "抬眼看向你"),
            ("笑著點頭", "微微頷首"),
            ("露出微笑", "神色微緩"),
            ("嘴角揚起笑容", "神情維持著一貫的沉靜"),
        ]
        for bad_phrase, fixed_phrase in smile_replacements:
            cleaned = cleaned.replace(bad_phrase, fixed_phrase)

    return cleaned


def display_width(text: str) -> int:
    """計算終端機實際顯示寬度（中文字與全形符號計 2 格，半形英數計 1 格），避免排版跑位。"""
    w = 0
    for ch in str(text):
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            w += 2
        else:
            w += 1
    return w


def pad_cjk(text: str, target_width: int) -> str:
    """依終端機實際顯示寬度補齊右側空白，確保表格直線完美對齊。"""
    pad = max(0, target_width - display_width(text))
    return f"{text}{' ' * pad}"


def clean_narrative_text(text: str, player_given_name: str = "知夏") -> str:
    """
    清理小模型常見的 AI 格式殘留、假文青結尾說教、英文直引號與人稱錯亂。
    """
    if not text:
        return ""
    cleaned = text.strip()
    # 移除常見 AI 結構標籤行
    cleaned = re.sub(
        r"(?m)^\s*(?:[-*•]\s*)?(?:回應台詞|動作描述|動作|台詞|場景描寫|情境描寫)(?:（[^）]*）|\([^)]*\))?\s*[:：]\s*",
        "",
        cleaned,
    )
    # 移除每行開頭的 markdown 條列符號 "- "
    cleaned = re.sub(r"(?m)^\s*[-*•]\s+", "", cleaned)
    # 移除方括號舞台指示如 [微笑點頭...]
    cleaned = re.sub(r"\[[^\]]{2,30}\]", "", cleaned)
    # 將英文雙引號 "..." 轉為中文引號 「...」
    cleaned = re.sub(r'"([^"\n]{2,160})"', r"「\1」", cleaned)
    # 修正小模型偶爾在開頭誤寫「她點頭微笑，」代替玩家反應
    cleaned = re.sub(r"^她(?:點頭|微笑|點了點頭|輕輕點頭)[^，。]*[，。]\s*", "", cleaned)
    # 修正小模型常把「你」和主角名字當成兩個人的錯誤
    if player_given_name:
        cleaned = (
            cleaned.replace(f"你和{player_given_name}", "你")
            .replace(f"妳和{player_given_name}", "你")
            .replace(f"與{player_given_name}一起", "與你一起")
        )
    # 砍除引號「...」結束後，AI 最愛畫蛇添足補上的「保持恰到好處的距離／讓你掌握選擇主導權／安靜港灣」說教句！
    last_quote = cleaned.rfind("」")
    if last_quote != -1 and last_quote < len(cleaned) - 1:
        tail = cleaned[last_quote + 1 :].strip()
        ai_tail_markers = (
            "主導權",
            "選擇權",
            "恰到好處的距離",
            "保持距離",
            "安靜港灣",
            "心照不宣",
            "更深的專注",
            "留給妳空間",
            "留給你空間",
            "跟上你的節奏",
            "跟上妳的節奏",
            "時間慢慢落定",
        )
        if any(m in tail for m in ai_tail_markers):
            cleaned = cleaned[: last_quote + 1]
    # 台灣日常用語與異體字修正
    cleaned = (
        cleaned.replace("地鐵", "捷運")
        .replace("信息", "訊息")
        .replace("早上好", "早安")
        .replace("走着", "走著")
        .replace("看着", "看著")
        .replace("聽着", "聽著")
        .replace("陪着", "陪著")
    )
    # 修正重複引號（如「「 或 」」）與不對稱的多餘右引號
    cleaned = re.sub(r"「{2,}", "「", cleaned)
    cleaned = re.sub(r"」{2,}", "」", cleaned)
    fixed_lines: List[str] = []
    for ln in cleaned.splitlines():
        s_ln = ln.strip()
        while s_ln.count("」") > s_ln.count("「") and s_ln.endswith("」"):
            s_ln = s_ln[:-1].strip()
        # 若整行沒有左引號卻在中間或結尾殘留孤立的「」」
        if "「" not in s_ln and "」" in s_ln:
            s_ln = s_ln.replace("」", "")
        if s_ln:
            fixed_lines.append(s_ln)
    cleaned = "\n".join(fixed_lines)

    # 壓縮多餘空行
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def clean_option_text(text: str) -> str:
    """
    將 AI 生成的選項清理為純粹、自然的第一人稱口語句子，去除『選項1：』與句尾多餘標點。
    """
    t = str(text or "").strip().rstrip("，,、；;")
    # 移除開頭編號或「選項X：」
    t = re.sub(r"^(?:選項\s*[123一二三]\s*[:：\-—]?|[123][\.\、\)\s]+)", "", t).strip()
    # 移除括號面向提示如（專業面）
    t = re.sub(r"^[（\(][^）\)]{1,10}[）\)]\s*", "", t).strip()
    # 若 AI 寫成「你笑著說：「...」」，直接提取引號內或轉為乾淨口語
    quote_match = re.search(r"「([^」]{4,})」", t)
    if quote_match and re.match(r"^(?:你|妳|以|用|先)", t):
        prefix = t[: quote_match.start()].strip(" ，,：:")
        spoken = quote_match.group(1).strip()
        if any(w in prefix for w in ("口吻", "方式", "態度", "提議", "詢問", "答覆", "選項")):
            t = f"「{spoken}」"
    elif quote_match and t.endswith("」") and t.startswith("「"):
        t = f"「{quote_match.group(1).strip()}」"
    t = t.replace("地鐵", "捷運").replace("妳", "你")
    if not t.startswith("「"):
        t = "「" + t.lstrip("「\"'")
    if not t.endswith("」"):
        t = t.rstrip("」\"'，,") + "」"
    return t


def parse_scenario_and_options(
    raw_output: str, ceo_name: str = "總裁", player_given_name: str = "知夏"
) -> Tuple[str, List[str]]:
    """
    健壯解析任務 1 輸出的「當下情境」與「三個不同面向的真人感口語選項」。
    若 JSON 解析失敗，自動退回純文字擷取並提供三面向保底選項，絕不崩潰。
    """
    fallback_options = [
        "「這部分我剛剛看過了，我有想到一個更省事的做法，要不要聽聽看？」",
        "「看你今天好像都沒什麼休息，要不要先喝口東西喘一下，剩下的等會再說？」",
        "「先別管那個了，你覺得如果我現在原地倒立走路，會不會比較有靈感？」",
    ]

    if not raw_output or not isinstance(raw_output, str):
        return (
            f"{ceo_name}把手上的東西放下，抬頭看向剛走過來的你：「來得正好，剛剛還在想事情，你有空聊兩句嗎？」",
            fallback_options,
        )

    cleaned = raw_output.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    parsed: Optional[Dict[str, Any]] = None
    try:
        candidate = json.loads(cleaned)
        if isinstance(candidate, dict):
            parsed = candidate
    except Exception:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            json_str_fixed = re.sub(r",\s*([\}\]])", r"\1", match.group(0))
            try:
                candidate = json.loads(json_str_fixed)
                if isinstance(candidate, dict):
                    parsed = candidate
            except Exception:
                pass

    if parsed is not None:
        scenario = clean_narrative_text(
            str(parsed.get("scenario", "") or ""), player_given_name=player_given_name
        )
        raw_opts = parsed.get("options", [])
        valid_opts: List[str] = []
        if isinstance(raw_opts, list):
            for item in raw_opts:
                opt_clean = clean_option_text(str(item or ""))
                if len(opt_clean) >= 4:
                    valid_opts.append(opt_clean)
        while len(valid_opts) < 3:
            valid_opts.append(fallback_options[len(valid_opts)])
        if scenario:
            return scenario, valid_opts[:3]

    return clean_narrative_text(cleaned, player_given_name=player_given_name), fallback_options


def parse_followup_options(raw_output: str) -> List[str]:
    """
    健壯解析連貫場景第 2~3 輪的「三句延續口語選項」。
    若 JSON 解析失敗，自動擷取引號台詞或回傳自然延續保底選項，絕不崩潰。
    """
    fallback_options = [
        "「聽你這麼說我就放心一點了，那接下來我們先從哪邊開始？」",
        "「原來你是這樣想的，平常看你很少提這些，今天算我賺到囉？」",
        "「其實我剛剛完全沒在聽你講話，我在算你一分鐘眨幾次眼睛，目前是十七次。」",
    ]

    if not raw_output or not isinstance(raw_output, str):
        return fallback_options

    cleaned = raw_output.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    parsed_list: Optional[List[Any]] = None
    try:
        candidate = json.loads(cleaned)
        if isinstance(candidate, dict) and isinstance(candidate.get("options"), list):
            parsed_list = candidate["options"]
        elif isinstance(candidate, list):
            parsed_list = candidate
    except Exception:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            json_str_fixed = re.sub(r",\s*([\}\]])", r"\1", match.group(0))
            try:
                candidate = json.loads(json_str_fixed)
                if isinstance(candidate, dict) and isinstance(candidate.get("options"), list):
                    parsed_list = candidate["options"]
            except Exception:
                pass

    valid_opts: List[str] = []
    if parsed_list:
        for item in parsed_list:
            opt_clean = clean_option_text(str(item or ""))
            if len(opt_clean) >= 4:
                valid_opts.append(opt_clean)
    else:
        for q in re.findall(r"「([^」]{4,60})」", cleaned):
            opt_clean = clean_option_text(f"「{q}」")
            if len(opt_clean) >= 4:
                valid_opts.append(opt_clean)

    while len(valid_opts) < 3:
        valid_opts.append(fallback_options[len(valid_opts)])
    return valid_opts[:3]


def parse_evaluation_json(raw_output: str, ceo_name: str = "總裁") -> Dict[str, Any]:
    """
    健壯的 JSON 解析函式（供任務 2 使用）。
    單輪加分嚴格維持在 10 分以內（+1 ~ +10），嚴重惡意扣分限制於 -8 ~ -1；
    若完全解析失敗則回傳安全的正向預設值，絕不讓主程式崩潰。
    """
    fallback: Dict[str, Any] = {
        "affection_delta": 5,
        "trust_delta": 4,
        "penalty_reason": "",
        "inner_thought": f"{ceo_name}靜靜看著你，目光微動，似乎對你剛才的應對頗有好感。",
        "clue_trait": "",
        "clue_plus": "",
        "clue_taboo": "",
    }

    if not raw_output or not isinstance(raw_output, str):
        return fallback

    cleaned = raw_output.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    parsed: Optional[Dict[str, Any]] = None

    # 第一層嘗試：直接解析
    try:
        candidate = json.loads(cleaned)
        if isinstance(candidate, dict):
            parsed = candidate
    except Exception:
        pass

    # 第二層嘗試：尋找最外層 {...} 並修正尾隨逗號後解析
    if parsed is None:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            json_str = match.group(0)
            json_str_fixed = re.sub(r",\s*\}", "}", json_str)
            try:
                candidate = json.loads(json_str_fixed)
                if isinstance(candidate, dict):
                    parsed = candidate
            except Exception:
                pass

    # 第三層嘗試：使用正規表達式逐欄位搶救
    if parsed is None:
        aff_match = re.search(r'"affection_delta"\s*:\s*(-?\d+)', cleaned)
        tru_match = re.search(r'"trust_delta"\s*:\s*(-?\d+)', cleaned)
        pen_match = re.search(r'"penalty_reason"\s*:\s*"([^"]*)"', cleaned)
        thought_match = re.search(r'"inner_thought"\s*:\s*"([^"]+)"', cleaned)
        trait_match = re.search(r'"clue_trait"\s*:\s*"([^"]*)"', cleaned)
        plus_match = re.search(r'"clue_plus"\s*:\s*"([^"]*)"', cleaned)
        taboo_match = re.search(r'"clue_taboo"\s*:\s*"([^"]*)"', cleaned)
        if aff_match or tru_match or thought_match:
            parsed = {
                "affection_delta": int(aff_match.group(1)) if aff_match else 5,
                "trust_delta": int(tru_match.group(1)) if tru_match else 4,
                "penalty_reason": pen_match.group(1).strip() if pen_match else "",
                "inner_thought": (
                    thought_match.group(1).strip()
                    if thought_match
                    else fallback["inner_thought"]
                ),
                "clue_trait": trait_match.group(1).strip() if trait_match else "",
                "clue_plus": plus_match.group(1).strip() if plus_match else "",
                "clue_taboo": taboo_match.group(1).strip() if taboo_match else "",
            }

    if parsed is None:
        return fallback

    # 單輪加減分範圍控制在 -15 ~ +10（加分上限 +10，荒謬或白目踩雷可扣至 -15）
    def _safe_int(val: Any, low: int, high: int, default: int = 5) -> int:
        try:
            num = int(round(float(val)))
            return max(low, min(high, num))
        except Exception:
            return default

    affection_delta = _safe_int(parsed.get("affection_delta", 5), -15, 10, default=5)
    trust_delta = _safe_int(parsed.get("trust_delta", 4), -15, 10, default=4)
    penalty_reason = str(parsed.get("penalty_reason", "") or "").strip()
    inner_thought = str(parsed.get("inner_thought", "") or "").strip()
    clue_trait = str(parsed.get("clue_trait", "") or "").strip()
    clue_plus = str(parsed.get("clue_plus", "") or "").strip()
    clue_taboo = str(parsed.get("clue_taboo", "") or "").strip()

    if not inner_thought:
        inner_thought = fallback["inner_thought"]
    if (affection_delta < 0 or trust_delta < 0) and not penalty_reason:
        penalty_reason = f"言行稍微觸碰到{ceo_name}在意的原則"

    return {
        "affection_delta": affection_delta,
        "trust_delta": trust_delta,
        "penalty_reason": penalty_reason,
        "inner_thought": inner_thought,
        "clue_trait": clue_trait,
        "clue_plus": clue_plus,
        "clue_taboo": clue_taboo,
    }


def format_progress_bar(value: int, target: int = 100, width: int = 12) -> str:
    """將數值格式化為視覺化進度條（支援負分警戒顯示，-30 即滿格警戒）。"""
    if value < 0:
        neg_fill = min(width, max(1, int(round(abs(value) / 30 * width))))
        return "!" * neg_fill + "░" * (width - neg_fill)
    ratio = max(0.0, min(1.0, value / max(1, target)))
    filled = int(round(ratio * width))
    return "█" * filled + "░" * (width - filled)


# ==============================================================================
# GPT API 封裝類別（遵循 openai==0.28.1 規範與 tiktoken Token 管理）
# ==============================================================================
class GPTClient:
    """封裝 openai.ChatCompletion.create 與 tiktoken 編碼器。"""

    def __init__(self, model_name: str = "gpt-5-nano", api_key: Optional[str] = None):
        self.model_name = model_name.strip() or "gpt-5-nano"
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

        # 啟動時優先讀取環境變數 OPENAI_API_KEY 或專案目錄 .env，若無則透過 input 讓玩家輸入
        resolved_key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
        if not resolved_key:
            env_path = BASE_DIR / ".env"
            if env_path.exists():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    s_line = line.strip()
                    if s_line.startswith("OPENAI_API_KEY="):
                        resolved_key = s_line.split("=", 1)[1].strip().strip("\"'")
                        break
        while not resolved_key:
            resolved_key = input("OpenAI API Key: ").strip()
            if not resolved_key:
                print("[提示] API Key 不可為空，請重新輸入。")
        openai.api_key = resolved_key

        # 初始化 tiktoken 編碼器（相容舊版 tiktoken 未收錄 gpt-5-nano 名稱的情況）
        self.encoder = self._init_encoder(self.model_name)

    @staticmethod
    def _init_encoder(model_name: str):
        try:
            return tiktoken.encoding_for_model(model_name)
        except Exception:
            try:
                return tiktoken.get_encoding("o200k_base")
            except Exception:
                return tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self.encoder.encode(text))

    def trim_text_by_tokens(
        self, text: str, max_tokens: int, keep_tail: bool = True
    ) -> str:
        """使用 tiktoken 將過長的紀錄裁剪至指定 Token 上限內，避免超出 Context Window。"""
        if not text:
            return ""
        tokens = self.encoder.encode(text)
        if len(tokens) <= max_tokens:
            return text
        if keep_tail:
            trimmed = self.encoder.decode(tokens[-max_tokens:])
            return "...（前略）...\n" + trimmed
        trimmed = self.encoder.decode(tokens[:max_tokens])
        return trimmed + "\n...（後略）..."

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1200,
        temperature: float = 0.7,
        retries: int = 3,
    ) -> str:
        """
        呼叫 openai.ChatCompletion.create（相容 openai==0.28.1）。
        若模型名稱以 gpt-5 開頭，自動加上 reasoning_effort="minimal" 並使用 max_completion_tokens。
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        current_max_tokens = max_tokens
        last_error: Optional[Exception] = None

        for attempt in range(1, retries + 1):
            params: Dict[str, Any] = {
                "model": self.model_name,
                "messages": messages,
            }
            if self.model_name.startswith("gpt-5"):
                params["reasoning_effort"] = "low"
                params["max_completion_tokens"] = max(2200, current_max_tokens + 1200)
            else:
                params["max_tokens"] = current_max_tokens
                params["temperature"] = temperature

            try:
                response = openai.ChatCompletion.create(**params)
                usage = response.get("usage", {})
                self.total_prompt_tokens += int(usage.get("prompt_tokens", 0))
                self.total_completion_tokens += int(usage.get("completion_tokens", 0))

                choice = response["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                finish_reason = choice.get("finish_reason", "")

                if not content and finish_reason == "length" and attempt < retries:
                    current_max_tokens = current_max_tokens * 2
                    continue

                if content:
                    return content
            except Exception as exc:
                last_error = exc
                err_name = type(exc).__name__
                if "AuthenticationError" in err_name or "Incorrect API key" in str(exc):
                    raise RuntimeError(
                        f"OpenAI API Key 驗證失敗，請確認金鑰是否正確。詳細訊息：{exc}"
                    ) from exc
                if attempt < retries:
                    wait_sec = 1.5 * attempt
                    print(
                        f"[系統提示] API 呼叫暫時異常（{err_name}），{wait_sec:.1f} 秒後重試（{attempt}/{retries}）..."
                    )
                    time.sleep(wait_sec)

        raise RuntimeError(f"呼叫 OpenAI API 失敗：{last_error}")


# ==============================================================================
# 遊戲狀態管理類別（含主角設定、好感筆記、溫和扣分與 state.log 紀錄）
# ==============================================================================
class GameState:
    """管理單一存檔的主角資料、回合數、三位總裁獨立數值與觀察筆記、以及完整遊玩日誌 state.log。"""

    def __init__(
        self,
        save_id: str,
        character_ids: List[str],
        state_dir: Path,
        player_info: Optional[Dict[str, Any]] = None,
        target_affection: int = 100,
        target_trust: int = 80,
        blacklist_threshold: int = -30,
    ):
        self.save_id = str(save_id)
        self.state_dir = state_dir
        self.target_affection = target_affection
        self.target_trust = target_trust
        self.blacklist_threshold = blacklist_threshold

        default_player = {
            "name": "林知夏",
            "surname": "林",
            "given_name": "知夏",
            "age": 26,
            "organization": "星衡策略顧問（Stellaris Advisory）",
            "role": "獨立首席專案顧問",
            "specialty_name": "財務精算與風險控管出身",
            "specialty_trait": "邏輯縝密、對數據與合約漏洞極度敏銳，處事冷靜俐落。",
            "background": (
                "海外頂尖商學院碩士畢業，曾參與兩起跨國企業危機救援案並成功逆轉局勢；"
                "今年剛回國受聘於頂尖獨立智庫「星衡策略顧問」，成為最年輕的專案負責人。"
            ),
            "core_project": "亞太智慧綠能園區暨國際城市策展計畫",
        }
        if player_info:
            default_player.update(player_info)
        self.player: Dict[str, Any] = default_player

        self.turn: int = 0
        self.ended: bool = False
        self.cleared_ceo: Optional[str] = None
        self.used_scenes: List[str] = []
        self.characters: Dict[str, Dict[str, Any]] = {
            cid: {
                "affection": 0,
                "trust": 0,
                "interactions": 0,
                "blacklisted": False,
                "ever_below_zero": False,
                "discovered_traits": [],
                "discovered_plus": [],
                "discovered_taboos": [],
                "past_scenes": [],
                "triggered_milestones": [],
            }
            for cid in character_ids
        }
        self.log: str = self._build_initial_log()

    def _build_initial_log(self) -> str:
        p = self.player
        return (
            "##################################################\n"
            f"# 專案顧問日誌：{p['name']}（{p['organization']}）\n"
            "##################################################\n\n"
            f"你是{p['name']}（{p['age']}歲），{p['organization']}的{p['role']}（{p['specialty_name']}）。\n"
            f"{p['background']}\n\n"
            "這次你負責協調一項跨集團合作案，需要同時跟三位集團負責人打交道：\n"
            "- 曜衡資本創辦人兼執行長「顧琛」\n"
            "- 慕鼎重工代理執行長「沈慕禮」\n"
            "- 景光傳媒董事長「陸景和」\n\n"
            f"通關目標：在工作與日常相處中，讓任意一位總裁的「好感度 >= {self.target_affection}」且「信任度 >= {self.target_trust}」。\n"
        )

    @property
    def save_path(self) -> Path:
        return self.state_dir / f"save_{self.save_id}.json"

    def get_relationship_stage(self, ceo_id: str) -> str:
        """根據目前好感度區間，判定五階段關係與劇情池（決裂封鎖／冷淡戒備／初識合作／熟稔破冰／默契心動／曖昧升溫）。"""
        stats = self.characters[ceo_id]
        if stats.get("blacklisted", False):
            return "決裂封鎖"
        aff = stats["affection"]
        tru = stats["trust"]
        if aff < 0 or tru < 0:
            return "冷淡戒備"
        if aff >= 75:
            return "曖昧升溫"
        if aff >= 50:
            return "默契心動"
        if aff >= 25:
            return "熟稔破冰"
        return "初識合作"

    def append_log(self, entry: str) -> None:
        self.log = self.log.rstrip() + "\n\n" + entry.strip() + "\n"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "save_id": self.save_id,
            "player": self.player,
            "turn": self.turn,
            "ended": self.ended,
            "cleared_ceo": self.cleared_ceo,
            "used_scenes": self.used_scenes,
            "characters": self.characters,
            "log": self.log,
        }

    def save(self) -> Path:
        """將目前遊戲狀態儲存為 JSON 檔案。"""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with open(self.save_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return self.save_path

    @classmethod
    def load(
        cls,
        save_path: Path,
        character_ids: List[str],
        state_dir: Path,
        target_affection: int = 100,
        target_trust: int = 80,
        blacklist_threshold: int = -30,
    ) -> "GameState":
        """從現有 JSON 存檔還原遊戲狀態（向下相容舊版存檔格式）。"""
        with open(save_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        stem = save_path.stem
        default_id = stem.replace("save_", "") if stem.startswith("save_") else stem
        save_id = str(data.get("save_id", default_id))

        loaded_player = data.get("player", None)
        instance = cls(
            save_id=save_id,
            character_ids=character_ids,
            state_dir=state_dir,
            player_info=loaded_player if isinstance(loaded_player, dict) else None,
            target_affection=target_affection,
            target_trust=target_trust,
            blacklist_threshold=blacklist_threshold,
        )
        instance.turn = int(data.get("turn", 0))
        instance.ended = bool(data.get("ended", False))
        instance.cleared_ceo = data.get("cleared_ceo", None)
        instance.used_scenes = list(data.get("used_scenes", []))

        loaded_chars = data.get("characters", {})
        for cid in character_ids:
            if cid in loaded_chars and isinstance(loaded_chars[cid], dict):
                cdict = loaded_chars[cid]
                aff = int(cdict.get("affection", 0))
                tru = int(cdict.get("trust", 0))
                blacklisted = bool(
                    cdict.get(
                        "blacklisted",
                        aff <= blacklist_threshold or tru <= blacklist_threshold,
                    )
                )
                instance.characters[cid] = {
                    "affection": aff,
                    "trust": tru,
                    "interactions": int(cdict.get("interactions", 0)),
                    "blacklisted": blacklisted,
                    "ever_below_zero": bool(
                        cdict.get("ever_below_zero", aff < 0 or tru < 0)
                    ),
                    "discovered_traits": list(cdict.get("discovered_traits", [])),
                    "discovered_plus": list(cdict.get("discovered_plus", [])),
                    "discovered_taboos": list(cdict.get("discovered_taboos", [])),
                    "past_scenes": list(cdict.get("past_scenes", [])),
                    "triggered_milestones": [
                        str(m) for m in cdict.get("triggered_milestones", [])
                    ],
                }
        if "log" in data and isinstance(data["log"], str):
            instance.log = data["log"]
        return instance


# ==============================================================================
# 跨存檔「結局樹狀圖 ＆ 特殊事件圖鑑系統」（永久保存於 state/compendium.json）
# ==============================================================================
ENDINGS_CATALOG: List[Dict[str, str]] = [
    {
        "id": "E01",
        "title": "顧琛・純愛結局【恆溫之外的唯一例外】",
        "condition": "顧琛 好感 >= 100 且 信任 >= 80（其他總裁好感均 < 75）",
    },
    {
        "id": "E02",
        "title": "顧琛・抉擇結局【暗流裡的堅定牽手】",
        "condition": "顧琛 好感 >= 100 且 信任 >= 80，且同時有其他總裁好感 >= 75",
    },
    {
        "id": "E03",
        "title": "沈慕禮・純愛結局【長夜盡頭的避風港】",
        "condition": "沈慕禮 好感 >= 100 且 信任 >= 80（其他總裁好感均 < 75）",
    },
    {
        "id": "E04",
        "title": "沈慕禮・抉擇結局【風雨過後的唯一歸屬】",
        "condition": "沈慕禮 好感 >= 100 且 信任 >= 80，且同時有其他總裁好感 >= 75",
    },
    {
        "id": "E05",
        "title": "陸景和・純愛結局【策展人私藏的心動終章】",
        "condition": "陸景和 好感 >= 100 且 信任 >= 80（其他總裁好感均 < 75）",
    },
    {
        "id": "E06",
        "title": "陸景和・抉擇結局【棋逢對手的獨家偏愛】",
        "condition": "陸景和 好感 >= 100 且 信任 >= 80，且同時有其他總裁好感 >= 75",
    },
    {
        "id": "E07",
        "title": "隱藏傳說成就【萬眾矚目的三方修羅場】",
        "condition": "通關結局時，三位總裁的好感度同時全部 >= 75",
    },
    {
        "id": "E08",
        "title": "Bad Ending【顧問合約全面解約】",
        "condition": "三位總裁好感或信任皆跌破 <= -30 遭全面封鎖出局",
    },
]

SPECIAL_EVENTS_CATALOG: List[Dict[str, str]] = [
    {"id": "M_gu_chen_25", "category": "顧琛專屬劇情", "title": "雨夜順路與保溫瓶", "condition": "顧琛好感度達 25+ 後觸發"},
    {"id": "M_gu_chen_50", "category": "顧琛專屬劇情", "title": "微燒的週末與私人公寓", "condition": "顧琛好感度達 50+ 後觸發"},
    {"id": "M_gu_chen_75", "category": "顧琛專屬劇情", "title": "園區試點亮燈夜的獨處", "condition": "顧琛好感度達 75+ 後觸發"},
    {"id": "M_shen_muli_25", "category": "沈慕禮專屬劇情", "title": "深夜巷口的小麵攤", "condition": "沈慕禮好感度達 25+ 後觸發"},
    {"id": "M_shen_muli_50", "category": "沈慕禮專屬劇情", "title": "家族晚宴後的露台電話", "condition": "沈慕禮好感度達 50+ 後觸發"},
    {"id": "M_shen_muli_75", "category": "沈慕禮專屬劇情", "title": "標案過關後的河堤散步", "condition": "沈慕禮好感度達 75+ 後觸發"},
    {"id": "M_lu_jinghe_25", "category": "陸景和專屬劇情", "title": "閉館後的秘密展區", "condition": "陸景和好感度達 25+ 後觸發"},
    {"id": "M_lu_jinghe_50", "category": "陸景和專屬劇情", "title": "巷弄裡的老黑膠咖啡館", "condition": "陸景和好感度達 50+ 後觸發"},
    {"id": "M_lu_jinghe_75", "category": "陸景和專屬劇情", "title": "城市展覽預展夜的花束", "condition": "陸景和好感度達 75+ 後觸發"},
    {"id": "S01", "category": "特殊狀況", "title": "暗生醋意・吃醋扣分", "condition": "某位總裁好感 >= 50 時，轉去找其他總裁互動觸發吃醋扣分"},
    {"id": "S02", "category": "特殊狀況", "title": "雙向暗流・修羅場前兆", "condition": "同一局同時讓 2 位以上總裁好感度 >= 75"},
    {"id": "S03", "category": "特殊狀況", "title": "三方傾心・萬人迷顧問", "condition": "同一局讓 3 位總裁好感度全部 >= 50"},
    {"id": "S04", "category": "特殊狀況", "title": "關係冰點・冷淡戒備", "condition": "任一總裁好感度或信任度跌入 < 0 負分區間"},
    {"id": "S05", "category": "特殊狀況", "title": "破冰回溫・重拾信任", "condition": "從 < 0 冷淡戒備狀態成功將好感與信任拉回正數"},
    {"id": "S06", "category": "特殊狀況", "title": "單方解約・黑名單封鎖", "condition": "任一總裁數值跌至 <= -30 遭列入黑名單終止合作"},
    {"id": "S07", "category": "特殊狀況", "title": "心有靈犀・滿分應對", "condition": "單回合獲得最高評價（好感度 +10）"},
]


class CompendiumManager:
    """管理跨存檔永久保存的結局與特殊事件收集進度（state/compendium.json）。"""

    def __init__(self, state_dir: Path):
        self.file_path = state_dir / "compendium.json"
        self.unlocked_endings: List[str] = []
        self.unlocked_events: List[str] = []
        self._load()

    def _load(self) -> None:
        if self.file_path.exists():
            try:
                data = json.loads(self.file_path.read_text(encoding="utf-8"))
                self.unlocked_endings = list(data.get("unlocked_endings", []))
                self.unlocked_events = list(data.get("unlocked_events", []))
            except Exception:
                pass

    def save(self) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "unlocked_endings": self.unlocked_endings,
            "unlocked_events": self.unlocked_events,
        }
        self.file_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def unlock_ending(self, ending_id: str) -> Optional[str]:
        if ending_id not in self.unlocked_endings:
            self.unlocked_endings.append(ending_id)
            self.save()
            for item in ENDINGS_CATALOG:
                if item["id"] == ending_id:
                    return item["title"]
        return None

    def unlock_event(self, event_id: str) -> Optional[str]:
        if event_id not in self.unlocked_events:
            self.unlocked_events.append(event_id)
            self.save()
            for item in SPECIAL_EVENTS_CATALOG:
                if item["id"] == event_id:
                    return f"{item['category']} — {item['title']}"
        return None

    def sync_from_saves(self, save_files: List[Path], character_ids: List[str]) -> None:
        """啟動時自動掃描現有 save_*.json，將過去已達成過的里程碑與結局補登進圖鑑！"""
        changed = False
        for sp in save_files:
            try:
                raw = json.loads(sp.read_text(encoding="utf-8"))
                chars = raw.get("characters", {})
                log_text = str(raw.get("log", "") or "")
                cname_map = {"gu_chen": "顧琛", "shen_muli": "沈慕禮", "lu_jinghe": "陸景和"}
                high_75_count = 0
                high_50_count = 0
                for cid in character_ids:
                    cinfo = chars.get(cid, {})
                    aff = int(cinfo.get("affection", 0))
                    tru = int(cinfo.get("trust", 0))
                    cname = cname_map.get(cid, cid)
                    had_neg_in_log = bool(
                        re.search(
                            rf"對象：{re.escape(cname)}[\s\S]{{0,600}}?(?:好感度|信任度)：-?\d+\s*->\s*-\d+",
                            log_text,
                        )
                    )
                    ever_neg = bool(cinfo.get("ever_below_zero", False)) or aff < 0 or tru < 0 or had_neg_in_log
                    if aff >= 75:
                        high_75_count += 1
                    if aff >= 50:
                        high_50_count += 1
                    if ever_neg:
                        if "S04" not in self.unlocked_events:
                            self.unlocked_events.append("S04")
                            changed = True
                        if aff > 0 and tru > 0 and "S05" not in self.unlocked_events:
                            self.unlocked_events.append("S05")
                            changed = True
                    if cinfo.get("blacklisted", False):
                        if "S06" not in self.unlocked_events:
                            self.unlocked_events.append("S06")
                            changed = True
                    for m_str in cinfo.get("triggered_milestones", []):
                        ev_id = f"M_{cid}_{m_str}"
                        if ev_id not in self.unlocked_events:
                            self.unlocked_events.append(ev_id)
                            changed = True
                if high_75_count >= 2 and "S02" not in self.unlocked_events:
                    self.unlocked_events.append("S02")
                    changed = True
                if high_50_count >= 3 and "S03" not in self.unlocked_events:
                    self.unlocked_events.append("S03")
                    changed = True

                if raw.get("ended"):
                    cleared = raw.get("cleared_ceo")
                    if cleared:
                        others_75 = any(
                            int(chars.get(oc, {}).get("affection", 0)) >= 75
                            for oc in character_ids
                            if oc != cleared
                        )
                        end_map = {
                            ("gu_chen", False): "E01",
                            ("gu_chen", True): "E02",
                            ("shen_muli", False): "E03",
                            ("shen_muli", True): "E04",
                            ("lu_jinghe", False): "E05",
                            ("lu_jinghe", True): "E06",
                        }
                        eid = end_map.get((cleared, others_75))
                        if eid and eid not in self.unlocked_endings:
                            self.unlocked_endings.append(eid)
                            changed = True
                        if high_75_count == 3 and "E07" not in self.unlocked_endings:
                            self.unlocked_endings.append("E07")
                            changed = True
                    else:
                        if "E08" not in self.unlocked_endings:
                            self.unlocked_endings.append("E08")
                            changed = True
            except Exception:
                continue
        if changed:
            self.save()

    def display(self, player_name: str = "林知夏") -> None:
        """於終端機印出完整的「全結局路線樹狀圖」與「特殊狀況／事件圖鑑總表」。"""
        self._load()
        e_done = len(self.unlocked_endings)
        e_total = len(ENDINGS_CATALOG)
        s_done = len(self.unlocked_events)
        s_total = len(SPECIAL_EVENTS_CATALOG)

        def _tag(uid: str, pool: List[str]) -> str:
            return "已解鎖" if uid in pool else "未解鎖"

        print("\n" + "═" * 78)
        print("               🌳 【全結局路線樹狀圖（Ending Route Tree）】 🌳")
        print("═" * 78)
        tree_text = f"""
  新銳專案顧問「{player_name}」入局（初始好感 0 / 信任 0）
   │
   ├─► 📈 感情培養路線（0~24 初識合作 ─► 25+ 熟稔破冰 ─► 50+ 默契心動 ─► 75+ 曖昧升溫）
   │    │
   │    ├─► 【顧琛線】達成 好感 >= 100 ＆ 信任 >= 80
   │    │     ├── 專一傾心（其他總裁好感 < 75） ──► [E01] 恆溫之外的唯一例外 [{_tag('E01', self.unlocked_endings)}]
   │    │     └── 多方競爭（其他總裁好感 >= 75）──► [E02] 暗流裡的堅定牽手   [{_tag('E02', self.unlocked_endings)}]
   │    │
   │    ├─► 【沈慕禮線】達成 好感 >= 100 ＆ 信任 >= 80
   │    │     ├── 專一傾心（其他總裁好感 < 75） ──► [E03] 長夜盡頭的避風港   [{_tag('E03', self.unlocked_endings)}]
   │    │     └── 多方競爭（其他總裁好感 >= 75）──► [E04] 風雨過後的唯一歸屬 [{_tag('E04', self.unlocked_endings)}]
   │    │
   │    ├─► 【陸景和線】達成 好感 >= 100 ＆ 信任 >= 80
   │    │     ├── 專一傾心（其他總裁好感 < 75） ──► [E05] 策展人私藏的心動終章 [{_tag('E05', self.unlocked_endings)}]
   │    │     └── 多方競爭（其他總裁好感 >= 75）──► [E06] 棋逢對手的獨家偏愛   [{_tag('E06', self.unlocked_endings)}]
   │    │
   │    └─► 🌟 隱藏傳說條件（通關時三位總裁好感全部 >= 75）
   │          └──► [E07] 萬眾矚目的三方修羅場 [{_tag('E07', self.unlocked_endings)}]
   │
   └─► 📉 關係破裂路線（< 0 冷淡戒備 ─► <= -30 列入黑名單解約封鎖）
        └── 三大集團全數跌破 <= -30 ──► [E08] Bad Ending：顧問合約全面解約 [{_tag('E08', self.unlocked_endings)}]
"""
        print(tree_text.strip("\n"))

        print("\n" + "═" * 78)
        print(f"       📖 【結局收集圖鑑】（已解鎖：{e_done} / {e_total}）")
        print("═" * 78)
        for item in ENDINGS_CATALOG:
            unlocked = item["id"] in self.unlocked_endings
            mark = "[v]" if unlocked else "[ ]"
            title_disp = item["title"] if unlocked else item["title"].split("【")[0] + "【？？？】"
            print(f"  {mark} {item['id']}｜{title_disp}")
            print(f"      觸發條件：{item['condition']}")

        print("\n" + "═" * 78)
        print(f"       ✨ 【特殊狀況 ＆ 專屬事件圖鑑表】（已解鎖：{s_done} / {s_total}）")
        print("═" * 78)
        for ev in SPECIAL_EVENTS_CATALOG:
            unlocked = ev["id"] in self.unlocked_events
            mark = "[v]" if unlocked else "[ ]"
            cat_col = pad_cjk(f"[{ev['category']}]", 16)
            name_disp = ev["title"] if unlocked else "？？？"
            name_col = pad_cjk(name_disp, 24)
            print(f"  {mark} {cat_col} {name_col} ｜ 條件：{ev['condition']}")
        print("═" * 78)


# ==============================================================================
# 遊戲主控制器（主角設定、好感筆記開啟、4 選 1 回應與 4 大核心 LLM 任務鏈）
# ==============================================================================
class CEORomanceGame:
    """NLP 總裁攻略文字冒險遊戲主程式。"""

    def __init__(self, config: Dict[str, Any], gpt: GPTClient):
        self.config = config
        self.gpt = gpt

        self.characters_dir = BASE_DIR / config["characters_dir"]
        self.player_profile_path = BASE_DIR / config.get(
            "player_profile_path", "static/player_profile.json"
        )
        self.state_dir = BASE_DIR / config["state_dir"]
        self.output_dir = BASE_DIR / config["output_dir"]
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.target_affection = int(config.get("target_affection", 100))
        self.target_trust = int(config.get("target_trust", 80))
        self.blacklist_threshold = int(config.get("blacklist_threshold", -30))
        self.jealousy_threshold = int(config.get("jealousy_affection_threshold", 50))
        self.jealousy_prob = float(config.get("jealousy_probability", 0.5))
        self.jealousy_pen_min = int(config.get("jealousy_penalty_min", 3))
        self.jealousy_pen_max = int(config.get("jealousy_penalty_max", 5))
        self.scene_rounds = max(1, int(config.get("scene_rounds", 3)))
        self.min_input_len = int(config.get("min_player_input_length", 5))
        self.max_log_tokens_scenario = int(
            config.get("max_log_tokens_for_scenario", 1800)
        )
        self.max_log_tokens_review = int(config.get("max_log_tokens_for_review", 6000))

        self.player_template: Dict[str, Any] = load_player_template(
            self.player_profile_path
        )
        self.characters: Dict[str, Dict[str, Any]] = self._load_characters()
        self.character_order: List[str] = [
            cid for cid in config.get("character_order", []) if cid in self.characters
        ]
        for cid in self.characters:
            if cid not in self.character_order:
                self.character_order.append(cid)

        self.state: Optional[GameState] = None
        self.compendium = CompendiumManager(self.state_dir)
        self.compendium.sync_from_saves(self._list_save_files(), self.character_order)

    def _load_characters(self) -> Dict[str, Dict[str, Any]]:
        """載入 static/characters/*.json 中所有總裁設定檔案。"""
        chars: Dict[str, Dict[str, Any]] = {}
        if not self.characters_dir.exists():
            raise FileNotFoundError(f"找不到角色設定資料夾：{self.characters_dir}")
        for json_file in sorted(self.characters_dir.glob("*.json")):
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            cid = data.get("id", json_file.stem)
            chars[cid] = data
        if not chars:
            raise RuntimeError(f"在 {self.characters_dir} 中找不到任何角色 JSON 檔。")
        return chars

    def _format_address_rule(self, ceo: Dict[str, Any]) -> str:
        """根據主角姓名格式化自然的對話稱呼原則（避免生硬點名或重複職稱）。"""
        assert self.state is not None
        p = self.state.player
        raw = ceo.get(
            "address_style",
            "面對面說話時直接用『妳』或省略主詞，不要每句都加名字；偶爾需要喊人時自然叫『{given_name}』，嚴禁連名帶姓喊『{full_name}』或一直客套叫『{surname}顧問』。",
        )
        return raw.format(
            full_name=p["name"],
            surname=p["surname"],
            given_name=p["given_name"],
        )

    def _build_persona_prompt_block(self, ceo: Dict[str, Any], stage: str) -> str:
        """
        參考巴哈姆特 Persona Prompt 架構（8~12 行精煉標籤 ＋ CANON 負面護欄 ＋ USER/角色 Few-Shot 示範對話），
        讓小模型穩定維持鮮明角色感，不再落入油膩僵硬的霸道總裁套路！
        """
        assert self.state is not None
        p = self.state.player
        stage_guide = ceo.get("stage_guidelines", {}).get(stage, stage)
        tags = list(ceo.get("persona_tags", []))
        if not tags:
            tags = [
                f"【PERSONA_LOAD】{ceo['id'].upper()}",
                "LANG_ZH_TW_ONLY",
                "CANON_AVOID_OVERBEARING_GREASY_CEO",
            ]
        tags.append(f"ADDRESS_CALL_YOU_OR_{p['given_name']}")
        tags.append(f"CURRENT_STAGE_{stage_guide}")
        tags.append("DO_NOT_MERGE_PERSONALITIES")
        tag_block = "\n".join(tags)

        examples = ceo.get("dialogue_examples", [])
        ex_lines: List[str] = []
        for ex in examples[:3]:
            u_line = ex.get("user", "")
            r_line = ex.get("reply", "")
            if u_line and r_line:
                ex_lines.append(f"USER：{u_line}\n{ceo['name']}：{r_line}")
        ex_block = (
            "\n【角色說話與反應示範（Few-Shot，請模仿這種自然語氣與分寸，勿照抄原文）】\n"
            + "\n".join(ex_lines)
            if ex_lines
            else ""
        )
        return f"{tag_block}{ex_block}"

    def _get_character_scoped_log(self, ceo_name: str, max_tokens: int) -> str:
        """
        【角色知情範圍（Information Isolation）】：
        過濾 state.log，只保留該男主角「親自在場經歷過」的互動紀錄，嚴禁跨角色通靈知道其他男主的秘密或約會！
        """
        assert self.state is not None
        if not self.state.log:
            return "（目前尚無與此角色的過往互動紀錄）"
        blocks = self.state.log.split("--------------------------------------------------")
        scoped_blocks = [
            b.strip()
            for b in blocks
            if b.strip() and (f"對象：{ceo_name}" in b or f"【{ceo_name}】" in b)
        ]
        if not scoped_blocks:
            return "（目前尚無與此角色的過往互動紀錄）"
        joined = "\n--------------------------------------------------\n".join(scoped_blocks)
        return self.gpt.trim_text_by_tokens(joined, max_tokens=max_tokens, keep_tail=True)

    def _create_player_profile_interactively(self) -> Dict[str, Any]:
        """開局時讓玩家確認或自訂主角姓名（預設「林知夏」）與顧問專長背景。"""
        default_name = self.player_template.get("default_name", "林知夏")
        print("\n" + "─" * 66)
        print("  【建立主角顧問檔案】")
        print(
            f"  預設身分：{self.player_template['organization']}・{self.player_template['role']}（{self.player_template['age']}歲）"
        )
        print("─" * 66)

        raw_name = input(f"請輸入主角姓名（直接按 Enter 預設為「{default_name}」）：").strip()
        full_name = raw_name if raw_name else default_name
        surname, given_name = split_chinese_name(full_name)

        specialties = self.player_template.get("specialties", [])
        chosen_spec = specialties[0] if specialties else {
            "name": "財務精算與風險控管出身",
            "trait": "邏輯縝密、處事冷靜俐落。",
        }

        if specialties:
            print("\n請選擇你的顧問專長背景（直接按 Enter 預設選 1）：")
            for idx, sp in enumerate(specialties, start=1):
                print(f"  {idx}. {sp['name']} — {sp['trait']}")
            sp_choice = input(f"請選擇 (1-{len(specialties)})：").strip()
            if sp_choice.isdigit() and 1 <= int(sp_choice) <= len(specialties):
                chosen_spec = specialties[int(sp_choice) - 1]

        return {
            "name": full_name,
            "surname": surname,
            "given_name": given_name,
            "age": self.player_template.get("age", 26),
            "organization": self.player_template.get(
                "organization", "星衡策略顧問（Stellaris Advisory）"
            ),
            "role": self.player_template.get("role", "獨立首席專案顧問"),
            "specialty_name": chosen_spec["name"],
            "specialty_trait": chosen_spec["trait"],
            "background": self.player_template.get("background", ""),
            "core_project": self.player_template.get("core_project", ""),
        }

    # ==========================================================================
    # 任務 1：情境與三面向選項生成（Scenario & 3-Aspect Options Generation）
    # ==========================================================================
    def task1_generate_scenario(
        self,
        ceo: Dict[str, Any],
        stage: str,
        stats: Dict[str, Any],
        interaction_request: str = "由系統依目前關係階段自然安排",
    ) -> Tuple[str, List[str]]:
        """
        【LLM 任務 1：情境與事件生成 ＋ 三面向 AI 回覆選項】
        強制避開本局已出現過的所有劇情，並確保零大男人主義與自然稱呼。
        """
        assert self.state is not None
        p = self.state.player
        recent_log = self.gpt.trim_text_by_tokens(
            self.state.log, max_tokens=self.max_log_tokens_scenario, keep_tail=True
        )
        stage_guide = ceo.get("stage_guidelines", {}).get(stage, "")
        address_rule = self._format_address_rule(ceo)

        # 整理本局已出現過的所有場景摘要，嚴格禁止重複！
        all_past = list(self.state.used_scenes)
        for s in stats.get("past_scenes", []):
            if s not in all_past:
                all_past.append(s)
        past_scenes_block = (
            "\n".join(f"  - {idx}. {sc}" for idx, sc in enumerate(all_past[-15:], start=1))
            if all_past
            else "  （本局尚無已發生場景）"
        )

        # 依「該總裁專屬場景池 ＋ 目前好感度區間」動態切換符合總裁身分的劇情場景！
        default_ceo_pools: Dict[str, List[str]] = {
            "冷淡戒備": [
                "在集團頂樓總裁辦公室，隔著辦公桌冷靜核對上次有疑慮的評估細節",
                "跨集團會議結束後，隨行秘書先行離席，他留下你單獨釐清先前的溝通落差",
            ],
            "初識合作": [
                "隨行團隊陪同前往綠能園區基地視察，他在貴賓簡報室聽取你的規劃重點",
                "在頂樓總裁辦公室剛談完階段方案，秘書正好送進兩杯現沖熱飲",
                "兩場會議地點不同，他邀請你同乘他的專屬公務座車後座前往下一個會場",
            ],
            "熟稔破冰": [
                "傍晚會議結束時外頭下起大雨，他讓司機把專車停在大樓正門，順路送你一程",
                "晚間忙完階段進度，他請特助訂了附近一間安靜的預約制私房餐廳包廂與你共進晚餐",
                "彩排或視察結束後，特助送來精緻茶點到貴賓休息室，兩人留下來短暫休息閒聊",
            ],
            "默契心動": [
                "週末在私人特展貴賓時段或安靜的藏書空間相約見面，氣氛從容自在",
                "他帶你去一間極重隱私、只有熟客知道的私廚餐廳包廂吃飯談心",
                "晚宴結束後，他讓司機把專車停在遠處等候，陪你沿著安靜的河畔步道慢走一段",
            ],
            "曖昧升溫": [
                "外縣市考察行程結束後，他屏退隨行人員，帶你去私人觀景露台吹風看暮色",
                "週末受邀前往他位於市中心高樓層的私人寓所，兩人在安靜的落地窗前獨處",
                "大型商業酒會太過喧囂，兩人在不對外開放的頂樓空中花園獨處看夜景",
            ],
        }
        char_pools = ceo.get("scene_pools", {})
        pool = char_pools.get(stage) or default_ceo_pools.get(
            stage, default_ceo_pools["初識合作"]
        )
        seed_hint = pool[(self.state.turn + stats["interactions"]) % len(pool)]

        # 判斷本輪是否為「非公事休閒／約會／專屬劇情」，若是則禁止聊公事！
        is_work_scene = any(
            kw in interaction_request for kw in ("日常工作討論", "突發危機處理", "核對細節", "釐清誤會")
        )
        topic_rule = (
            "本輪是工作場合，但也請講具體好懂的人話（例如廠商報價太貴、簡報哪頁要改、現場動線調整），禁止滿口抽象名詞！"
            if is_work_scene
            else "**【極重要】本輪是公務後小歇／私下用餐／約會時間，嚴格禁止聊工作專案、禁止拿筆記本出來記東西、禁止列清單或討論進度！請 100% 只聊眼前的餐點、天氣、風景、品味或日常話題！**"
        )
        demeanor_rule = ceo.get("demeanor_and_status", "")
        persona_block = self._build_persona_prompt_block(ceo, stage)

        system_prompt = (
            "你是一位台灣現代日常劇編劇，只寫**真實台灣人平常會講的大白話**，徹底消滅『AI 假文青散文腔、心理諮商客服腔、與商管報告腔』！\n\n"
            "【🚫 嚴格禁用的 AI 假話黑名單（出現任何一個詞都會超級像 AI！）】\n"
            "1. **禁假文青與雞湯詞**：嚴禁出現『光影、呼吸、色彩的呼吸、時間落定、慢慢落定、心裡的色彩、安靜港灣、浮標、發酵、節拍、步伐、心照不宣、餘韻』！\n"
            "2. **禁 AI 客服式溫吞廢話**：嚴禁講『若妳想分享我會在身旁、等妳願意開口再說、跟上妳的節奏、保持恰到好處的距離、讓妳掌握主導權』！正常人類聊天根本不會這樣講話！\n"
            "3. **禁商管詞**：嚴禁『落地、節奏、里程碑、共識、風險點、模組、協作、地鐵（請說捷運）』。\n"
            "4. **講具體生活小事**：`scenario` 只寫 1~2 句具體動作畫面，最後一句**必須是" + ceo["name"] + "開口說的「…」具體白話台詞**（例如問妳餓不餓、這首老歌好不好聽、雨這麼大怎麼回家、吐槽某道菜或某幅畫的具體細節），**嚴禁沒有引號台詞的流水帳總結，也嚴禁替玩家預寫反應**！\n"
            "5. **選項必須是 3 句『玩家嘴巴講出來的流暢台灣口語』**（對男方稱『你』，12~28 字，語句務必自然通順）：\n"
            "   - **第 1 個選項（正向加分）**：自然大方、真誠得體的白話回應。\n"
            "   - **第 2 個選項（正向加分）**：貼心關心或輕鬆幽默的日常接話。\n"
            "   - **第 3 個選項（明顯失禮／潑冷水扣分選項！）**：**一句讓人一眼就看出『超沒禮貌、嫌棄潑冷水、不耐煩嗆聲、或荒唐趕人走』的踩雷台詞**（注意：千萬不要寫成活潑撒嬌或約吃東西，一定要是真的惹人討厭或極度白目的話！）。\n\n"
            f"【本輪主題限制】\n{topic_rule}\n\n"
            "【輸出 JSON 格式範例（前 2 句自然討喜，第 3 句明顯白目潑冷水會扣分！）】\n"
            '{"scenario": "傍晚走出大樓時突然下起大雨，剛把車開過來的' + ceo["name"] + '停在騎樓邊，降下車窗看向正在看天氣預報的你：「這場雨一時不會停，附近不好叫車。順路載妳去捷運站？」", '
            '"options": ["「好啊，那就麻煩你了，不然這場雨真的不知道要等多久。」", "「你今天也忙了一整天，先繞去送我不會太累嗎？」", "「誰要搭你的車啊，看你開車就覺得很悶，我自己淋雨走還比較痛快。」"]}'
        )

        work_context_line = (
            f"- 合作身分：{p['organization']}{p['role']}\n" if is_work_scene else ""
        )
        user_prompt = (
            f"{persona_block}\n\n"
            f"{demeanor_rule}\n\n"
            f"【本次互動內容】{interaction_request}（場景靈感：{seed_hint}）\n"
            f"【🚫 本局已出現過的場景（請換全新地點與事件，不要重複）】\n{past_scenes_block}\n"
            f"【玩家資訊】{p['name']}（名字：{p['given_name']}）｜目前好感度：{stats['affection']}/{self.target_affection}（階段：{stage}）\n"
            f"{work_context_line}\n"
            f"請直接輸出合法 JSON（包含符合 {ceo['name']} Persona 的 scenario 與 3 句自然口語 options）："
        )

        raw = self.gpt.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=1500,
            temperature=0.75,
        )
        sc_text, sc_opts = parse_scenario_and_options(
            raw, ceo_name=ceo["name"], player_given_name=p["given_name"]
        )
        sc_text = enforce_ceo_persona_text(
            sc_text,
            ceo_id=ceo["id"],
            affection=stats["affection"],
            player_given_name=p["given_name"],
        )
        return sc_text, sc_opts

    def task1_generate_followup_options(
        self,
        ceo: Dict[str, Any],
        stage: str,
        interaction_request: str,
        scene_transcript: str,
        last_ceo_response: str,
        round_idx: int,
        total_rounds: int,
    ) -> List[str]:
        """
        【LLM 任務 1b：同一場景連貫對話（第 2~3 輪）延續口語選項生成】
        緊接男方上一輪剛說完的話，在同一個地點與氣氛下生成 3 句自然白話回覆選項。
        """
        assert self.state is not None
        p = self.state.player
        is_work_scene = any(
            kw in interaction_request for kw in ("日常工作討論", "突發危機處理", "核對細節", "釐清誤會")
        )
        topic_rule = (
            "目前仍在同一個工作討論情境中，請針對他剛才說的具體事情自然接話，講白話人話、禁止抽象商管術語。"
            if is_work_scene
            else "**目前仍在同一個休閒／約會／日常場景中，嚴禁突然扯回工作專案、筆記本或進度清單！請 100% 順著他剛剛說的那句話自然聊天！**"
        )
        closing_hint = (
            "（這是本場景最後一輪回覆，台詞可自然接住他的話並帶一點溫馨收尾或約定下次的默契。）"
            if round_idx >= total_rounds
            else "（對話還在延續中，台詞請自然接住他剛才的問題或動作，不要急著說再見。）"
        )

        system_prompt = (
            "你是一位台灣現代日常劇編劇，專門為女主角撰寫**通順自然、像真實台灣女生平常說話的口語選項**。\n"
            "【鐵則】\n"
            "1. **緊密連貫且語句通順**：直接回應男方「剛剛最後說的那句話」，句子一定要像正常台灣人講話一樣通順好讀！\n"
            "2. **純第一人稱口語台詞（2 個友善加分 ＋ 1 個明顯失禮潑冷水扣分！）**：3 個選項都必須是「…」白話句子（12~28 字，對男方稱「你」）：\n"
            "   - `options[0]`（友善加分）：自然大方、順著對方的話往下聊。\n"
            "   - `options[1]`（友善加分）：貼心關心或輕鬆可愛的互動接話。\n"
            "   - `options[2]`（**明顯白目扣分選項！**）：**一句讓人一眼就看出在『嫌棄對方、潑冷水嗆聲、翻白眼不耐煩、或極度沒禮貌』的踩雷話**（嚴禁寫成約吃冰淇淋或開可愛小玩笑那種正常句子！）。\n"
            "3. **禁用 AI 詞與敘述前綴**：嚴禁寫『選項1：』『你笑著說：』，嚴禁『落地、節奏、里程碑、共識、模組、光影、港灣、地鐵』！\n"
            f"4. {topic_rule}{closing_hint}\n\n"
            "【只輸出合法 JSON 格式（第 3 句務必是明顯沒禮貌或嫌棄的扣分話）】\n"
            '{"options": ["「原來你以前常來這間店喔，那你有最推的必點招牌嗎？」", "「難得看你不用一直回訊息，趁現在多喝口熱茶休息一下吧。」", "「這間店看起來超無聊欸，你品味怎麼這麼老人家，我想直接回家了。」"]}'
        )

        user_prompt = (
            f"【男方】{ceo['name']}（關係階段：{stage}）\n"
            f"【玩家】{p['name']}\n\n"
            f"【本場景目前為止的對話紀錄】\n{scene_transcript}\n\n"
            f"【{ceo['name']}剛剛最新說的話（請直接針對這段接話！）】\n{last_ceo_response}\n\n"
            f"請輸出第 {round_idx}/{total_rounds} 輪的 3 句連貫口語選項 JSON："
        )

        raw = self.gpt.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=900,
            temperature=0.75,
        )
        return parse_followup_options(raw)

    # ==========================================================================
    # 任務 2：玩家回應分析、單輪 <=10 分評定與觀察線索提煉（Structured Evaluation — JSON 輸出）
    # ==========================================================================
    def task2_evaluate_player_response(
        self,
        ceo: Dict[str, Any],
        stage: str,
        stats: Dict[str, Any],
        scenario_text: str,
        player_input: str,
    ) -> Dict[str, Any]:
        """
        【LLM 任務 2：玩家回應分析與評分（強制 JSON 輸出）】
        每次加分維持在 10 分以內（+1 ~ +10）；一般合理互動穩定加分，僅嚴重惡意時才扣分。
        """
        assert self.state is not None
        p = self.state.player
        known_traits = "；".join(stats.get("discovered_traits", [])) or "尚無"
        known_plus = "；".join(stats.get("discovered_plus", [])) or "尚無"
        known_taboos = "；".join(stats.get("discovered_taboos", [])) or "尚無"

        system_prompt = (
            "你是一位標準分明、敏銳有感的戀愛互動數值評審 AI（通關門檻：好感度 100、信任度 80；黑名單解約底線：-30）。\n"
            "【核心鐵則】\n"
            "1. **單次加分上限為 +10 分；但只要玩家講話白目、敷衍、荒謬瞎掰或踩雷，請果斷扣分（-4 ~ -15 分），不要客氣！**\n\n"
            "【加減分評定標準（範圍 -15 ~ +10）】\n"
            "- 滿分心動暴擊（affection_delta: +10, trust_delta: +8 ~ +10）：當玩家用心輸入具體貼心的行動與真誠溫暖的台詞，完美擊中該男主最渴望的陪伴或軟肋時，**請大方直接給滿分 10，不要吝嗇卡在 9 分！**\n"
            "- 絕佳契合（affection_delta: +7 ~ +9, trust_delta: +6 ~ +8）：切中男主最欣賞的特質與當下氣氛，真誠討喜。\n"
            "- 正常合宜（affection_delta: +2 ~ +6, trust_delta: +1 ~ +5）：回應自然有禮、展現關心或合理互動。\n"
            "- 敷衍冷場／輕微白目（affection_delta: -4 ~ -7, trust_delta: -3 ~ -6）：態度隨便敷衍（如『喔隨便啦』『甘我屁事』）、不看場合潑冷水、答非所問讓人尷尬。\n"
            "- 荒謬脫線／奇葩瞎話／惡意踩雷（affection_delta: -8 ~ -15, trust_delta: -6 ~ -15）：講出超荒謬無厘頭的瘋話（例如突然推銷直銷、叫對方去坐後車廂、數眼睫毛等奇葩胡鬧）、沒禮貌嗆聲、欺騙擺爛或觸犯男主忌諱！請直接重扣 -8 ~ -15 分，並在 `penalty_reason` 寫明扣分原因！\n\n"
            "【觀察筆記與內心 OS 規範（用詞務必像真人日常口語，每項限 18 字內）】\n"
            "- inner_thought：用男方第一人稱『我』寫他心裡超直白的一句真人 OS（稱呼女方為『她』，例如『沒想到她也愛吃這間煎餃，下次再約她來』或『……她今天是沒睡醒嗎，到底在講什麼鬼話』；**嚴禁寫出『讓情境自然流暢、吻合直觀分享、氛圍放鬆、同步節奏』這種 AI 評語腔**！）。\n"
            "- clue_trait：本輪展現的男方生活小習慣（若與已知相似或本輪無新發現請填 \"\"）。\n"
            "- clue_plus：本輪發現他喜歡的小事（若與已知相似請填 \"\"）。\n"
            "- clue_taboo：若對話流露他在意的底線或雷點則簡短記一筆（否則填 \"\"）。\n\n"
            "【重要】請「只輸出合法 JSON 物件」，不要加上任何解釋文字或 Markdown 標籤，格式如下：\n"
            '{"affection_delta": -10, "trust_delta": -8, "penalty_reason": "突如其來的荒謬發言讓他當場無言", "inner_thought": "……她到底在胡說八道什麼，完全搞不懂她的腦迴路。", '
            '"clue_trait": "", "clue_plus": "", "clue_taboo": "討厭正經說話時被荒唐瞎話打斷"}'
        )

        user_prompt = (
            f"【女方（玩家）】{p['name']}\n"
            f"【男方設定】\n"
            f"- 姓名：{ceo['name']}\n"
            f"- 個性：{ceo['personality']} {ceo['contrast']}\n"
            f"- ★最喜歡（高分關鍵）：{ceo['strategy_key']}\n"
            f"- ⚠️忌諱與扣分雷點（白目、敷衍、荒謬胡鬧或以下行為皆會扣分）：{ceo.get('taboos', '')}\n"
            f"- 目前關係階段：{stage}（第 {stats['interactions'] + 1} 次互動）\n\n"
            f"【目前已記錄的觀察（相似內容請勿重複填寫！）】\n"
            f"- 性格觀察：{known_traits}\n"
            f"- 好感補充：{known_plus}\n"
            f"- 忌諱線索：{known_taboos}\n\n"
            f"【剛才的情境】\n{scenario_text}\n\n"
            f"【女方（{p['name']}）剛才說的話／行動】\n{player_input}\n\n"
            "請輸出評分 JSON："
        )

        raw_json = self.gpt.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=1100,
            temperature=0.3,
        )
        return parse_evaluation_json(raw_json, ceo_name=ceo["name"])

    # ==========================================================================
    # 任務 3：總裁回應生成 ＋ 自我反思潤飾（★ LLM 消化自己的輸出）
    #   - Step 3a：初稿生成（消化任務 2 的 inner_thought、加減分與隱約線索）
    #   - Step 3b：消化自身輸出／人設校準（確保無刻板標籤且完全符合角色分寸）
    # ==========================================================================
    def task3_generate_and_calibrate_response(
        self,
        ceo: Dict[str, Any],
        stage: str,
        scenario_text: str,
        player_input: str,
        evaluation: Dict[str, Any],
        new_affection: int,
        new_trust: int,
        round_idx: int = 1,
        total_rounds: int = 3,
    ) -> Tuple[str, str]:
        """
        【LLM 任務 3：總裁回應生成 ＋ 自我反思潤飾（消化自身輸出）】
        支援多輪連貫對話節奏：前幾輪自然延續話題不跳戲，最後一輪溫馨收尾不拖沓。
        回傳 (draft_response, calibrated_final_response)。
        """
        assert self.state is not None
        p = self.state.player
        address_rule = self._format_address_rule(ceo)
        is_penalty = (
            evaluation["affection_delta"] < 0 or evaluation["trust_delta"] < 0
        )
        tone_hint = (
            f"【⚠️ 注意：本輪玩家的荒謬／失禮發言遭到扣分（原因：{evaluation['penalty_reason']}）！】"
            "請務必寫出男主角真實的無言、皺眉、冷淡或傻眼反應（嚴禁還順著她開心地聊下去！），用符合他性格的冷靜或帶刺語氣表達不悅與懷疑。"
            if is_penalty
            else "請將男主內心的觸動自然轉化為符合其外在性格與當前關係階段的細膩言行。"
        )

        if round_idx < total_rounds:
            pacing_rule = (
                f"【連貫對話節奏（第 {round_idx}/{total_rounds} 輪 — 場景進行中）】"
                "兩人目前仍在同一個地點與當下情境中，**千萬不要急著結束場景、不要道別離開、也不要突然跳去別的地方**！"
                "請用精煉的 2~3 句先正面回應玩家剛才的話，並在結尾順勢帶出一個自然的延伸小問題或眼前互動（例如遞東西、問她的想法、聊眼前的細節），讓下一輪對話能順暢接下去。"
            )
        else:
            pacing_rule = (
                f"【連貫對話節奏（第 {round_idx}/{total_rounds} 輪 — 本場景自然收尾）】"
                "這是這段場景的最後一輪互動，請用精煉的 2~3 句正面接住玩家剛才的話，"
                "並為眼前這段相處做一個自然、有餘韻且不拖泥帶水的收尾（不要再拋出需要長篇回答的新問題）。"
            )

        clue_echo_parts = []
        if evaluation.get("clue_plus"):
            clue_echo_parts.append(f"喜好細節：{evaluation['clue_plus']}")
        if evaluation.get("clue_taboo"):
            clue_echo_parts.append(f"忌諱暗示：{evaluation['clue_taboo']}")
        clue_echo_hint = (
            "（請在台詞或微表情中自然呼應以下蛛絲馬跡，切忌直白說破："
            + "；".join(clue_echo_parts)
            + "）"
            if clue_echo_parts
            else ""
        )

        # ----------------------------------------------------------------------
        # Step 3a（初稿生成）：載入精煉 PERSONA_LOAD 標籤＋示範對話＋【互動界線】守則
        # ----------------------------------------------------------------------
        persona_block = self._build_persona_prompt_block(ceo, stage)
        demeanor_rule = ceo.get("demeanor_and_status", "")
        calib_rule = ceo.get("calibration_rules", "")

        step3a_system = (
            "你是一位台灣現代日常劇編劇，請載入 `【PERSONA_LOAD】` 與示範對話來寫男主角的回應。\n"
            "【寫作守則】\n"
            "1. **自然通順的台灣口語**：直接順著玩家剛才的話自然回應（千萬不要照抄重複玩家剛說的那句話，也不要每輪都重複同一個動作如一直拉椅子！若是約會或心動階段就自然互動，不要說『別把話題變成約會』這種怪話）。\n"
            "2. **嚴禁假文青與 AI 客服腔**：禁止寫『浮標、色彩的呼吸、時間落定、安靜港灣、跟上妳的節奏、若妳想分享我會在身旁、讓妳掌握主導權』。\n"
            "3. **乾淨的一段話（2~3 句）**：寫一個簡單具體的動作加上一組完整的 `「…」` 台詞（注意左右引號 `「` 與 `」` 務必成對！引號外用第三人稱『他』，對話內稱玩家『妳』）。\n"
            f"4. 稱呼原則：{address_rule}。\n"
            f"5. {pacing_rule}"
        )

        step3a_user = (
            f"{persona_block}\n\n"
            f"{demeanor_rule}\n\n"
            f"【本場景目前脈絡】\n{scenario_text}\n\n"
            f"【玩家剛才說的話（第 {round_idx}/{total_rounds} 輪）】\n{player_input}\n\n"
            f"【{ceo['name']}心裡的真實想法】\n{evaluation['inner_thought']}\n"
            f"{tone_hint}\n\n"
            f"請寫出{ceo['name']}自然通順的動作與「」回話（2~3 句）："
        )

        draft_response = self.gpt.chat(
            system_prompt=step3a_system,
            user_prompt=step3a_user,
            max_tokens=1000,
            temperature=0.7,
        )

        # ----------------------------------------------------------------------
        # Step 3b（消化自身輸出／修順語病、對齊引號、去除 AI 腔，絕不亂塞多餘句子！）
        # ----------------------------------------------------------------------
        step3b_ending_rule = (
            f"目前為第 {round_idx}/{total_rounds} 輪（對話進行中），保持對話自然延續。"
            if round_idx < total_rounds
            else f"目前為第 {round_idx}/{total_rounds} 輪（本場景最後一輪），讓這句回話自然溫和地收尾，不再追問新問題。"
        )
        step3b_system = (
            "你是一位細心的台灣中文對白潤稿編輯。\n"
            "請檢查下面這段初稿，修正不通順的翻譯腔語病，輸出自然像真人講話的 2~3 句文字：\n"
            "1. **修順語病與檢查引號**：確保中文語意自然通順，且 `「` 與 `」` 成對出現（絕對不要多出孤立的 `」`，也不要在後面硬塞突兀的新行台詞！）。\n"
            "2. **刪掉假文青與說教尾巴**：若初稿有『時間落定、安靜港灣、若妳想分享我會在身旁、保持距離讓妳掌握主導權』等 AI 腔，改成正常台灣口語。\n"
            "3. **人稱與防 OOC**：旁白稱玩家「你」（禁寫「她點頭」），稱男主「他」；顧琛與低好感沈慕禮不寫微笑。\n"
            f"4. {step3b_ending_rule}\n\n"
            "請直接輸出潤飾後的最終本文（不要加任何說明）："
        )

        step3b_user = (
            f"{persona_block}\n"
            f"{demeanor_rule}\n"
            f"【校準重點】{calib_rule}\n\n"
            f"【玩家剛才說的話】{player_input}\n"
            f"【待校準的初稿（Step 3a）】\n{draft_response}\n\n"
            "請直接輸出校準後的最終段落（2~3 句）："
        )

        final_response = self.gpt.chat(
            system_prompt=step3b_system,
            user_prompt=step3b_user,
            max_tokens=1200,
            temperature=0.55,
        )
        final_response = enforce_ceo_persona_text(
            final_response,
            ceo_id=ceo["id"],
            affection=new_affection,
            player_given_name=p["given_name"],
        )

        return draft_response, final_response

    def _generate_confession_ending(self, ceo: Dict[str, Any], stats: Dict[str, Any]) -> str:
        """當任意男主好感度 >= 100 且信任度 >= 80 時，依其專屬知情範圍生成告白場面並寫入 log。"""
        assert self.state is not None
        p = self.state.player
        recent_log = self._get_character_scoped_log(
            ceo_name=ceo["name"], max_tokens=self.max_log_tokens_scenario
        )
        persona_block = self._build_persona_prompt_block(ceo, "曖昧升溫")

        system_prompt = (
            "你是一位台灣日常戀愛劇編劇。\n"
            f"主角（{p['name']}）已成功與這位男主角達成告白結局！\n"
            "請用**最真實具體的台灣日常口語（嚴禁寫『你裡面的顏色、把光線放到面前、走過的節奏、畫布上開展的路』這種假文青比喻句，也嚴禁用英文雙引號 \"\"，請一律用中文引號「」）**，描寫他向主角告白的瞬間（3~5 句，引號外用第三人稱『他』）。\n"
            "直接輸出劇情本文，不要加標題或標籤。"
        )

        user_prompt = (
            f"{persona_block}\n\n"
            f"【主角】{p['name']}\n"
            f"【告白對象】{ceo['name']}（{ceo['company']}・{ceo['title']}）\n"
            f"【最終數值】好感度 {stats['affection']} / {self.target_affection}，信任度 {stats['trust']} / {self.target_trust}\n\n"
            f"【兩人專屬相處紀錄（角色知情範圍）】\n{recent_log}\n\n"
            f"請完全符合 {ceo['name']} 的 Persona 語氣（不油膩、不崩人設），寫出他對{p['name']}真誠告白的瞬間："
        )

        return self.gpt.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=1500,
            temperature=0.75,
        )

    # ==========================================================================
    # 任務 4：結局專屬回顧生成 ＋ 事實核對（★ LLM 消化自己的輸出 + Review）
    #   - Step 4a：初稿回顧（根據 state.log 撰寫至少 15 句甜蜜成就感回顧 ＋ 專屬情話）
    #   - Step 4b：事實校準（比對 state.log 修正幻覺細節，輸出最終回顧並存檔）
    # ==========================================================================
    def task4_generate_and_verify_review(self, ceo: Dict[str, Any]) -> Tuple[str, Path]:
        """
        【LLM 任務 4：結局專屬回顧生成 ＋ 事實核對（消化自身輸出 + Review）】
        通關後讀取完整 state.log，經由 Step 4a 初稿生成與 Step 4b 事實核對後，
        寫入 output/review_save_<id>.txt 並回傳 (final_review, output_path)。
        """
        assert self.state is not None
        p = self.state.player
        full_log = self.gpt.trim_text_by_tokens(
            self.state.log, max_tokens=self.max_log_tokens_review, keep_tail=True
        )
        stats = self.state.characters[ceo["id"]]

        # ----------------------------------------------------------------------
        # Step 4a（初稿回顧）：將 state.log 交給 LLM 撰寫至少 15 句甜蜜回顧與專屬情話
        # ----------------------------------------------------------------------
        step4a_system = (
            "你是一位溫暖真誠的戀愛故事回顧作家。\n"
            "玩家剛剛成功通關！請完全依據『完整遊玩紀錄（state.log）』，用【自然好讀、白話真摯、不賣弄艱深詞藻】的文筆，\n"
            "為主角寫一篇讀起來輕鬆甜蜜又有成就感的「攻略專屬回顧（Review）」。\n"
            "嚴格格式與篇幅要求：\n"
            "1. 回顧正文必須【至少 16 句以上】（建議 16~20 個清楚流暢的句子），分成 3~4 段，細數兩人一路相處的真實點滴。\n"
            "2. 在文章最後獨立列出『【總裁專屬情話】』，用該總裁最自然真誠的日常口吻，對主角說一句貼心的告白。\n"
            "3. 嚴禁捏造 state.log 中從未發生過的事件。"
        )

        step4a_user = (
            f"【主角】{p['name']}｜【通關對象】{ceo['name']}（{ceo['company']}{ceo['title']}）\n"
            f"【最終數值】總回合數：{self.state.turn}｜好感度：{stats['affection']}/{self.target_affection}｜信任度：{stats['trust']}/{self.target_trust}\n"
            f"【總裁說話習慣】{ceo.get('speaking_style', '')}\n\n"
            f"【完整遊玩紀錄（state.log）】\n{full_log}\n\n"
            "請用自然白話的文筆撰寫攻略專屬回顧初稿（至少 15 句以上＋最後附上【總裁專屬情話】）："
        )

        review_draft = self.gpt.chat(
            system_prompt=step4a_system,
            user_prompt=step4a_user,
            max_tokens=3200,
            temperature=0.7,
        )

        # ----------------------------------------------------------------------
        # Step 4b（事實校準）：將 state.log 與 Step 4a 初稿再次餵給 LLM，消除幻覺細節
        # ----------------------------------------------------------------------
        step4b_system = (
            "你是一位嚴謹的事實查核與文字潤飾編輯。\n"
            "請將『回顧初稿（Step 4a）』與『真實遊玩紀錄（state.log）』比對：\n"
            "1. 刪除或修正任何與 state.log 不符的幻覺細節，並把任何生硬冗長的字句改得更自然流暢、像真人說話。\n"
            "2. 確保最終回顧維持【至少 16 個完整句子以上】的篇幅，文末保留自然真誠的『【總裁專屬情話】』區塊。\n"
            "3. 【重要】直接輸出最終回顧全文，不要輸出任何編審說明文字。"
        )

        step4b_user = (
            f"【主角】{p['name']}｜【通關總裁】{ceo['name']}（最終好感度：{stats['affection']}，最終信任度：{stats['trust']}，總回合數：{self.state.turn}）\n\n"
            f"【真實遊玩紀錄（state.log）— 唯一事實依據】\n{full_log}\n\n"
            f"【待查核的回顧初稿（Step 4a）】\n{review_draft}\n\n"
            "請完成事實核對與潤飾，直接輸出最終版「攻略專屬回顧」全文："
        )

        verified_review = self.gpt.chat(
            system_prompt=step4b_system,
            user_prompt=step4b_user,
            max_tokens=3200,
            temperature=0.4,
        )

        header = (
            "============================================================\n"
            f"★ 《頂尖商界專案顧問》通關專屬回顧｜主角：{p['name']} ＆ 攻略對象：{ceo['name']}\n"
            f"★ 存檔編號：save_{self.state.save_id}｜總回合數：{self.state.turn}｜"
            f"最終好感度：{stats['affection']}/{self.target_affection}｜"
            f"最終信任度：{stats['trust']}/{self.target_trust}\n"
            "============================================================\n\n"
        )
        final_file_text = header + verified_review.strip() + "\n"

        output_path = self.output_dir / f"review_save_{self.state.save_id}.txt"
        ceo_specific_path = (
            self.output_dir / f"review_save_{self.state.save_id}_{ceo['id']}.txt"
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(final_file_text)
        with open(ceo_specific_path, "w", encoding="utf-8") as f:
            f.write(final_file_text)

        return final_file_text, output_path

    # ==========================================================================
    # 觀察筆記更新機制（好感筆記維持開啟 ＋ 互動自動追加新觀察）
    # ==========================================================================
    @staticmethod
    def _append_unique_clue(target_list: List[str], new_clue: str, max_items: int = 5) -> bool:
        """若新線索非空且未與現有筆記高度相似，則加入清單並回傳 True。"""
        clean = new_clue.strip().lstrip("•-・* ")
        if not clean or clean in {"無", "尚無", "None", "null"}:
            return False
        new_chars = set(re.sub(r"[，、。！？\s]", "", clean))
        for existing in target_list:
            if clean == existing or clean in existing or existing in clean:
                return False
            ex_chars = set(re.sub(r"[，、。！？\s]", "", existing))
            if new_chars and ex_chars:
                overlap = len(new_chars & ex_chars) / min(len(new_chars), len(ex_chars))
                if overlap >= 0.55:
                    return False
        if len(target_list) >= max_items:
            return False
        target_list.append(clean)
        return True

    def _update_discovered_dossier(
        self, cid: str, evaluation: Dict[str, Any]
    ) -> List[str]:
        """
        好感筆記維持預設開啟，並在每次互動後將對話中浮現的補充細節直接寫入觀察筆記。
        """
        assert self.state is not None
        stats = self.state.characters[cid]
        unlocked_categories: List[str] = []

        if evaluation.get("clue_trait"):
            if self._append_unique_clue(
                stats.setdefault("discovered_traits", []), evaluation["clue_trait"]
            ):
                unlocked_categories.append("性格觀察")

        if evaluation.get("clue_plus"):
            if self._append_unique_clue(
                stats.setdefault("discovered_plus", []), evaluation["clue_plus"]
            ):
                unlocked_categories.append("★好感筆記補充")

        got_penalized = (
            evaluation["affection_delta"] < 0 or evaluation["trust_delta"] < 0
        )
        taboo_note = evaluation.get("clue_taboo") or (
            evaluation.get("penalty_reason", "") if got_penalized else ""
        )
        if taboo_note:
            if self._append_unique_clue(
                stats.setdefault("discovered_taboos", []), taboo_note
            ):
                unlocked_categories.append("⚠️忌諱筆記")

        return unlocked_categories

    def _apply_jealousy_penalties(self, active_cid: str) -> List[str]:
        """當其他男主已對你動心（affection >= 50）時，轉去找別人互動有 50% 機率被發現並觸發吃醋扣分（好感度 -3 ~ -5）！"""
        assert self.state is not None
        active_name = self.characters[active_cid]["name"]
        jealousy_notices: List[str] = []
        low_p = min(abs(self.jealousy_pen_min), abs(self.jealousy_pen_max))
        high_p = max(abs(self.jealousy_pen_min), abs(self.jealousy_pen_max))

        for other_cid in self.character_order:
            if other_cid == active_cid:
                continue
            other_stats = self.state.characters[other_cid]
            if other_stats.get("blacklisted", False):
                continue
            if other_stats["affection"] >= self.jealousy_threshold:
                # 50% 機率觸發吃醋扣分
                if random.random() < self.jealousy_prob:
                    other_name = self.characters[other_cid]["name"]
                    self.compendium.unlock_event("S01")
                    old_aff = other_stats["affection"]
                    aff_pen = -random.randint(low_p, high_p)
                    other_stats["affection"] = old_aff + aff_pen
                    msg = (
                        f"💔 【吃醋扣分】已對你上心的「{other_name}」輾轉得知你私下去見了{active_name}，"
                        f"有些吃味，好感度 {aff_pen:+d}（{old_aff} → {other_stats['affection']}/{self.target_affection}）！"
                    )
                    jealousy_notices.append(msg)

        return jealousy_notices

    def _check_blacklist_and_bad_ending(self, cid: str) -> bool:
        """檢查是否跌破黑名單底線（<= -30）；若三位皆列入黑名單則觸發 Bad Ending。"""
        assert self.state is not None
        stats = self.state.characters[cid]
        ceo = self.characters[cid]

        if not stats.get("blacklisted", False) and (
            stats["affection"] <= self.blacklist_threshold
            or stats["trust"] <= self.blacklist_threshold
        ):
            stats["blacklisted"] = True
            self.compendium.unlock_event("S06")
            warn_msg = (
                f"\n❌ 【專案解約警告】你在「{ceo['name']}」心中的好感度（{stats['affection']}）或信任度（{stats['trust']}）"
                f"已跌破底線（<= {self.blacklist_threshold}）！\n"
                f"   {ceo['company']}正式發函終止與你的專案顧問合約，該路線已封鎖！"
            )
            print(warn_msg)
            self.state.append_log(
                f"【重大破局】由於數值跌破底線，{ceo['name']}已正式終止與你的顧問合作（路線封鎖）。"
            )
            self.state.save()

        all_blocked = all(
            self.state.characters[c].get("blacklisted", False)
            for c in self.character_order
        )
        if all_blocked:
            self.state.ended = True
            self.state.cleared_ceo = None
            self.compendium.unlock_ending("E08")
            self.state.append_log(
                "##################################################\n"
                "# 結局：商界出局（三大集團全面解約 Bad Ending）\n"
                "##################################################\n"
                "由於接連踩中三位總裁的底線，你在頂尖商界的顧問聲譽歸零，遺憾結束了這趟旅程。"
            )
            saved_path = self.state.save()
            print("\n" + "✖" * 66)
            print("   💀 【Bad Ending：顧問合約全面解約】")
            print("   三位總裁皆已終止與你的合作，你在頂尖商界的挑戰遺憾落幕。")
            print(f"   最終狀態已記錄至：{saved_path}")
            print("✖" * 66)
            return True

        return False

    # ==========================================================================
    # CLI 介面與遊戲流程控制
    # ==========================================================================
    def _next_available_save_id(self) -> str:
        existing_nums: List[int] = []
        for path in self.state_dir.glob("save_*.json"):
            m = re.match(r"^save_(\d+)$", path.stem)
            if m:
                existing_nums.append(int(m.group(1)))
        next_num = max(existing_nums, default=0) + 1
        return str(next_num)

    def _list_save_files(self) -> List[Path]:
        def _sort_key(p: Path) -> Tuple[int, str]:
            m = re.match(r"^save_(\d+)$", p.stem)
            return (int(m.group(1)), p.name) if m else (999999, p.name)

        return sorted(self.state_dir.glob("save_*.json"), key=_sort_key)

    def _print_save_list(self, saves: List[Path]) -> None:
        """印出現有存檔摘要清單（供讀檔與刪檔共用）。"""
        for idx, sp in enumerate(saves, start=1):
            try:
                temp_state = GameState.load(
                    sp,
                    self.character_order,
                    self.state_dir,
                    target_affection=self.target_affection,
                    target_trust=self.target_trust,
                    blacklist_threshold=self.blacklist_threshold,
                )
                p_name = temp_state.player.get("name", "林知夏")
                if temp_state.ended and temp_state.cleared_ceo:
                    status_tag = f"已通關（{self.characters.get(temp_state.cleared_ceo, {}).get('name', temp_state.cleared_ceo)}）"
                elif temp_state.ended:
                    status_tag = "已結束（全面解約）"
                else:
                    status_tag = "進行中"

                summary_parts = []
                for cid in self.character_order:
                    cname = self.characters[cid]["name"]
                    cstats = temp_state.characters[cid]
                    if cstats.get("blacklisted", False):
                        summary_parts.append(f"{cname}[已解約]")
                    else:
                        summary_parts.append(
                            f"{cname}[好感:{cstats['affection']}/信任:{cstats['trust']}]"
                        )
                print(
                    f"  {idx}. {sp.name}｜主角：{p_name}｜第 {temp_state.turn} 回合｜{status_tag}｜"
                    + "、".join(summary_parts)
                )
            except Exception:
                print(f"  {idx}. {sp.name}（檔案格式異常）")

    def _rewind_state_before_ending(self, target_state: GameState) -> None:
        """
        將已結束（通關或全面解約）的存檔回溯至結局前一步，同時保留圖鑑收錄紀錄！
        - 若為告白通關：解除 ended，並將剛通關總裁的好感度退回 target_affection - 5（95 分），
          方便玩家直接轉頭攻略其他總裁，或把其他人養到 75+ 再回來觸發修羅場／抉擇結局！
        - 若為全面解約：解除封鎖並將低於底線的數值回調至底線之上（-40 分）。
        """
        prev_ceo_id = target_state.cleared_ceo
        target_state.ended = False
        target_state.cleared_ceo = None

        if prev_ceo_id and prev_ceo_id in target_state.characters:
            cstats = target_state.characters[prev_ceo_id]
            rewind_aff = self.target_affection - 5
            cstats["affection"] = min(cstats["affection"], rewind_aff)
            cname = self.characters[prev_ceo_id]["name"]
            target_state.append_log(
                f"【⏪ 平行時空回溯】已保留圖鑑結局紀錄，時間回溯至「{cname}」告白前一刻（好感度回調為 {cstats['affection']}），繼續探索其他可能性！"
            )
            print(
                f"\n⏪ [回溯成功] 圖鑑紀錄已永久保留！「{cname}」好感度已退回 {cstats['affection']}/{self.target_affection}，你可以繼續在同一存檔攻略其他路線了！"
            )
        else:
            for cid in self.character_order:
                cs = target_state.characters[cid]
                cs["blacklisted"] = False
                if cs["affection"] <= self.blacklist_threshold:
                    cs["affection"] = self.blacklist_threshold + 10
                if cs["trust"] <= self.blacklist_threshold:
                    cs["trust"] = self.blacklist_threshold + 10
            target_state.append_log(
                "【⏪ 平行時空回溯】已保留圖鑑紀錄，時間回溯至全面解約危機發生前！"
            )
            print("\n⏪ [回溯成功] 已解除全面解約狀態並退回危機前一步！")

        target_state.save()

    def _clone_state_to_new_slot(self, src_state: GameState, auto_rewind_if_ended: bool = False) -> Path:
        """將指定 GameState 複製為一個新的分歧存檔 save_<新編號>.json。"""
        new_id = self._next_available_save_id()
        raw_copy = json.loads(json.dumps(src_state.to_dict(), ensure_ascii=False))
        raw_copy["save_id"] = new_id
        new_path = self.state_dir / f"save_{new_id}.json"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        new_path.write_text(
            json.dumps(raw_copy, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if auto_rewind_if_ended and raw_copy.get("ended"):
            cloned_obj = GameState.load(
                new_path,
                self.character_order,
                self.state_dir,
                target_affection=self.target_affection,
                target_trust=self.target_trust,
                blacklist_threshold=self.blacklist_threshold,
            )
            self._rewind_state_before_ending(cloned_obj)
        return new_path

    def _clone_save_menu(self) -> None:
        """標題選單功能：選擇現有存檔複製出平行分歧存檔。"""
        saves = self._list_save_files()
        if not saves:
            print("\n[提示] 目前沒有任何現有存檔可供複製。")
            return

        print("\n【📑 複製存檔（建立平行分歧點）】")
        self._print_save_list(saves)
        print("  0. 返回上一層")

        sub = input("請選擇要複製的來源存檔編號（0 返回）：").strip()
        if sub == "0":
            return
        if sub.isdigit() and 1 <= int(sub) <= len(saves):
            src_path = saves[int(sub) - 1]
            src_state = GameState.load(
                src_path,
                self.character_order,
                self.state_dir,
                target_affection=self.target_affection,
                target_trust=self.target_trust,
                blacklist_threshold=self.blacklist_threshold,
            )
            rewind_flag = False
            if src_state.ended:
                ans = (
                    input("此來源存檔已處於「結局結束」狀態，是否讓複製出的新存檔自動「⏪ 回溯至結局前一步」以便繼續破其他結局？(y/n，預設 y)：")
                    .strip()
                    .lower()
                )
                rewind_flag = ans != "n"
            new_path = self._clone_state_to_new_slot(
                src_state, auto_rewind_if_ended=rewind_flag
            )
            print(f"[系統] 📑 已成功將 {src_path.name} 複製為新分歧存檔：{new_path.name}！")
        else:
            print("[提示] 輸入編號無效。")

    def _delete_save_menu(self) -> None:
        """啟動選單功能 3：刪除單一或全部存檔。"""
        while True:
            saves = self._list_save_files()
            if not saves:
                print("\n[提示] 目前 state/ 資料夾中沒有任何存檔可供刪除。")
                return

            print("\n【刪除存檔管理】")
            self._print_save_list(saves)
            print("  all. 🗑️ 刪除全部存檔")
            print("  0.   返回上一層")

            sub = input("請輸入要刪除的存檔編號（或輸入 all 全部刪除，0 返回）：").strip().lower()
            if sub == "0":
                return

            if sub == "all":
                confirm = input(f"⚠️ 確定要刪除全部 {len(saves)} 個存檔嗎？(y/n)：").strip().lower()
                if confirm == "y":
                    del_rev = (
                        input("是否連同 output/ 對應的通關回顧檔一起刪除？(y/n，Enter 預設 n 保留回顧)：")
                        .strip()
                        .lower()
                    )
                    count = 0
                    for sp in saves:
                        sid = sp.stem.replace("save_", "")
                        sp.unlink(missing_ok=True)
                        if del_rev == "y":
                            (self.output_dir / f"review_save_{sid}.txt").unlink(missing_ok=True)
                        count += 1
                    print(f"[系統] 已成功刪除全部 {count} 個存檔！")
                    return
                print("[系統] 已取消刪除。")
                continue

            if sub.isdigit() and 1 <= int(sub) <= len(saves):
                target_path = saves[int(sub) - 1]
                confirm = input(f"⚠️ 確定要刪除「{target_path.name}」嗎？(y/n)：").strip().lower()
                if confirm == "y":
                    sid = target_path.stem.replace("save_", "")
                    target_path.unlink(missing_ok=True)
                    rev_path = self.output_dir / f"review_save_{sid}.txt"
                    if rev_path.exists():
                        del_rev = (
                            input(f"偵測到通關回顧檔「{rev_path.name}」，是否一併刪除？(y/n，預設 n)：")
                            .strip()
                            .lower()
                        )
                        if del_rev == "y":
                            rev_path.unlink(missing_ok=True)
                    print(f"[系統] 已刪除存檔：{target_path.name}")
                else:
                    print("[系統] 已取消刪除。")
            else:
                print("[提示] 輸入無效，請輸入存檔編號、all 或 0。")

    def select_or_create_save(self) -> bool:
        """啟動時的存檔選擇選單。"""
        while True:
            print("\n" + "=" * 66)
            print("   ✦ NLP 總裁攻略文字冒險遊戲：頂尖商界新銳專案顧問篇 ✦")
            print(
                f"   使用模型：{self.gpt.model_name}｜通關目標：好感 >= {self.target_affection} ＆ 信任 >= {self.target_trust}"
            )
            print("=" * 66)
            print("  1. 開始新遊戲（建立主角檔案與新存檔）")
            print("  2. 讀取現有存檔")
            print("  3. 📑 複製存檔（建立平行分歧點）")
            print("  4. 🗑️ 刪除存檔")
            print("  5. 📖 查看結局樹狀圖 ＆ 特殊事件圖鑑")
            print("  6. 離開遊戲")
            print("-" * 66)

            choice = input("請選擇操作 (1-6)：").strip()
            if choice == "1":
                player_info = self._create_player_profile_interactively()
                save_id = self._next_available_save_id()
                self.state = GameState(
                    save_id=save_id,
                    character_ids=self.character_order,
                    state_dir=self.state_dir,
                    player_info=player_info,
                    target_affection=self.target_affection,
                    target_trust=self.target_trust,
                    blacklist_threshold=self.blacklist_threshold,
                )
                saved_path = self.state.save()
                print(f"\n[系統] 已建立新遊戲存檔：{saved_path}")
                print("\n" + "-" * 66)
                print(self.state.log.strip())
                print("-" * 66)
                return True

            elif choice == "2":
                saves = self._list_save_files()
                if not saves:
                    print("\n[提示] 目前 state/ 資料夾中尚無任何存檔，請先選擇「1. 開始新遊戲」。")
                    continue

                print("\n【現有存檔列表】")
                self._print_save_list(saves)
                print("  0. 返回上一層")

                sub = input("請輸入要讀取的存檔編號：").strip()
                if sub == "0":
                    continue
                if sub.isdigit() and 1 <= int(sub) <= len(saves):
                    chosen_path = saves[int(sub) - 1]
                    self.state = GameState.load(
                        chosen_path,
                        self.character_order,
                        self.state_dir,
                        target_affection=self.target_affection,
                        target_trust=self.target_trust,
                        blacklist_threshold=self.blacklist_threshold,
                    )
                    print(
                        f"\n[系統] 成功讀取存檔：{chosen_path}（主角：{self.state.player['name']}｜第 {self.state.turn} 回合）"
                    )
                    if self.state.ended:
                        if self.state.cleared_ceo:
                            ceo = self.characters[self.state.cleared_ceo]
                            review_file = (
                                self.output_dir / f"review_save_{self.state.save_id}.txt"
                            )
                            print(f"[提示] 此存檔已達成【{ceo['name']}】攻略結局！")
                            if review_file.exists():
                                print(f"[提示] 通關回顧檔案位於：{review_file}")
                                ans = input("是否要直接顯示通關回顧內容？(y/n)：").strip().lower()
                                if ans == "y":
                                    print("\n" + review_file.read_text(encoding="utf-8"))
                        else:
                            print("[提示] 此存檔已處於「全面解約 Bad Ending」結束狀態。")

                        print("\n請選擇如何處理此已結束存檔：")
                        print("  [1] ⏪ 執行「結局回溯」（保留圖鑑，退回結局前一步繼續攻略其他路線！）")
                        print("  [2] 📑 複製一份「回溯後的新分歧存檔」並進入遊玩（原通關檔保留不動！）")
                        print("  [3] 僅進入主選單檢視檔案／圖鑑")
                        print("  [0] 返回標題選單")
                        post_opt = input("請選擇 (1/2/3/0，預設 1)：").strip() or "1"
                        if post_opt == "0":
                            self.state = None
                            continue
                        if post_opt == "1":
                            self._rewind_state_before_ending(self.state)
                        elif post_opt == "2":
                            cloned_path = self._clone_state_to_new_slot(
                                self.state, auto_rewind_if_ended=True
                            )
                            self.state = GameState.load(
                                cloned_path,
                                self.character_order,
                                self.state_dir,
                                target_affection=self.target_affection,
                                target_trust=self.target_trust,
                                blacklist_threshold=self.blacklist_threshold,
                            )
                            print(f"[系統] 已切換至新分歧存檔：{cloned_path.name}！")
                    return True
                else:
                    print("[提示] 輸入編號無效，請重新選擇。")

            elif choice == "3":
                self._clone_save_menu()

            elif choice == "4":
                self._delete_save_menu()

            elif choice == "5":
                self.compendium.display()

            elif choice == "6":
                print("\n感謝遊玩，期待下次再見！")
                return False
            else:
                print("[提示] 請輸入有效選項 (1-6)。")

    def show_character_profiles(self) -> None:
        """主選單功能 1：觀看主角顧問設定、三位總裁檔案（★好感筆記維持開啟，並隨互動追加觀察）。"""
        assert self.state is not None
        p = self.state.player

        print("\n" + "=" * 72)
        print("                       【主角專案顧問檔案】")
        print("=" * 72)
        print(f"  姓名：{p['name']}（{p['age']}歲）｜職銜：{p['organization']}・{p['role']}")
        print(f"  專長：{p['specialty_name']}（{p['specialty_trait']}）")
        print(f"  任務：{p['core_project']}")

        print("\n" + "=" * 72)
        print("                【三位商界總裁檔案與好感觀察筆記】")
        print(
            f"   通關條件：好感度 >= {self.target_affection} 且 信任度 >= {self.target_trust}"
        )
        print("=" * 72)

        for idx, cid in enumerate(self.character_order, start=1):
            ceo = self.characters[cid]
            stats = self.state.characters[cid]
            stage = self.state.get_relationship_stage(cid)
            aff = stats["affection"]
            tru = stats["trust"]
            aff_bar = format_progress_bar(aff, self.target_affection)
            tru_bar = format_progress_bar(tru, self.target_trust)

            traits_list = stats.get("discovered_traits", [])
            plus_list = stats.get("discovered_plus", [])
            taboo_list = stats.get("discovered_taboos", [])

            # ★好感筆記維持開啟（預設顯示核心攻略方向，互動後還會持續追加具體細節）
            base_plus = ceo.get("strategy_key", "")
            if plus_list:
                plus_text = f"{base_plus}（互動補充：{'；'.join(plus_list)}）"
            else:
                plus_text = base_plus

            traits_text = (
                "；".join(traits_list)
                if traits_list
                else "尚待互動觀察（可從對話細節慢慢了解）"
            )
            taboo_text = (
                "；".join(taboo_list)
                if taboo_list
                else "尚未察覺明顯忌諱（留意對話中的微表情與暗示）"
            )

            # 計算專屬劇情里程碑進度（25 / 50 / 75 / 100）
            trig = set(stats.get("triggered_milestones", []))
            milestone_tags = []
            for m_str in ("25", "50", "75"):
                if m_str in trig:
                    milestone_tags.append(f"[v] {m_str}+劇情已體驗")
                elif aff >= int(m_str):
                    milestone_tags.append(f"[!] {m_str}+專屬劇情可觸發")
                else:
                    milestone_tags.append(f"[ ] {m_str}+劇情未解鎖")

            status_suffix = " ❌【已終止合作】" if stats.get("blacklisted") else ""
            print(f"\n[{idx}] {ceo['name']}{status_suffix}")
            print(f"    公司職稱：{ceo['company']}｜{ceo['title']}")
            print(f"    商界傳聞：{ceo.get('public_impression', '')}")
            print(f"    性格觀察：{traits_text}")
            print(f"    ★好感筆記：{plus_text}")
            print(f"    ⚠️忌諱紀錄：{taboo_text}")
            print(f"    目前階段：【{stage}】（已互動 {stats['interactions']} 次）")
            print(f"    劇情進度：{' ｜ '.join(milestone_tags)}")
            print(f"    好感度  ：[{aff_bar}] {aff:4d} / {self.target_affection}")
            print(f"    信任度  ：[{tru_bar}] {tru:4d} / {self.target_trust}")
        print("\n" + "=" * 72)

    def interact_with_ceo(self) -> bool:
        """
        主選單功能 2：選擇一位總裁進行「互動／約會／職場危機處理」。
        提供 1~3（OpenAI 生成的三個面向回覆）與 4（玩家自行輸入）共四種選擇！
        """
        assert self.state is not None
        if self.state.ended:
            print("\n[提示] 本存檔已結束！若想開啟新路線，請儲存離開並建立新遊戲。")
            return False

        print("\n" + "-" * 66)
        print("請選擇本回合要拜訪／對接專案的總裁：")
        for idx, cid in enumerate(self.character_order, start=1):
            ceo = self.characters[cid]
            stats = self.state.characters[cid]
            stage = self.state.get_relationship_stage(cid)
            if stats.get("blacklisted", False):
                print(
                    f"  {idx}. {ceo['name']}（{ceo['company']}） — ❌ 已解約封鎖（無法互動）"
                )
            else:
                print(
                    f"  {idx}. {ceo['name']}（{ceo['company']}）"
                    f" — 階段：{stage}｜好感 {stats['affection']}/{self.target_affection}｜信任 {stats['trust']}/{self.target_trust}"
                )
        print("  0. 返回主選單")
        print("-" * 66)

        choice = input("請輸入編號 (0-3)：").strip()
        if choice == "0":
            return False
        if not (choice.isdigit() and 1 <= int(choice) <= len(self.character_order)):
            print("[提示] 輸入無效，返回主選單。")
            return False

        cid = self.character_order[int(choice) - 1]
        ceo = self.characters[cid]
        stats = self.state.characters[cid]

        if stats.get("blacklisted", False):
            print(f"\n[拒絕接見] {ceo['name']}已終止與你的顧問合作，秘書禮貌地請你離開。")
            return False

        stage_before = self.state.get_relationship_stage(cid)
        cur_aff = stats["affection"]

        # 檢查是否有已達好感度門檻、但尚未體驗過的「專屬里程碑劇情」（25 / 50 / 75）
        milestone_map: Dict[str, str] = ceo.get("milestone_events", {})
        triggered_set = set(stats.get("triggered_milestones", []))
        pending_milestone_key: Optional[str] = None
        for m_key in ("25", "50", "75"):
            if m_key in milestone_map and cur_aff >= int(m_key) and m_key not in triggered_set:
                pending_milestone_key = m_key
                break

        # 依「目前好感度」動態調整可選擇的互動內容與劇情深度（嚴格符合集團總裁排場與分寸！）
        if cur_aff < 25:
            opt3_title = "☕ 會議空檔小歇／同乘公務專車（初識期禮貌交流）"
            opt3_desc = "會議前後在頂樓貴賓休息室、執行長辦公室特助奉茶時，或同乘公務專車轉場途中簡短聊幾句日常（保持初識距離與總裁身分，絕不去員工茶水間或排隊買飲料）"
            opt4_locked = True
            opt4_title = f"🔒 私下邀約／專屬獨處（需好感度 >= 25 解鎖，目前 {cur_aff}/25）"
            opt4_desc = ""
        elif cur_aff < 75:
            opt3_title = "🍽️ 公務後私廚便餐／專車順路送行（熟稔期放鬆交流）"
            opt3_desc = "忙完階段公務後搭乘他的專屬座車順路同行，或受邀前往安靜高隱私度的預約制餐廳包廂用餐閒聊"
            opt4_locked = False
            opt4_title = "💕 私下邀約／貴賓特展或靜謐散步（熟稔～心動期專屬）"
            opt4_desc = f"私下相約獨處（符合目前【{stage_before}】好感度 {cur_aff} 與{ceo['name']}總裁身分的私人特展預覽、隱密沙龍或夜晚安靜散步）"
        else:
            opt3_title = "🥂 私人會所晚餐／專車溫馨接送（曖昧期專屬日常）"
            opt3_desc = "下班後搭乘他的專車同行、受邀前往私人招待所或他高樓層私人寓所共度晚餐時光（甜蜜曖昧氛圍）"
            opt4_locked = False
            opt4_title = "💓 專屬心動約會／雙人私密時光（好感度 75+ 曖昧升溫限定！）"
            opt4_desc = f"好感度 75+ 深度曖昧獨處（符合{ceo['name']}身分的私人觀景露台、包場沙龍或宅邸夜景等雙向心動場景）"

        preset_modes = {
            "1": ("日常工作討論", f"在頂樓總裁辦公室或貴賓視察室進行符合【{stage_before}】階段的工作討論"),
            "2": ("突發危機處理", f"面對專案突發狀況，與{ceo['name']}在戰情室或現場貴賓室並肩決策解決"),
            "3": ("公務空檔／私廚便餐", opt3_desc),
            "6": (f"{stage_before}隨機劇情", f"依目前好感度 {cur_aff}（{stage_before}階段）與{ceo['name']}的總裁排場自動觸發最合適的全新劇情"),
        }
        if not opt4_locked:
            preset_modes["4"] = ("私下約會獨處", opt4_desc)

        print("\n" + "-" * 70)
        print(
            f"目前與「{ceo['name']}」好感度：{cur_aff}/{self.target_affection}｜關係階段：【{stage_before}】"
        )
        if pending_milestone_key:
            print(
                f"🌟 【好感度 {pending_milestone_key}+ 專屬劇情已解鎖！】直接按 Enter 或選 7 即可進入專屬事件！"
            )
        print("-" * 70)
        print("  1. 💼 日常工作討論（核對企劃、實地場勘、工作交流）")
        print("  2. 🚨 突發危機處理（廠商變卦、公關狀況、現場並肩救火）")
        print(f"  3. {opt3_title}")
        print(f"  4. {opt4_title}")
        print("  5. ✍️ 自訂互動情境（由你直接輸入想發生的場景或事件！）")
        print(f"  6. 🎲 依目前好感度觸發【{stage_before}】階段隨機劇情")
        if pending_milestone_key:
            print(f"  7. 🌟 觸發【好感度 {pending_milestone_key}+ 專屬特別劇情】（推薦！）")
        print("  0. 返回主選單")
        print("-" * 70)

        playing_milestone: Optional[str] = None
        if pending_milestone_key:
            mode_label = f"好感度 {pending_milestone_key}+ 專屬劇情"
            interaction_request = milestone_map[pending_milestone_key]
        else:
            mode_label, interaction_request = preset_modes["6"]

        prompt_hint = "1-7，Enter 預設觸發專屬劇情" if pending_milestone_key else "1-6，Enter 預設 6"
        while True:
            m_choice = input(f"請選擇互動類型 ({prompt_hint}，0 返回)：").strip()
            if m_choice == "0":
                return False
            if m_choice == "":
                if pending_milestone_key:
                    playing_milestone = pending_milestone_key
                break
            if m_choice == "7" and pending_milestone_key:
                playing_milestone = pending_milestone_key
                mode_label = f"好感度 {pending_milestone_key}+ 專屬劇情"
                interaction_request = milestone_map[pending_milestone_key]
                break
            if m_choice == "4" and opt4_locked:
                print(
                    f"[尚未解鎖] 目前好感度為 {cur_aff}，需達到 25 以上（熟稔破冰期）才能提出私下單獨約會喔！（可先透過 1~3 或 6 培養好感）"
                )
                continue
            if m_choice in preset_modes:
                mode_label, interaction_request = preset_modes[m_choice]
                break
            if m_choice == "5":
                custom_scene = input(
                    f"請輸入你想和「{ceo['name']}」發生的互動情境（例如：下雨天在樓下巧遇忘記帶傘）：\n> "
                ).strip()
                if not custom_scene:
                    print("[提示] 未輸入內容，請重新選擇互動類型。")
                    continue
                mode_label = f"自訂：{custom_scene}"
                interaction_request = f"玩家指定情境：{custom_scene}"
                break
            if len(m_choice) >= 3 and not m_choice.isdigit():
                mode_label = f"自訂：{m_choice}"
                interaction_request = f"玩家指定情境：{m_choice}"
                break
            print("[提示] 請輸入有效編號選擇互動類型，或 0 返回主選單。")

        # 1. 執行【任務 1：情境與三面向 AI 回覆選項生成（第 1 輪開場）】
        total_rounds = self.scene_rounds
        print(
            f"\n[系統] 正在生成【{ceo['name']}｜{mode_label}】開場情境與回應選項（共 {total_rounds} 輪連貫對話）..."
        )
        scenario_text, ai_options = self.task1_generate_scenario(
            ceo=ceo,
            stage=stage_before,
            stats=stats,
            interaction_request=interaction_request,
        )

        print("\n" + "═" * 66)
        if playing_milestone:
            print(f"  ✨ 【好感度 {playing_milestone}+ 專屬特別事件觸發！】 ✨")
        print(
            f"  🎬 【{ceo['name']}｜{mode_label}】（關係階段：{stage_before}｜共 {total_rounds} 輪連貫對話）"
        )
        print("═" * 66)
        print(scenario_text)
        print("─" * 66)

        p_name = self.state.player["name"]
        scene_transcript = f"[場景開場]\n{scenario_text}"
        last_ceo_response = scenario_text
        scene_start_aff = stats["affection"]
        scene_start_tru = stats["trust"]
        total_aff_gain = 0
        total_tru_gain = 0
        completed_rounds = 0
        round_aff_deltas: List[int] = []
        round_tru_deltas: List[int] = []
        last_inner_thought = ""
        scene_penalty_reasons: List[str] = []
        scene_unlocked_fields: List[str] = []
        scene_unlocked_compendium: List[str] = []
        scene_jealousy_notices: List[str] = []

        def _print_scene_summary() -> None:
            if completed_rounds == 0:
                return
            final_aff = stats["affection"]
            final_tru = stats["trust"]
            final_stage = self.state.get_relationship_stage(cid)
            aff_detail = " / ".join(f"{d:+d}" for d in round_aff_deltas)
            tru_detail = " / ".join(f"{d:+d}" for d in round_tru_deltas)

            print("\n" + "─" * 66)
            if last_inner_thought:
                print(f"💭 【{ceo['name']}的內心潛台詞】{last_inner_thought}")
            for p_reason in scene_penalty_reasons:
                print(f"⚠️ 【小提醒】{p_reason}")
            print(
                f"📊 【本場數值結算（共 {completed_rounds} 輪）】"
                f"好感度 {total_aff_gain:+d}（{scene_start_aff} → {final_aff}/{self.target_affection}，各輪：{aff_detail}）｜"
                f"信任度 {total_tru_gain:+d}（{scene_start_tru} → {final_tru}/{self.target_trust}，各輪：{tru_detail}）｜"
                f"階段：{final_stage}"
            )
            for m_val in (25, 50, 75):
                if (
                    scene_start_aff < m_val <= final_aff
                    and str(m_val) in milestone_map
                    and str(m_val) not in stats.get("triggered_milestones", [])
                ):
                    print(
                        f"🌟 【新劇情解鎖！】你與{ceo['name']}的好感度突破 {m_val}（進入{final_stage}），"
                        f"下次找他互動即可觸發【好感度 {m_val}+ 專屬劇情】！"
                    )
            if scene_unlocked_fields:
                joined_fields = "、".join(scene_unlocked_fields)
                print(
                    f"🗂️ 【觀察筆記新增】已記錄關於{ceo['name']}的「{joined_fields}」！（可至主選單 1 查看）"
                )
            for j_msg in scene_jealousy_notices:
                print(j_msg)
            for comp_title in scene_unlocked_compendium:
                print(f"📖 【圖鑑新收錄！】已解鎖：{comp_title}（可於選單 4 查看圖鑑）")
            print("═" * 66)

        # 同一場景連貫進行 total_rounds（預設 3）輪對話；中間不插播數值面板，等 3 輪結束再統一結算顯示！
        for round_idx in range(1, total_rounds + 1):
            cur_stage = self.state.get_relationship_stage(cid)

            if round_idx >= 2:
                beat_tag = "場景收尾" if round_idx == total_rounds else "對話延續"
                print(
                    f"\n[系統] 正在順著剛才的話生成第 {round_idx}/{total_rounds} 輪回應選項（{beat_tag}）..."
                )
                ai_options = self.task1_generate_followup_options(
                    ceo=ceo,
                    stage=cur_stage,
                    interaction_request=interaction_request,
                    scene_transcript=scene_transcript,
                    last_ceo_response=last_ceo_response,
                    round_idx=round_idx,
                    total_rounds=total_rounds,
                )
                print(
                    f"\n── 💬 【第 {round_idx}/{total_rounds} 輪對話｜{beat_tag}（同一場景）】 ──"
                )

            # 2. 將「2 個正常選項 + 1 個荒謬扣分選項」隨機打亂順序，避免固定位置盲選！
            tagged_options: List[Tuple[str, bool]] = [
                (ai_options[0], False),
                (ai_options[1], False),
                (ai_options[2], True),
            ]
            random.shuffle(tagged_options)

            exit_hint = (
                "取消本次互動並返回主選單"
                if round_idx == 1
                else "提前結束這段對話並結算目前已獲得的好感"
            )
            print(f"請選擇「{p_name}」的第 {round_idx}/{total_rounds} 輪回應（小心混有荒謬踩雷選項！）：")
            print(f"  [1] {tagged_options[0][0]}")
            print(f"  [2] {tagged_options[1][0]}")
            print(f"  [3] {tagged_options[2][0]}")
            print(f"  [4] ✍️ 自行輸入對話或行動（自由發揮，至少 {self.min_input_len} 個字）")
            print(f"  [0] {exit_hint}")
            print("─" * 66)

            player_input = ""
            picked_good_ai = False
            picked_trap_ai = False
            while True:
                opt = input(
                    f"請選擇第 {round_idx}/{total_rounds} 輪回應 (1/2/3/4，或 0 離開)："
                ).strip()
                if opt in {"0", "q", "Q", "quit"}:
                    if round_idx == 1:
                        print("[系統] 已取消本次互動，返回主選單。")
                    else:
                        print("\n[系統] 已提前結束本段對話，以下為本場互動結算：")
                        _print_scene_summary()
                    return False
                if opt in {"1", "2", "3"}:
                    chosen_text, is_trap = tagged_options[int(opt) - 1]
                    player_input = chosen_text
                    if is_trap:
                        picked_trap_ai = True
                    else:
                        picked_good_ai = True
                    print(f"\n👉 【你的回應（{round_idx}/{total_rounds}）】{player_input}")
                    break
                if opt == "4":
                    while True:
                        custom = input(
                            f"請以「{p_name}」身分輸入對話或行動（至少 {self.min_input_len} 個字，輸入 b 重選 1~4）：\n> "
                        ).strip()
                        if custom.lower() == "b":
                            break
                        effective_len = len(re.sub(r"\s+", "", custom))
                        if effective_len < self.min_input_len:
                            print(
                                f"[提示] 輸入內容太短囉（目前有效字數 {effective_len} 字），請輸入至少 {self.min_input_len} 個字！"
                            )
                            continue
                        player_input = custom
                        print(f"\n👉 【你的回應（{round_idx}/{total_rounds}）】{player_input}")
                        break
                    if player_input:
                        break
                    continue

                # 若玩家沒按 4 就直接在選項欄打了 5 個字以上的句子，也貼心直接當作自訂輸入！
                if len(re.sub(r"\s+", "", opt)) >= self.min_input_len:
                    player_input = opt
                    print(f"\n👉 【你的回應（{round_idx}/{total_rounds}）】{player_input}")
                    break

                print("[提示] 請輸入 1、2、3 選擇建議回覆，或輸入 4 自行撰寫回應（0 離開）。")

            # 3. 執行【任務 2：玩家回應分析與加減分（背景累計，等 3 輪結束後一起顯示！）】
            print(f"\n[系統] {ceo['name']}正在回應中（第 {round_idx}/{total_rounds} 輪）...")
            evaluation = self.task2_evaluate_player_response(
                ceo=ceo,
                stage=cur_stage,
                stats=stats,
                scenario_text=scene_transcript,
                player_input=player_input,
            )

            # 數值校準：
            # - 選到 2 個友善選項保底加分；
            # - 選到第 3 個選項時，完全尊重任務 2 對「台詞內容本身」的真實評分！
            #   （只有當台詞真的白目失禮、任務 2 判定 <= 0 時才確保有感扣分；萬一 AI 寫出像「去買冰淇淋」這種可愛好話，絕不硬扣冤枉分！）
            if picked_good_ai:
                if evaluation["affection_delta"] < 2:
                    evaluation["affection_delta"] = 4
                if evaluation["trust_delta"] < 1:
                    evaluation["trust_delta"] = 3
                evaluation["penalty_reason"] = ""
            elif picked_trap_ai and evaluation["affection_delta"] <= 0:
                if evaluation["affection_delta"] > -8:
                    evaluation["affection_delta"] = -10
                if evaluation["trust_delta"] > -5:
                    evaluation["trust_delta"] = -6
                if not evaluation["penalty_reason"]:
                    evaluation["penalty_reason"] = f"白目失禮的發言讓{ceo['name']}相當不悅"
            elif not picked_good_ai and not picked_trap_ai:
                # 玩家用心自行輸入（[4]）拿到了 AI 嚴格評審的 9 分高評價時，突破小模型「吝嗇給滿分 10」偏誤，獎勵滿分 +10！
                if evaluation["affection_delta"] == 9 and evaluation["trust_delta"] >= 6:
                    evaluation["affection_delta"] = 10
            evaluation["affection_delta"] = max(-15, min(10, evaluation["affection_delta"]))
            evaluation["trust_delta"] = max(-15, min(10, evaluation["trust_delta"]))

            old_aff = stats["affection"]
            old_tru = stats["trust"]
            new_aff = old_aff + evaluation["affection_delta"]
            new_tru = old_tru + evaluation["trust_delta"]

            stats["affection"] = new_aff
            stats["trust"] = new_tru
            total_aff_gain += evaluation["affection_delta"]
            total_tru_gain += evaluation["trust_delta"]
            round_aff_deltas.append(evaluation["affection_delta"])
            round_tru_deltas.append(evaluation["trust_delta"])
            completed_rounds += 1
            self.state.turn += 1
            stage_after = self.state.get_relationship_stage(cid)
            last_inner_thought = evaluation["inner_thought"]

            if (
                evaluation["affection_delta"] < 0 or evaluation["trust_delta"] < 0
            ) and evaluation["penalty_reason"]:
                if evaluation["penalty_reason"] not in scene_penalty_reasons:
                    scene_penalty_reasons.append(evaluation["penalty_reason"])

            jealousy_notices: List[str] = []

            # 第 1 輪完成時，記錄互動次數、場景防重複摘要、里程碑與醋意檢查（同一場景只計一次）
            if round_idx == 1:
                stats["interactions"] += 1
                if playing_milestone:
                    if playing_milestone not in stats.setdefault("triggered_milestones", []):
                        stats["triggered_milestones"].append(playing_milestone)
                    ev_title = self.compendium.unlock_event(f"M_{cid}_{playing_milestone}")
                    if ev_title and ev_title not in scene_unlocked_compendium:
                        scene_unlocked_compendium.append(ev_title)

                scene_brief = re.sub(r"\s+", " ", scenario_text).strip()
                if len(scene_brief) > 55:
                    scene_brief = scene_brief[:55] + "..."
                scene_record = f"[{ceo['name']}｜{mode_label}] {scene_brief}"
                self.state.used_scenes.append(scene_record)
                stats.setdefault("past_scenes", []).append(scene_brief)

                jealousy_notices = self._apply_jealousy_penalties(active_cid=cid)
                for j_msg in jealousy_notices:
                    if j_msg not in scene_jealousy_notices:
                        scene_jealousy_notices.append(j_msg)

            if (
                old_aff < 0
                or old_tru < 0
                or new_aff < 0
                or new_tru < 0
                or scene_start_aff < 0
                or scene_start_tru < 0
            ):
                stats["ever_below_zero"] = True

            # 檢查特殊狀況圖鑑解鎖（S02~S05, S07），收集至結尾一起顯示
            # 注意：S05 使用 ever_below_zero 追蹤，避免跨多輪經過 0（如 -6 -> 0 -> +4）時漏判！
            for s_code, cond in (
                ("S07", evaluation["affection_delta"] >= 10),
                ("S04", new_aff < 0 or new_tru < 0),
                ("S05", bool(stats.get("ever_below_zero")) and new_aff > 0 and new_tru > 0),
                (
                    "S02",
                    sum(1 for c in self.character_order if self.state.characters[c]["affection"] >= 75) >= 2,
                ),
                (
                    "S03",
                    sum(1 for c in self.character_order if self.state.characters[c]["affection"] >= 50) >= 3,
                ),
            ):
                if cond:
                    t = self.compendium.unlock_event(s_code)
                    if t and t not in scene_unlocked_compendium:
                        scene_unlocked_compendium.append(t)

            # 更新觀察筆記（收集至結尾一起顯示）
            unlocked_fields = self._update_discovered_dossier(cid, evaluation)
            for uf in unlocked_fields:
                if uf not in scene_unlocked_fields:
                    scene_unlocked_fields.append(uf)

            # 4. 執行【任務 3：總裁回應生成 ＋ 自我反思潤飾（Step 3a → Step 3b，連貫延續或收尾）】
            _draft_resp, final_response = self.task3_generate_and_calibrate_response(
                ceo=ceo,
                stage=stage_after,
                scenario_text=scene_transcript,
                player_input=player_input,
                evaluation=evaluation,
                new_affection=new_aff,
                new_trust=new_tru,
                round_idx=round_idx,
                total_rounds=total_rounds,
            )

            # 對話進行中只純粹印出劇情回應，不打斷閱讀沉浸感！
            print("\n" + "─" * 66)
            print(final_response)
            print("─" * 66)

            # 累積本場景對話脈絡，供下一輪連貫延續！
            scene_transcript += (
                f"\n\n[第 {round_idx} 輪・{p_name}] {player_input}\n"
                f"[第 {round_idx} 輪・{ceo['name']}] {final_response}"
            )
            last_ceo_response = final_response

            # 寫入本輪紀錄至 state.log 並自動存檔
            penalty_line = (
                f"[小提醒] {evaluation['penalty_reason']}\n"
                if (evaluation["affection_delta"] < 0 or evaluation["trust_delta"] < 0)
                else ""
            )
            jealousy_line = (
                "\n".join(jealousy_notices) + "\n" if jealousy_notices else ""
            )
            opening_block = f"[情境與開場]\n{scenario_text}\n\n" if round_idx == 1 else ""
            turn_log = (
                f"--------------------------------------------------\n"
                f"【第 {self.state.turn} 回合（場景對話 {round_idx}/{total_rounds}）｜對象：{ceo['name']}（{ceo['company']}）｜互動：{mode_label}】\n"
                f"{opening_block}"
                f"[{p_name}的回應與行動]\n{player_input}\n\n"
                f"[{ceo['name']}內心潛台詞]\n{evaluation['inner_thought']}\n\n"
                f"[{ceo['name']}的回應]\n{final_response}\n\n"
                f"{penalty_line}"
                f"[數值紀錄] 好感度：{old_aff} -> {new_aff}（{evaluation['affection_delta']:+d}），"
                f"信任度：{old_tru} -> {new_tru}（{evaluation['trust_delta']:+d}）\n"
                f"{jealousy_line}"
            )
            self.state.append_log(turn_log)
            self.state.save()

            # 5. 若中途跌破 -30 黑名單底線，立即印出結算並中止對話（若三人皆封鎖則進 Bad Ending）
            all_blocked = self._check_blacklist_and_bad_ending(cid)
            if all_blocked:
                _print_scene_summary()
                return True
            if stats.get("blacklisted", False):
                _print_scene_summary()
                return False

            # 6. 若中途已達通關條件（affection >= 100 且 trust >= 80），先印出本場結算再進入告白結局
            if new_aff >= self.target_affection and new_tru >= self.target_trust:
                _print_scene_summary()
                self._handle_game_clear(ceo)
                return True

        # 3 輪連貫對話全部完成後，一次印出完整的內心潛台詞、累計數值變化、觀察筆記與圖鑑通知！
        _print_scene_summary()
        return False

    def _handle_game_clear(self, ceo: Dict[str, Any]) -> None:
        """觸發專屬告白結局，並執行任務 4（Step 4a 初稿回顧 → Step 4b 事實校準）輸出檔案。"""
        assert self.state is not None
        cid = ceo["id"]
        stats = self.state.characters[cid]

        # 判定具體結局編號（純愛路線 vs. 多方競爭抉擇路線 vs. 隱藏三方修羅場傳說）
        others_75 = [
            self.characters[oc]["name"]
            for oc in self.character_order
            if oc != cid and self.state.characters[oc]["affection"] >= 75
        ]
        all_three_75 = all(
            self.state.characters[oc]["affection"] >= 75 for oc in self.character_order
        )
        end_map = {
            ("gu_chen", False): ("E01", "恆溫之外的唯一例外"),
            ("gu_chen", True): ("E02", "暗流裡的堅定牽手"),
            ("shen_muli", False): ("E03", "長夜盡頭的避風港"),
            ("shen_muli", True): ("E04", "風雨過後的唯一歸屬"),
            ("lu_jinghe", False): ("E05", "策展人私藏的心動終章"),
            ("lu_jinghe", True): ("E06", "棋逢對手的獨家偏愛"),
        }
        ending_id, ending_subtitle = end_map.get(
            (cid, bool(others_75)), ("E01", "專屬深情結局")
        )
        self.compendium.unlock_ending(ending_id)
        if all_three_75:
            self.compendium.unlock_ending("E07")

        print("\n" + "★" * 66)
        print(
            f"   🎉 恭喜達成通關條件！【{ceo['name']}】好感度 >= {self.target_affection} 且 信任度 >= {self.target_trust}！"
        )
        print(f"   📖 解鎖結局 [{ending_id}]：{ceo['name']} —【{ending_subtitle}】")
        if all_three_75:
            print("   👑 同步解鎖隱藏傳說成就 [E07]：【萬眾矚目的三方修羅場】！")
        print("★" * 66)

        confession_scene = self._generate_confession_ending(ceo=ceo, stats=stats)
        print("\n" + "═" * 66)
        print(f"  ✦ [{ending_id}] {ceo['name']}・{ending_subtitle} ✦")
        print("═" * 66)
        print(confession_scene)
        print("═" * 66)

        ending_log = (
            "##################################################\n"
            f"# [{ending_id}] {ceo['name']}結局：{ending_subtitle}\n"
            "##################################################\n\n"
            f"{confession_scene}\n\n"
            f"【通關達成】總回合數：{self.state.turn}｜"
            f"{ceo['name']}最終好感度：{stats['affection']}/{self.target_affection}｜"
            f"最終信任度：{stats['trust']}/{self.target_trust}"
        )
        self.state.ended = True
        self.state.cleared_ceo = cid
        self.state.append_log(ending_log)
        saved_state_path = self.state.save()

        print(
            "\n[系統] 正在撰寫並進行事實查核你的專屬通關回顧"
            "（任務 4：Step 4a 初稿回顧 → Step 4b 比對 state.log 事實校準）..."
        )
        review_text, review_path = self.task4_generate_and_verify_review(ceo=ceo)

        print("\n" + review_text)
        print("=" * 66)
        print(f"💾 最終進度已自動儲存至：{saved_state_path}")
        print(f"📜 通關專屬回顧已輸出至：{review_path}")
        print("=" * 66)

    def run(self) -> None:
        """執行主遊戲迴圈（支援遊戲中隨時返回標題選單切換或刪除存檔）。"""
        while True:
            if not self.select_or_create_save():
                return

            assert self.state is not None
            p_name = self.state.player["name"]
            back_to_title = False

            while not back_to_title:
                print(
                    f"\n================ 主選單（主角：{p_name}｜第 {self.state.turn} 回合｜存檔 save_{self.state.save_id}） ================"
                )
                print("  1. 觀看顧問與總裁檔案（含★好感筆記、觀察紀錄與目前好感／信任度）")
                print("  2. 選擇一位總裁進行「互動／約會／職場危機處理」")
                print("  3. 儲存並離開遊戲")
                print("  4. 📖 查看結局樹狀圖 ＆ 特殊事件圖鑑")
                print("  5. 存檔管理／刪除目前存檔／返回標題畫面")
                print("=" * 80)

                action = input("請選擇行動 (1/2/3/4/5)：").strip()
                if action == "1":
                    self.show_character_profiles()
                elif action == "2":
                    try:
                        finished = self.interact_with_ceo()
                        if finished:
                            print("\n🎊 本路線結局已達成並永久收錄至圖鑑！ 🎊")
                            print("  [1] ⏪ 回溯至結局前一步（保留圖鑑紀錄，留在同一存檔繼續破其他結局！）")
                            print("  [2] 🏠 保留目前結局狀態，返回標題畫面")
                            print("  [3] 🚪 結束並離開程式")
                            end_act = input("請選擇 (1/2/3，預設 1)：").strip() or "1"
                            if end_act == "1":
                                self._rewind_state_before_ending(self.state)
                                continue
                            elif end_act == "2":
                                self.state = None
                                back_to_title = True
                            else:
                                return
                    except Exception as exc:
                        print(f"\n[錯誤] 回合執行時發生異常：{exc}")
                        print("[提示] 系統已保留您先前的存檔狀態，您可以稍後再試。")
                elif action == "3":
                    saved_path = self.state.save()
                    print(f"\n[系統] 遊戲進度已儲存至：{saved_path}")
                    print("期待你再次回到頂尖商界，下次見！")
                    return
                elif action == "4":
                    self.compendium.display(player_name=p_name)
                elif action == "5":
                    print(
                        f"\n  [1] 📑 複製目前進度為「新分歧存檔」（保留目前 save_{self.state.save_id}.json 繼續玩，另存一份備份點！）"
                    )
                    print(
                        f"  [2] 🗑️ 刪除目前這個存檔（save_{self.state.save_id}.json）並返回標題畫面"
                    )
                    print("  [3] 💾 儲存目前進度並返回標題畫面（可切換／管理其他存檔）")
                    if self.state.ended:
                        print("  [4] ⏪ 對目前存檔執行「結局回溯」（退回結局前一步繼續攻略！）")
                    print("  [0] 取消，繼續目前遊戲")
                    sub_act = input("請選擇：").strip()
                    if sub_act == "1":
                        self.state.save()
                        cloned_path = self._clone_state_to_new_slot(
                            self.state, auto_rewind_if_ended=False
                        )
                        print(
                            f"[系統] 📑 分歧備份建立成功：{cloned_path.name}！（你目前仍在 save_{self.state.save_id}.json 繼續遊玩）"
                        )
                    elif sub_act == "2":
                        confirm = (
                            input(f"⚠️ 確定要刪除目前存檔 save_{self.state.save_id}.json 嗎？(y/n)：")
                            .strip()
                            .lower()
                        )
                        if confirm == "y":
                            cur_path = self.state.save_path
                            cur_id = self.state.save_id
                            cur_path.unlink(missing_ok=True)
                            rev_path = self.output_dir / f"review_save_{cur_id}.txt"
                            if rev_path.exists():
                                del_rev = (
                                    input(f"是否一併刪除通關回顧檔 {rev_path.name}？(y/n，預設 n)：")
                                    .strip()
                                    .lower()
                                )
                                if del_rev == "y":
                                    rev_path.unlink(missing_ok=True)
                            print(f"[系統] 已刪除 save_{cur_id}.json，返回標題畫面。")
                            self.state = None
                            back_to_title = True
                    elif sub_act == "3":
                        self.state.save()
                        print("[系統] 已儲存目前進度，返回標題畫面。")
                        self.state = None
                        back_to_title = True
                    elif sub_act == "4" and self.state.ended:
                        self._rewind_state_before_ending(self.state)
                else:
                    print("[提示] 無效的選項，請輸入 1~5。")


def main() -> None:
    try:
        config_path = BASE_DIR / "config.json"
        config = load_config(config_path)
        gpt_client = GPTClient(model_name=config.get("model_name", "gpt-5-nano"))
        game = CEORomanceGame(config=config, gpt=gpt_client)
        game.run()
    except KeyboardInterrupt:
        print("\n\n[系統] 偵測到中斷指令（Ctrl+C），已安全離開遊戲。")
    except Exception as exc:
        print(f"\n[嚴重錯誤] 程式無法啟動或執行中斷：{exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
