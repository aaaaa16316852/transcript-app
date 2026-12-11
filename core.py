"""core.py — 與 Streamlit 無關的核心邏輯（文字處理、提示詞、Gemini 呼叫、用量資料庫、報告輸出）"""
from __future__ import annotations

import io
import json
import math
import os
import random
import re
import sqlite3
import time
import unicodedata
from contextlib import closing
from datetime import datetime, timedelta, timezone
from html import escape
from urllib.parse import quote

import pandas as pd
import pdfplumber
from google import genai
from google.genai import types

TZ = timezone(timedelta(hours=8))  # 台灣時間（無日光節約）
DEFAULT_MODEL = "gemini-3.8-flash"
MAX_VISION_PAGES = 12
DB_PATH = os.environ.get("USAGE_DB", "usage.db")


def now() -> datetime:
    return datetime.now(TZ)


# ==========================================
# 1. 文字處理
# ==========================================
# NFKC 轉不掉的部首補充區字元（地政網站的「民國」用的是 U+2EA0）
_RADICAL_FIX = str.maketrans({"\u2ea0": "民"})


def _norm(t: str) -> str:
    return unicodedata.normalize("NFKC", t).translate(_RADICAL_FIX)


_SPACES = re.compile(r"[ \t\u3000]{2,}")
# 台灣身分證：1 英文 + 1/2 + 8 碼數字；只留前四碼，其餘遮蔽
_ID = re.compile(r"(?<![A-Za-z0-9])([A-Z][12]\d{2})\d{6}(?![0-9])")
VISION_KEYWORDS = ("所有權部", "登記名義人", "權利範圍", "住址", "使用分區", "他項權利部")


def clean_text(t: str) -> str:
    """保留所有非空白行（不再丟棄短行，避免漏掉單獨成行的持分如 1/3），僅壓縮多餘空白。"""
    lines = []
    for line in _norm(t).splitlines():
        line = _SPACES.sub("  ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def mask_ids(t: str) -> str:
    return _ID.sub(r"\1******", t)


def decode_text(b: bytes) -> str:
    for enc in ("utf-8-sig", "big5", "cp950"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode("utf-8", errors="ignore")


_WATERMARK_SIZE = 30  # 正文約 9–12pt；浮水印字級遠大於此（實測 71.7pt）


def _needs_vision(text: str) -> bool:
    """文字層過少（掃描檔），或所有權部的「住址」標籤後沒有內容（地政網站把住址渲染成逐字小圖）。
    他項權利部的住址是抵押權人（銀行、農會）的，不影響外勤拜訪，所以不送圖。"""
    if len(text.strip()) < 30:
        return True
    if "他項權利部" in text:
        return False
    return any(re.search(r"住址\s*$", ln) for ln in text.splitlines())


def extract_pdf(data: bytes, precise: bool = False):
    """回傳 (每頁文字, 需視覺辨識的頁索引)。
    會先濾掉大字級浮水印，並做 NFKC 正規化。precise=True 使用版面模式，較慢但保留欄位對齊。"""
    pages_text, need_vision = [], []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for i, page in enumerate(pdf.pages):
            page = page.filter(lambda o: o.get("object_type") != "char" or o.get("size", 0) < _WATERMARK_SIZE)
            t = _norm(page.extract_text(layout=precise) or "")
            blank = len(t.strip()) < 30 and not page.images  # 幾乎空白、也沒有圖：不是掃描檔，不必送圖
            if not blank and _needs_vision(t):
                need_vision.append(i)
            pages_text.append(t)
    return pages_text, need_vision


def build_doc_text(name: str, pages_text: list[str]) -> str:
    body = "\n".join(
        f"[第{i + 1}頁]\n{clean_text(t)}" for i, t in enumerate(pages_text) if t.strip()
    )
    return f"---【檔案：{name}（共 {len(pages_text)} 頁）】---\n{body}"


def _img_part(im, fmt: str):
    buf = io.BytesIO()
    if fmt == "PNG":
        im.save(buf, "PNG")
        return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")
    im.save(buf, "JPEG", quality=80)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def _render(data: bytes, idx: int, dpi: int):
    """直接用 pypdfium2 轉圖（避開 pdfplumber to_image 的版本相容問題），回傳 PIL RGB 圖。"""
    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as e:  # noqa: BLE001
        import pdfplumber as _pp

        raise RuntimeError(
            f"{e}｜pypdfium2 {getattr(pdfium, '__version__', '?')}／pdfplumber {_pp.__version__}／檔案 {len(data):,} 位元組"
        ) from e
    try:
        return pdf[idx].render(scale=dpi / 72).to_pil().convert("RGB")
    finally:
        pdf.close()


_OWNER_LABEL = re.compile(
    r"所有權人姓名[ \t]*(\S+)[^\n]*\n[ \t]*統一編號[ \t]*([A-Za-z][0-9A-Za-z*]{3})"
)


def _owner_labels(page_text: str) -> list[str]:
    """依序列出該頁所有權人（姓名＋身分證前四碼），用來標註每張住址截圖屬於誰。"""
    return [f"{m.group(1)}（{m.group(2).upper()}）" for m in _OWNER_LABEL.finditer(page_text)]


def _stitch_strip(page, g: dict, scale: int = 8):
    """不經 pdfium：把嵌在 PDF 裡的逐字小圖（含透明度遮罩）直接解碼，依 x 座標由左到右拼成一列。
    任何一張解不出來就丟出例外，由呼叫端改走轉圖流程。"""
    from PIL import Image

    items = [im for im in page.images if im["top"] >= g["top"] - 1 and im["bottom"] <= g["bottom"] + 1]
    items.sort(key=lambda x: x["x0"])
    if not items:
        raise ValueError("no images")
    tiles = []
    for im in items:
        st_ = im["stream"]
        w, h = int(st_.attrs["Width"]), int(st_.attrs["Height"])
        data = st_.get_data()
        n = len(data) // (w * h)
        if n not in (1, 3) or st_.attrs.get("BitsPerComponent", 8) != 8:
            raise ValueError("unsupported image")
        rgb = Image.frombytes("L" if n == 1 else "RGB", (w, h), data).convert("RGB")
        sm = st_.attrs.get("SMask")
        if sm is not None:
            sm = sm.resolve() if hasattr(sm, "resolve") else sm
            a = sm.get_data()
            if len(a) != w * h:
                raise ValueError("unsupported mask")
            bg = Image.new("RGB", (w, h), "white")
            rgb = Image.composite(rgb, bg, Image.frombytes("L", (w, h), a))
        tiles.append(rgb)
    H = max(t.height for t in tiles)
    out = Image.new("RGB", (sum(t.width for t in tiles), H), "white")
    x = 0
    for t in tiles:
        out.paste(t, (x, 0))
        x += t.width
    out = out.resize((out.width * scale, out.height * scale), Image.LANCZOS)
    pad = Image.new("RGB", (out.width + 40, out.height + 40), "white")
    pad.paste(out, (20, 20))
    return pad


def _strips(page, gap: float = 8.0) -> list[dict]:
    """地政網站把住址逐字渲染成小圖：依垂直位置把頁面上的圖片分群，每群就是一列欄位。"""
    groups: list[dict] = []
    for im in sorted(page.images, key=lambda x: x["top"]):
        if groups and im["top"] - groups[-1]["bottom"] < gap:
            g = groups[-1]
            g["x0"], g["x1"] = min(g["x0"], im["x0"]), max(g["x1"], im["x1"])
            g["bottom"] = max(g["bottom"], im["bottom"])
        else:
            groups.append(dict(x0=im["x0"], x1=im["x1"], top=im["top"], bottom=im["bottom"]))
    return groups


def collect_images(docs: list[dict], deep: bool) -> list:
    """掃描頁送整頁；住址讀不到的頁面只送住址那一條（高解析度、省 token）。
    deep=True 時，含關鍵字的頁面也送整頁供視覺核對。每張圖前附一段說明文字。"""
    parts: list = []
    n_img = 0
    for d in docs:
        if d["kind"] != "pdf":
            continue
        need = set(d["scanned"])
        full = {i for i in need if len(d["pages_text"][i].strip()) < 30}
        if deep:
            full |= {i for i, t in enumerate(d["pages_text"]) if any(k in t for k in VISION_KEYWORDS)}
        crop = need - full
        if not (full or crop):
            continue
        with pdfplumber.open(io.BytesIO(d["bytes"])) as pdf:
            for i in sorted(full | crop):
                if n_img >= MAX_VISION_PAGES:
                    return parts
                page = pdf.pages[i]
                if i in crop:
                    groups = _strips(page)[:6]
                    owners = _owner_labels(d["pages_text"][i])
                    if owners and len(owners) != len(groups):
                        owners = []  # 數量對不上就不標，避免標錯人
                    if groups:
                        scale = 300 / 72
                        big = None  # 需要時才轉圖（拼圖失敗的備援）
                        for k, g in enumerate(groups, 1):
                            try:
                                strip_img = _stitch_strip(page, g)
                            except Exception:  # noqa: BLE001
                                if big is None:
                                    big = _render(d["bytes"], i, 300)
                                box = (
                                    max(0, (g["x0"] - 4) * scale), max(0, (g["top"] - 3) * scale),
                                    min(big.width, (g["x1"] + 4) * scale), min(big.height, (g["bottom"] + 3) * scale),
                                )
                                strip_img = big.crop(tuple(int(v) for v in box))
                            who = f"｜所有權人：{owners[k - 1]}" if owners else ""
                            label = f"【住址截圖｜{d['name']} 第{i + 1}頁" + (f" 第{k}列" if len(groups) > 1 else "") + who + "】"
                            parts.append(types.Part.from_text(text=label))
                            parts.append(_img_part(strip_img, "PNG"))
                            n_img += 1
                        continue
                parts.append(types.Part.from_text(text=f"【整頁截圖｜{d['name']} 第{i + 1}頁】"))
                parts.append(_img_part(_render(d["bytes"], i, 130), "JPEG"))
                n_img += 1
    return parts


# ==========================================
# 2. 提示詞與模組定義
# ==========================================
SYSTEM_PROMPT = (
    "你是台灣地政與不動產權利分析專家，負責解讀地政電子謄本。\n"
    "守則：\n"
    "1. 只能依據使用者提供的謄本資料（文字與附圖）作答；資料沒有的寫「謄本未載」，嚴禁推測或編造。\n"
    "2. 地號、面積、持分、金額、日期須逐字核對原文，不得四捨五入或改寫。\n"
    "3. 引用事項時註明來源頁碼或登記次序（例如：第2頁、登記次序0003）。\n"
    "4. 使用繁體中文，直接輸出結果，不要開場白、結尾客套或重複題目。\n"
    "5. 若附有圖片（整頁或住址截圖，圖前有文字標明來源檔案、頁碼，有時還標明所有權人），文字層缺漏的欄位（如住址）以圖片為準；"
    "圖中看不清楚的字請寫「（辨識不清）」，嚴禁猜測或補字。\n"
    "6. 住址截圖就是該檔案、該頁所有權人的住址，要逐字抄寫：地政機關會用「*」遮蔽門牌號碼，"
    "「*」原樣保留，不算看不清楚，也不能因此寫「謄本未載」；縣市名稱沿用圖上寫法（如「台南縣永康市」），不要自行改成現行行政區。\n"
    "7. 只要該所有權人有對應的住址截圖，address 欄就不得是「謄本未載」；只有完全沒有圖、文字層也沒有住址時才可寫「謄本未載」。"
)

_ROUTE_PROMPT = """任務：整理外勤拜訪名單。
只輸出一個 JSON 陣列（不要 Markdown、不要任何說明文字）。每個元素代表「一位所有權人 × 一筆標的（地號或建號）」，欄位固定如下：
- station：拜訪站別與區域，例如「第1站｜善化區文正里」；請依行政區、里鄰把相近地址排在一起，方便順路拜訪
- owner：所有權人稱謂（姓氏加「先生／女士」；公司、法人、機關保留全名）
- id_prefix：身分證字號前四碼（僅前四碼，其餘不得出現）
- address：所有權人的住址。以「住址截圖」為準（圖前標籤會註明所有權人），逐字照抄，門牌被遮蔽的「*」原樣保留（例：台南縣永康市埔園里38鄰龍國街***）；沒有截圖時才讀文字層；兩者皆無才填「謄本未載」，嚴禁自行補全或猜測
- land_no：地號或建號
- area：面積（含單位）
- share：權利範圍（持分，如 1/3）
- reason：登記原因與登記日期
- note：備註與拜訪建議（如共有人關係、抵押、限制登記；無則空字串）
所有欄位皆為字串。"""

_RISK_PROMPT = """任務：風險紅綠燈評估。
先給一行「總評」（🔴高風險／🟡需留意／🟢單純 + 一句理由），再用 Markdown 表格逐項列出：
| 項目 | 燈號 | 依據（頁碼／登記次序） | 建議處理 |
必查項目：共有（產權僵局）、抵押權（權利人、設定金額、債務人、存續期間）、查封／假扣押／假處分／預告登記等限制登記、地上權／典權／租賃等他項權利、使用分區與地目限制。
沒有的項目也要列出，燈號標 🟢 並註明「謄本未載」。"""

_INHERIT_PROMPT = """任務：繼承與關鍵權利人分析。
1. 共有人結構表：| 權利人（稱謂） | 持分 | 持分占比 | 取得原因 | 是否可能未辦繼承 |
   「是否可能未辦繼承」僅依謄本是否標註已歿或登記原因為繼承判斷；無法確定者寫「需戶籍資料確認」。
2. 關鍵權利人：持分最大者是誰、哪些組合可超過二分之一或三分之二持分，並說明對處分、出售或整合開發的影響。
3. 整合策略：建議的接洽順序與談判重點，各一至兩句。"""

_TAX_PROMPT = """任務：依指定分區（__ZONING__）整理稅費評估。
1. 先列適用稅目（如土地增值稅、房地合一稅、契稅、印花稅，以及地價稅／房屋稅等持有稅負），各以一句說明適用與否及原因。
2. 逐稅目給出「計算公式」與稅率級距（以現行法規為準）。
3. 謄本無法提供的數值（公告現值、取得成本、預計售價、持有年限等）列為「需補充」，不得自行假設數字；資料齊全才給試算結果。
4. 特別提示該分區常見的免稅、減免或限制（例如農地承受資格、農業使用證明）。
結尾加一行：「以上為概算，實際稅額以稽徵機關核定為準。」"""

_TIMELINE_PROMPT = """任務：歷史時間軸與持分脈絡。
以 Markdown 表格由舊到新列出：| 日期 | 登記次序 | 登記原因 | 權利人變動（前→後） | 持分變化 | 備註 |
表格後以 3–5 點條列：目前分區／地目狀態、關鍵移轉節點、最近一次移轉現值或原規定地價（作為增值基期）、持分是否有分割或合併。"""

# 顯示順序即此處順序
MODULES: dict[str, dict] = {
    "route": dict(label="📍 外勤拜訪路徑", prompt=_ROUTE_PROMPT, max_tokens=8192, json=True),
    "risk": dict(label="🚦 風險紅綠燈", prompt=_RISK_PROMPT, max_tokens=3000, json=False),
    "inherit": dict(label="👪 繼承與共有人", prompt=_INHERIT_PROMPT, max_tokens=3000, json=False),
    "tax": dict(label="💰 稅費試算", prompt=_TAX_PROMPT, max_tokens=3000, json=False),
    "timeline": dict(label="🕰️ 歷史時間軸", prompt=_TIMELINE_PROMPT, max_tokens=4000, json=False),
}


def build_prompt(key: str, category: str, zoning: str, text: str) -> str:
    head = f"【標的類型】{category}\n【指定使用分區與地目】{zoning}\n\n"
    body = MODULES[key]["prompt"].replace("__ZONING__", zoning)
    data = f"\n\n【謄本資料】\n{text}" if text else "\n\n（無文字資料，請依附圖頁面辨識內容）"
    return head + body + data


# ==========================================
# 3. Gemini 呼叫（含重試；不碰任何 Streamlit 物件，可安全在執行緒中執行）
# ==========================================
_RETRYABLE = re.compile(r"429|500|503|504|RESOURCE_EXHAUSTED|UNAVAILABLE|overloaded|timed? ?out", re.I)


def make_client(api_key: str):
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=120_000))


# ---- 進度（由工作執行緒寫入、主執行緒讀取；不碰任何 Streamlit 物件）----
def new_progress() -> dict:
    return dict(stage="queued", text="", note="", model="", t0=time.time())


def _set(prog, **kw) -> None:
    if prog is not None:
        prog.update(kw)


def progress_view(p: dict) -> tuple[float, str]:
    """回傳 (0~1 進度, 顯示文字)。生成中的進度以漸近曲線估算，僅供「有在動」的視覺回饋。"""
    el = time.time() - p["t0"]
    n = len(p["text"])
    st_ = p["stage"]
    if st_ == "done":
        return 1.0, f"✅ 完成 · {el:.1f} 秒"
    if st_ == "failed":
        return 1.0, f"❌ 失敗 · {el:.0f} 秒"
    if st_ == "retry":
        return 0.25, f"🔁 {p['note']}（已等 {el:.0f} 秒）"
    if st_ == "generating":
        frac = 0.3 + 0.6 * (1 - math.exp(-n / 1200))
        return frac, f"✍️ 生成中 · 已收到 {n:,} 字 · {el:.0f} 秒"
    if st_ == "waiting":
        hint = "（Google 尖峰時段較慢，仍在等待…）" if el > 20 else ""
        return 0.2 + 0.1 * min(1.0, el / 20), f"📤 已送出，等待模型回應 · {el:.0f} 秒{hint}"
    return 0.05, f"⏳ 準備中 · {el:.0f} 秒"


def _generate_one(client, model: str, contents, key: str, prog, t0: float, max_retries: int = 3, log=None) -> dict:
    log = log if log is not None else []
    spec = MODULES[key]
    cfg = dict(system_instruction=SYSTEM_PROMPT, temperature=0.1, max_output_tokens=spec["max_tokens"])
    if spec["json"]:
        cfg["response_mime_type"] = "application/json"

    thinking_off, attempt, delay = True, 0, 2.0  # 關閉思考以求速度；模型不支援時自動退回
    while True:
        kwargs = dict(cfg)
        if thinking_off:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        buf, usage, finish = "", None, None
        ta = time.time()
        _set(prog, stage="waiting", model=model, text="")
        try:
            stream = client.models.generate_content_stream(
                model=model, contents=contents, config=types.GenerateContentConfig(**kwargs)
            )
            for chunk in stream:
                piece = getattr(chunk, "text", None)
                if piece:
                    buf += piece
                    _set(prog, stage="generating", text=buf, note="")
                if getattr(chunk, "usage_metadata", None):
                    usage = chunk.usage_metadata
                try:
                    finish = chunk.candidates[0].finish_reason or finish
                except Exception:  # noqa: BLE001
                    pass
            log.append(dict(model=model, secs=time.time() - ta, outcome="成功"))
            break
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            log.append(dict(model=model, secs=time.time() - ta, outcome=msg.replace("\n", " ")[:90]))
            if thinking_off and re.search(r"thinking|budget", msg, re.I):
                thinking_off = False
                continue
            if attempt < max_retries and _RETRYABLE.search(msg):
                attempt += 1
                wait = delay * (1 + random.random() * 0.25)
                _set(prog, stage="retry", note=f"{model} 忙碌，{wait:.0f} 秒後第 {attempt} 次重試")
                time.sleep(wait)
                delay *= 2
                continue
            raise

    p_tok = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
    o_tok = (
        (getattr(usage, "candidates_token_count", 0) or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
        if usage
        else 0
    )
    out = dict(
        text=buf, p=p_tok, o=o_tok, secs=time.time() - t0,
        truncated="MAX_TOKENS" in str(finish), df=None, model=model,
    )
    if key == "route":
        try:
            out["df"] = parse_route(buf)
        except Exception:  # noqa: BLE001
            pass
    _set(prog, stage="done", text=buf)
    return out


def generate(client, model: str, contents, key: str, prog=None, fallbacks=()) -> dict:
    """主要模型重試仍失敗（忙碌／找不到）時，依序改用備用模型。"""
    models = [model] + [m for m in fallbacks if m and m != model]
    t0 = time.time()
    log: list = []
    _set(prog, log=log)
    switch = re.compile(r"404|NOT_FOUND|" + _RETRYABLE.pattern, re.I)
    for i, m in enumerate(models):
        try:
            res = _generate_one(client, m, contents, key, prog, t0, 1 if i < len(models) - 1 else 3, log)
            res["log"] = log
            return res
        except Exception as e:  # noqa: BLE001
            if i < len(models) - 1 and switch.search(str(e)):
                _set(prog, stage="retry", note=f"{m} 無法使用，改用備用模型 {models[i + 1]}")
                continue
            _set(prog, stage="failed")
            raise


def run_module(client, model, key, category, zoning, text, images, prog=None, fallbacks=()) -> dict:
    prompt = build_prompt(key, category, zoning, text)
    contents = [*images, prompt] if images else prompt
    res = generate(client, model, contents, key, prog, fallbacks)
    if key == "route" and res.get("df") is not None:
        res["df"] = plan_stations(apply_owner_titles(res["df"], text))
    return res


def partial_route_df(text: str):
    """串流中途的拜訪表預覽：輸出未完成時保留已完整的物件。"""
    try:
        df = parse_route(text)
        return df if len(df) else None
    except Exception:  # noqa: BLE001
        return None


# ==========================================
# 4. 拜訪路徑：解析 JSON、產生 Google Maps 連結
# ==========================================
ROUTE_FIELDS = [
    ("station", "拜訪站別"),
    ("owner", "所有權人"),
    ("address", "戶籍/通訊地址"),
    ("land_no", "地號/建號"),
    ("area", "面積"),
    ("share", "持分"),
    ("reason", "登記原因"),
    ("id_prefix", "身分證前四碼"),
    ("note", "備註與建議"),
]


def parse_route(text: str) -> pd.DataFrame:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.M).strip()
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        # 輸出被截斷時，保留最後一個完整物件
        end = t.rfind("}")
        if not t.startswith("[") or end < 0:
            raise
        data = json.loads(t[: end + 1] + "]")
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [])
    rows = [
        {k: str(r.get(k) or "").strip() for k, _ in ROUTE_FIELDS}
        for r in data
        if isinstance(r, dict)
    ]
    return pd.DataFrame(rows, columns=[k for k, _ in ROUTE_FIELDS])


# ---- 所有權人稱謂：由程式依身分證第二碼判定 ----
_OWNER_RE = re.compile(
    r"所有權人姓名[ \t]*(\S)[^\n]*\n[ \t]*統一編號[ \t]*([A-Za-z][0-9A-Za-z*]{9})"
)


def owner_title(uid: str) -> str:
    """第二碼 1＝先生、2＝女士；其他（外籍、居留證等）＝君。"""
    return {"1": "先生", "2": "女士"}.get(uid[1:2], "君")


def parse_owners(text: str) -> dict[str, set[str]]:
    """從謄本文字取出 {身分證前四碼: {姓氏}}。法人統編（8 碼數字）不會被比對到。"""
    people: dict[str, set[str]] = {}
    for m in _OWNER_RE.finditer(text):
        people.setdefault(m.group(2)[:4].upper(), set()).add(m.group(1))
    return people


def apply_owner_titles(df: pd.DataFrame, text: str) -> pd.DataFrame:
    people = parse_owners(text)
    if not people or df is None or df.empty:
        return df
    df = df.copy()
    for i, r in df.iterrows():
        pre = r["id_prefix"].strip().upper()[:4]
        surnames = people.get(pre)
        if not surnames:
            continue
        first = r["owner"][:1]
        sn = first if first in surnames else (next(iter(surnames)) if len(surnames) == 1 else None)
        if sn:
            df.at[i, "owner"] = sn + owner_title(pre)
    return df


def is_navigable(addr: str) -> bool:
    """地址要有完整門牌（含「號」且沒有被 * 遮蔽）才能導航。"""
    a = (addr or "").strip()
    return bool(a) and "未載" not in a and "辨識不清" not in a and not re.search(r"[*＊]", a) and "號" in a


def maps_url(addr: str) -> str | None:
    if not is_navigable(addr):
        return None
    return "https://www.google.com/maps/search/?api=1&query=" + quote(addr.strip())


_AREA_RE = re.compile(r"^(?:[^縣市]{1,3}[縣市])?([^縣市區鄉鎮里村鄰]{1,3}[區鄉鎮市])?([^區鄉鎮里村鄰]{1,5}?[里村])?")
PENDING_STATION = "待查地址｜門牌被遮蔽，無法導航"


def _area_of(addr: str) -> tuple[str, str]:
    a = (addr or "").strip()
    m = _AREA_RE.match(a)
    dist, vil = ((m.group(1) or ""), (m.group(2) or "")) if m else ("", "")
    if re.match(r"(?:台|臺)南縣|高雄縣", a):  # 2010 年縣市合併前的舊地址：鄉鎮市→區、村→里，才會和新地址併成同一站
        dist = re.sub(r"[鄉鎮市]$", "區", dist)
        vil = re.sub(r"村$", "里", vil)
    return dist, vil


def plan_stations(df: pd.DataFrame) -> pd.DataFrame:
    """程式決定站別（不再由模型編）：同區同里排同一站，依區、里排序；
    門牌被遮蔽、無法導航的集中放最後「待查地址」，並附建議。"""
    if df is None or df.empty:
        return df
    df = df.copy()
    keys, stations = [], []
    for _, r in df.iterrows():
        dist, vil = _area_of(r["address"])
        if is_navigable(r["address"]):
            keys.append((0, dist, vil))
            stations.append((f"{dist}{vil}" if vil else f"{dist}（里不明）") if (dist or vil) else "地址區域不明")
        else:
            keys.append((1, dist, vil))
            stations.append(PENDING_STATION)
            where = f"{vil}辦公室" if vil else "當地里辦公室"
            tip = (
                f"門牌被遮蔽。建議：①到{where}或現場向里長、鄰居打聽門牌；"
                "②委託地政士／代書協助查詢；③有正當利害關係者，可向地政事務所申請未遮蔽資料（須符合規定）；④查得後再安排拜訪"
            )
            df.at[_, "note"] = (r["note"] + "；" if r["note"] else "") + tip
    df["_k"] = keys
    order = {}
    for k, st_ in sorted(zip(keys, stations), key=lambda x: x[0]):
        order.setdefault(st_, len(order) + 1)
    df["station"] = [
        st_ if st_ == PENDING_STATION else f"第{order[st_]}站｜{st_}" for st_ in stations
    ]
    df["_o"] = [order[x] for x in stations]
    df = df.sort_values(["_o"], kind="stable").drop(columns=["_k", "_o"]).reset_index(drop=True)
    return df


def route_display_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.rename(columns=dict(ROUTE_FIELDS)).copy()
    out.insert(3, "導航", [maps_url(a) for a in df["address"]])
    return out


def route_markdown(df: pd.DataFrame) -> str:
    heads = [v for _, v in ROUTE_FIELDS]
    lines = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    for _, r in df.iterrows():
        cells = []
        for k, _ in ROUTE_FIELDS:
            v = str(r[k]).replace("|", "／").replace("\n", " ")
            if k == "address" and maps_url(v):
                v = f"[{v}]({maps_url(v)})"
            cells.append(v)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ==========================================
# 5. 用量資料庫（SQLite，逐人記錄）
# ==========================================
def _db():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS usage ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, day TEXT, user TEXT, model TEXT, "
        "module TEXT, prompt_tokens INTEGER, output_tokens INTEGER)"
    )
    return conn


def log_usage(user: str, model: str, module: str, p: int, o: int) -> None:
    n = now()
    with closing(_db()) as conn, conn:
        conn.execute(
            "INSERT INTO usage (ts, day, user, model, module, prompt_tokens, output_tokens) VALUES (?,?,?,?,?,?,?)",
            (n.strftime("%Y-%m-%d %H:%M:%S"), n.strftime("%Y-%m-%d"), user, model, module, p, o),
        )


def usage_summary(user: str) -> tuple[int, int]:
    today = now().strftime("%Y-%m-%d")
    with closing(_db()) as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(CASE WHEN day=? THEN prompt_tokens+output_tokens END),0), "
            "COALESCE(SUM(prompt_tokens+output_tokens),0) FROM usage WHERE user=?",
            (today, user),
        ).fetchone()
    return int(row[0]), int(row[1])


# ==========================================
# 6. 報告輸出（Markdown / 手機版 HTML）
# ==========================================
# ==========================================
# 紙本拜訪表（A4 橫式，可列印後手寫）
# ==========================================
def merge_owner_rows(df: pd.DataFrame) -> pd.DataFrame:
    """同一位所有權人（站別、姓名、身分證前四碼、住址相同）的多筆標的合併成一列，地號等欄位以頓號串接。"""
    keys = ["station", "owner", "id_prefix", "address"]
    rows, index = [], {}
    for _, r in df.iterrows():
        k = tuple(str(r[c]).strip() for c in keys)
        if k not in index:
            index[k] = len(rows)
            rows.append({**{c: str(r[c]).strip() for c in df.columns}, "_n": 1})
            continue
        cur = rows[index[k]]
        if str(r["land_no"]).strip() in cur["land_no"].split("、"):
            # 地號相同＝可能是不同人（身分證只留前四碼），不合併，另開一列
            index[k + (len(rows),)] = len(rows)
            rows.append({**{c: str(r[c]).strip() for c in df.columns}, "_n": 1})
            continue
        for c in ("land_no", "area", "share", "reason"):
            v = str(r[c]).strip()
            if v and v not in cur[c].split("、"):
                cur[c] = f"{cur[c]}、{v}" if cur[c] else v
        cur["_n"] += 1
    return pd.DataFrame(rows)


_PRINT_CSS = """
@page{size:A4 landscape;margin:10mm}
*{box-sizing:border-box}
body{margin:0;font-family:"Noto Sans TC","PingFang TC","Microsoft JhengHei",sans-serif;color:#111;font-size:11px;line-height:1.45}
.bar{padding:8px 0 10px;display:flex;justify-content:space-between;align-items:center;gap:12px}
.bar button{font-size:14px;padding:8px 18px;border:0;border-radius:8px;background:#2563eb;color:#fff;font-weight:700;cursor:pointer}
h1{font-size:17px;margin:0}.sub{color:#555;font-size:11px}
table{width:100%;border-collapse:collapse;table-layout:fixed}
thead{display:table-header-group}
th{background:#e8edf5;border:1px solid #333;padding:5px 4px;font-size:11px;text-align:left}
td{border:1px solid #333;padding:5px 5px;vertical-align:top;overflow-wrap:anywhere}
tr{page-break-inside:avoid;break-inside:avoid}
tr.st{break-after:avoid;page-break-after:avoid}
tr.st td{background:#1e3a8a;color:#fff;font-weight:700;font-size:12px;border-color:#1e3a8a;padding:5px 8px}
td.chk{text-align:center;font-size:16px}
td.note{height:17mm}
.id{white-space:nowrap}.mute{color:#555}.warn{color:#b45309}
@media print{.bar button{display:none}}
"""

_PRINT_COLS = [
    ("", "5mm"), ("所有權人", "21mm"), ("住址", "62mm"), ("地號／建號", "28mm"),
    ("面積(㎡)", "20mm"), ("持分", "22mm"), ("取得方式", "26mm"), ("拜訪日期與現況紀錄", "")
]


def build_print_html(view: dict) -> str | None:
    """把「外勤拜訪路徑」結果做成可列印的 A4 橫式表格，最後一欄留白供手寫。沒有拜訪表時回傳 None。"""
    r = (view.get("results") or {}).get("route")
    if not r or r.get("df") is None or r["df"].empty:
        return None
    df = merge_owner_rows(r["df"])
    head = "".join(
        f'<th style="width:{w}">{escape(t)}</th>' if w else f"<th>{escape(t)}</th>" for t, w in _PRINT_COLS
    )
    body, last = [], None
    for _, x in df.iterrows():
        if x["station"] != last:
            last = x["station"]
            band = escape(last or "（未分站）")
            if last == PENDING_STATION:
                band += (
                    "　建議：①到該里辦公室或現場向里長、鄰居打聽門牌　②委託地政士／代書協助查詢　"
                    "③有正當利害關係者可向地政事務所申請未遮蔽資料（須符合規定）"
                )
            body.append(f'<tr class="st"><td colspan="{len(_PRINT_COLS)}">{band}</td></tr>')
        addr = x["address"] or "謄本未載"
        addr_html = escape(addr) if "未載" not in addr else f'<span class="warn">{escape(addr)}</span>'
        who = escape(x["owner"]) + (f'<div class="id mute">{escape(x["id_prefix"])}</div>' if x["id_prefix"] else "")
        body.append(
            "<tr>"
            '<td class="chk">☐</td>'
            f"<td>{who}</td><td>{addr_html}</td><td>{escape(x['land_no'])}</td>"
            f"<td>{escape(x['area'])}</td><td>{escape(x['share'])}</td><td>{escape(x['reason'])}</td>"
            '<td class="note"></td></tr>'
        )
    return (
        "<!DOCTYPE html><html lang='zh-TW'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>外勤拜訪表</title><style>{_PRINT_CSS}</style></head><body>"
        f"<div class='bar'><div><h1>外勤拜訪表</h1><div class='sub'>{now():%Y-%m-%d} ｜ 共 {len(df)} 位所有權人 ｜ 僅供參考，以地政機關登記為準</div></div>"
        "<button onclick='window.print()'>🖨️ 列印（A4 橫式）</button></div>"
        f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></body></html>"
    )


def build_markdown(view: dict) -> str:
    out = [f"# 謄本智慧解析報告\n\n產生時間：{now():%Y-%m-%d %H:%M}（模型：{view.get('model', '')}）\n"]
    for k in view["keys"]:
        r = view["results"].get(k)
        if not r:
            continue
        out.append(f"\n## {MODULES[k]['label']}\n")
        out.append(route_markdown(r["df"]) if k == "route" and r.get("df") is not None else r["text"])
    return "\n".join(out)


def _md_to_html(text: str) -> str:
    try:
        import markdown

        # 先跳脫，避免謄本內容夾帶的 HTML／script 被直接輸出
        return markdown.markdown(escape(text, quote=False), extensions=["tables"])
    except Exception:  # noqa: BLE001
        return f"<pre>{escape(text)}</pre>"


def _route_cards(df: pd.DataFrame) -> str:
    cards = []
    for _, r in df.iterrows():
        url = maps_url(r["address"])
        if url:
            nav = (
                f'<a class="nav" href="{escape(url, quote=True)}" target="_blank" rel="noopener">'
                f'📍 導航　{escape(r["address"])}</a>'
            )
        else:
            nav = f'<div class="noaddr">地址：{escape(r["address"] or "謄本未載")}</div>'
        note = f'<div class="note">{escape(r["note"])}</div>' if r["note"] else ""
        cards.append(
            '<div class="card">'
            f'<div class="head"><b>{escape(r["station"])}</b>'
            f'<span>{escape(r["owner"])}　{escape(r["id_prefix"])}</span></div>'
            f'<div class="kv">地號／建號：{escape(r["land_no"])}　面積：{escape(r["area"])}　持分：{escape(r["share"])}</div>'
            f'<div class="kv">登記原因：{escape(r["reason"])}</div>{nav}{note}</div>'
        )
    return "".join(cards)


_HTML_CSS = """
:root{--bg:#f8fafc;--fg:#0f172a;--mute:#475569;--card:#fff;--line:#e2e8f0;--acc:#2563eb;--head:#1d4ed8}
@media(prefers-color-scheme:dark){:root{--bg:#0b0f19;--fg:#f1f5f9;--mute:#94a3b8;--card:#111827;--line:#1f2937;--acc:#60a5fa;--head:#93c5fd}}
*{box-sizing:border-box}body{margin:0;padding:14px;background:var(--bg);color:var(--fg);
font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang TC","Noto Sans TC",sans-serif;line-height:1.6}
h1{font-size:20px;margin:0 0 4px}h2{font-size:17px;color:var(--head);margin:22px 0 10px}
.sub{color:var(--mute);font-size:12px;margin-bottom:8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;margin-bottom:10px}
.head{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}.head span{color:var(--mute);font-size:13px}
.kv{font-size:13px;color:var(--mute);margin-top:4px}.note{font-size:13px;margin-top:6px}
.nav{display:block;margin-top:10px;padding:12px;border-radius:10px;background:var(--acc);color:#fff;
text-decoration:none;font-weight:700;font-size:14px;word-break:break-all}.noaddr{margin-top:8px;color:#b45309;font-size:13px}
.md{overflow-x:auto}table{border-collapse:collapse;min-width:520px;width:100%;font-size:13px}
th,td{border:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top}th{background:var(--card)}
"""


def build_html(view: dict) -> str:
    parts = []
    for k in view["keys"]:
        r = view["results"].get(k)
        if not r:
            continue
        parts.append(f"<section><h2>{escape(MODULES[k]['label'])}</h2>")
        if k == "route" and r.get("df") is not None and not r["df"].empty:
            parts.append(_route_cards(r["df"]))
        else:
            parts.append(f'<div class="md">{_md_to_html(r["text"])}</div>')
        parts.append("</section>")
    return (
        "<!DOCTYPE html><html lang='zh-TW'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>產權與外勤解析報告</title><style>{_HTML_CSS}</style></head><body>"
        f"<h1>🏡 產權與外勤解析報告</h1><div class='sub'>{now():%Y-%m-%d %H:%M} ｜ 僅供參考，以地政機關登記為準</div>"
        + "".join(parts)
        + "</body></html>"
    )
