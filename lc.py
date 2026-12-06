from datetime import datetime, timedelta, timezone
import json
import math
import os
import threading
import time
from flask import Flask, jsonify
from flask_cors import CORS
import requests

app = Flask(__name__)
CORS(app)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://820005.com/",
}

VN_TZ = timezone(timedelta(hours=7))
POLL_INTERVAL = 3
REAL_DB_FILE = "wingo_1000_real_history.json"
STRATEGY_LOG_FILE = "strategy_prediction_logs.json"
MAX_REAL_RECORDS = 1000
MAX_STRATEGY_LOGS = 500
MIN_LEARN_RECORDS = 30  # Bắt buộc học đủ tối thiểu 30 phiên thật mới bắt đầu phân tích

STRATEGY_NAMES = [
    "FOLLOW_LAST",
    "REVERSE_LAST",
    "ALTERNATING_PATTERN",
    "RUN_BREAK",
    "RUN_FOLLOW",
    "BIAS_MEAN_REVERSION",
    "BIAS_MOMENTUM",
    "MARKOV_TRANSITION",
    "ANTI_RAW",
    "RANDOM_BALANCED_FALLBACK",
]

CYCLE_VARIANTS = [
    ("cau_1_1", [1, 1]),
    ("cau_2_2", [2, 2]),
    ("cau_3_3", [3, 3]),
    ("cau_4_4", [4, 4]),
    ("cau_2_1", [2, 1]),
    ("cau_1_2", [1, 2]),
    ("cau_2_3", [2, 3]),
    ("cau_3_2", [3, 2]),
    ("cau_1_2_3", [1, 2, 3]),
    ("cau_3_2_1", [3, 2, 1]),
    ("cau_1_2_1", [1, 2, 1]),
    ("cau_2_1_2", [2, 1, 2]),
]


# ==========================================
# 1. TIỆN ÍCH THỜI GIAN & PHÂN LOẠI LỚN / NHỎ CHI TIẾT
# ==========================================
def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def get_ts_ms() -> int:
    return int(time.time() * 1000)


def now_str() -> str:
    return datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S")


def format_time(val) -> str:
    if val is None or val == "":
        return ""
    try:
        if isinstance(val, str) and ("-" in val or ":" in val):
            return val
        num = int(val)
        sec = num / 1000.0 if num > 1e11 else float(num)
        return datetime.fromtimestamp(sec, tz=VN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return str(val)


def code_to_label(code: str) -> str:
    return "LỚN" if code == "L" else "NHỎ"


def opposite_code(code: str) -> str:
    return "N" if code == "L" else "L"


def mo_ta_lon_nho_chi_tiet(size_code: str) -> str:
    if size_code == "L":
        return "LỚN (số 5, 6, 7, 8, 9 - mã L)"
    if size_code == "N":
        return "NHỎ (số 0, 1, 2, 3, 4 - mã N)"
    return "Chưa xác định"


def classify_number(num_str: str) -> dict:
    try:
        n = int(str(num_str).strip())
    except (ValueError, TypeError):
        return {
            "num": -1,
            "size": "?",
            "size_detail": "Chưa xác định",
            "size_code": "?",
            "parity": "?",
            "color": "?",
        }

    size = "LỚN" if n >= 5 else "NHỎ"
    size_code = "L" if n >= 5 else "N"
    size_detail = mo_ta_lon_nho_chi_tiet(size_code)
    parity = "CHẴN" if n % 2 == 0 else "LẺ"

    if n in (1, 3, 7, 9):
        color = "Xanh"
    elif n in (2, 4, 6, 8):
        color = "Đỏ"
    elif n == 0:
        color = "Đỏ-Tím"
    elif n == 5:
        color = "Xanh-Tím"
    else:
        color = "?"

    return {
        "num": n,
        "size": size,
        "size_detail": size_detail,
        "size_code": size_code,
        "parity": parity,
        "color": color,
    }


def fetch_json(url: str, timeout: int = 10):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def extract_history_list(payload) -> list[dict]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if not isinstance(payload, dict):
        return []

    data_obj = payload.get("data")
    candidates = [
        data_obj.get("list") if isinstance(data_obj, dict) else None,
        payload.get("list"),
        payload.get("items"),
        data_obj if isinstance(data_obj, list) else None,
    ]
    for c in candidates:
        if isinstance(c, list):
            return [x for x in c if isinstance(x, dict)]
    return []


def parse_item(item: dict) -> dict:
    ma_phien = (
        item.get("issueNumber")
        or item.get("issue")
        or item.get("period")
        or item.get("roundId")
        or ""
    )
    ket_qua = (
        item.get("number")
        or item.get("result")
        or item.get("openCode")
        or item.get("winNumber")
        or item.get("code")
        or ""
    )
    raw_time = (
        item.get("time")
        or item.get("endTime")
        or item.get("openTime")
        or item.get("startTime")
        or item.get("createTime")
        or ""
    )
    formatted_t = format_time(raw_time) or now_str()
    info = classify_number(ket_qua)

    return {
        "ma_phien": str(ma_phien),
        "ket_qua": str(ket_qua),
        "so": info["num"],
        "lon_nho": info["size"],
        "lon_nho_chi_tiet": info["size_detail"],
        "ma_cau": info["size_code"],
        "chan_le": info["parity"],
        "mau": info["color"],
        "time": formatted_t,
    }


def fetch_current_and_latest() -> tuple[dict, list[dict]]:
    ts = get_ts_ms()
    state_url = f"https://draw.ar-lottery01.com/WinGo/WinGo_30S.json?ts={ts}"
    history_url = (
        "https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json"
        f"?ts={ts}"
    )

    state_raw = fetch_json(state_url)
    history_raw = fetch_json(history_url)

    current_info = {}
    if isinstance(state_raw, dict):
        cur = state_raw.get("current")
        current_info = {
            "current_issue": str(cur.get("issueNumber", "")) if isinstance(cur, dict) else "",
            "current_start": format_time(cur.get("startTime")) if isinstance(cur, dict) else "",
            "current_end": format_time(cur.get("endTime")) if isinstance(cur, dict) else "",
        }

    history_items = [parse_item(row) for row in extract_history_list(history_raw)]
    return current_info, history_items


def fetch_bootstrap_1000_real() -> list[dict]:
    collected_map: dict[str, dict] = {}
    ts = get_ts_ms()

    for page in range(1, 26):
        urls_to_try = [
            f"https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json?pageNo={page}&pageSize=50&ts={ts}",
            f"https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json?page={page}&ts={ts}",
        ]
        page_items = []
        for u in urls_to_try:
            raw = fetch_json(u, timeout=8)
            items = [parse_item(r) for r in extract_history_list(raw)]
            if items:
                page_items = items
                break

        if not page_items:
            break

        before_count = len(collected_map)
        for it in page_items:
            mp = it["ma_phien"]
            if mp and it["ma_cau"] in ("L", "N"):
                collected_map[mp] = it

        if len(collected_map) == before_count or len(collected_map) >= MAX_REAL_RECORDS:
            break
        time.sleep(0.15)

    sorted_items = sorted(collected_map.values(), key=lambda x: x["ma_phien"])
    return sorted_items[-MAX_REAL_RECORDS:]


# ==========================================
# 2. KHO 1.000 DỮ LIỆU THẬT & HỌC LIÊN TỤC
# ==========================================
class RealDataStore1000:
    def __init__(self, filepath: str = REAL_DB_FILE):
        self.filepath = filepath
        self.records: list[dict] = []
        self.seen_issues: set[str] = set()
        self.pattern_index: dict[str, dict] = {}
        self.total_learned_steps = 0
        self.load_and_sync_api()

    def is_ready_to_predict(self) -> bool:
        return len(self.records) >= MIN_LEARN_RECORDS

    def load_and_sync_api(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, list):
                    for r in saved:
                        mp = r.get("ma_phien", "")
                        if mp and mp not in self.seen_issues and r.get("ma_cau") in ("L", "N"):
                            self.seen_issues.add(mp)
                            self.records.append(r)
            except Exception:
                pass

        api_items = fetch_bootstrap_1000_real()
        for r in api_items:
            mp = r["ma_phien"]
            if mp and mp not in self.seen_issues:
                self.seen_issues.add(mp)
                self.records.append(r)

        self.records.sort(key=lambda x: x["ma_phien"])
        if len(self.records) > MAX_REAL_RECORDS:
            self.records = self.records[-MAX_REAL_RECORDS:]
            self.seen_issues = {r["ma_phien"] for r in self.records}

        self.rebuild_real_patterns()
        self.save()

    def learn_incremental(self):
        seq = [r["ma_cau"] for r in self.records if r["ma_cau"] in ("L", "N")]
        n = len(seq)
        if n < 4:
            return
        nxt = seq[-1]
        for length in range(3, min(11, n)):
            pat = "".join(seq[-1 - length : -1])
            if pat not in self.pattern_index:
                self.pattern_index[pat] = {"L": 0, "N": 0}
            self.pattern_index[pat][nxt] += 1
        self.total_learned_steps += 1

    def add_new_real_records(self, items: list[dict]) -> list[dict]:
        new_added = []
        for r in reversed(items):
            mp = r["ma_phien"]
            if not mp or mp in self.seen_issues or r.get("ma_cau") not in ("L", "N"):
                continue
            self.seen_issues.add(mp)
            self.records.append(r)
            new_added.append(r)
            self.learn_incremental()

        if new_added:
            if len(self.records) > MAX_REAL_RECORDS:
                self.records = self.records[-MAX_REAL_RECORDS:]
                self.seen_issues = {r["ma_phien"] for r in self.records}
                self.rebuild_real_patterns()
            self.save()

        return new_added

    def rebuild_real_patterns(self):
        self.pattern_index.clear()
        seq = [r["ma_cau"] for r in self.records if r["ma_cau"] in ("L", "N")]
        n = len(seq)
        for i in range(3, n):
            nxt = seq[i]
            for length in range(3, min(11, i + 1)):
                pat = "".join(seq[i - length : i])
                if pat not in self.pattern_index:
                    self.pattern_index[pat] = {"L": 0, "N": 0}
                self.pattern_index[pat][nxt] += 1

    def query_real_pattern(self, seq: list[str]) -> dict:
        if len(seq) < 3:
            return {"du_doan": "L", "prob_L": 0.5, "matched_len": 0, "pattern": "", "L": 0, "N": 0}

        for length in range(min(10, len(seq)), 2, -1):
            pat = "".join(seq[-length:])
            stat = self.pattern_index.get(pat)
            if stat and (stat["L"] + stat["N"]) >= 2:
                total = stat["L"] + stat["N"]
                prob_L = (stat["L"] + 1.0) / (total + 2.0)
                pred = "L" if prob_L >= 0.5 else "N"
                return {
                    "du_doan": pred,
                    "prob_L": round(prob_L, 3),
                    "matched_len": length,
                    "pattern": pat,
                    "L": stat["L"],
                    "N": stat["N"],
                }

        return {"du_doan": "L", "prob_L": 0.5, "matched_len": 0, "pattern": "", "L": 0, "N": 0}

    def save(self):
        try:
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.records, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


# ==========================================
# 3. PHÂN BIỆT CẦU, RLE / CHU KỲ / CÔNG THỨC & 16 TRẠNG THÁI (TT-M01 -> TT-M16)
# ==========================================
def encode_rle(seq: list[str]) -> list[dict]:
    if not seq:
        return []
    runs = []
    cur = seq[0]
    cnt = 1
    for ch in seq[1:]:
        if ch == cur:
            cnt += 1
        else:
            runs.append({"side": cur, "len": cnt})
            cur = ch
            cnt = 1
    runs.append({"side": cur, "len": cnt})
    return runs


def calc_shannon_entropy(sub_seq: list[str]) -> float:
    n = len(sub_seq)
    if n == 0:
        return 1.0
    p_L = sub_seq.count("L") / n
    p_N = 1.0 - p_L
    if p_L == 0 or p_N == 0:
        return 0.0
    return -(p_L * math.log2(p_L) + p_N * math.log2(p_N))


def analyze_bridge_signals(seq: list[str], runs: list[dict]) -> dict:
    n = len(seq)
    active = runs[-1] if runs else None
    prev = runs[-2] if len(runs) >= 2 else None
    prev2 = runs[-3] if len(runs) >= 3 else None

    score_L = 0.0
    score_N = 0.0
    active_bridges = []

    if active:
        if 2 <= active["len"] <= 6:
            side = active["side"]
            if side == "L":
                score_L += 0.28
            else:
                score_N += 0.28
            active_bridges.append({"id": "ct_bet_theo", "side": side})
        elif active["len"] >= 10:
            side = opposite_code(active["side"])
            if side == "L":
                score_L += 0.26
            else:
                score_N += 0.26
            active_bridges.append({"id": "ct_cau_bet_dac_biet", "side": side})

    if n >= 4:
        alt_pairs = sum(1 for i in range(len(seq) - 5, len(seq) - 1) if i >= 0 and seq[i] != seq[i + 1])
        if alt_pairs >= 3:
            side = opposite_code(seq[-1])
            score_L += 0.24 if side == "L" else 0.0
            score_N += 0.24 if side == "N" else 0.0
            active_bridges.append({"id": "ct_dao_11", "side": side})

    if prev2 and prev and active:
        if prev2["len"] >= 2 and prev["len"] == 1 and active["len"] >= 2 and prev2["side"] == active["side"]:
            side = active["side"]
            score_L += 0.25 if side == "L" else 0.0
            score_N += 0.25 if side == "N" else 0.0
            active_bridges.append({"id": "ct_kep_nhanh", "side": side})

        if prev2["len"] == 1 and prev["len"] == 2 and active["len"] in (1, 2):
            side = active["side"]
            score_L += 0.24 if side == "L" else 0.0
            score_N += 0.24 if side == "N" else 0.0
            active_bridges.append({"id": "ct_cau_3_nhip_123", "side": side})

        if prev2["len"] in (2, 3, 4) and prev["len"] in (2, 3, 4):
            target = prev["len"]
            side = active["side"] if active["len"] < target else opposite_code(active["side"])
            score_L += 0.25 if side == "L" else 0.0
            score_N += 0.25 if side == "N" else 0.0
            active_bridges.append({"id": "ct_cau_23_32", "side": side})

    for cid, cyc in CYCLE_VARIANTS:
        m = len(cyc)
        if len(runs) >= m:
            tail = [r["len"] for r in runs[-m:]]
            if tail[:-1] == cyc[:-1] and runs[-1]["len"] <= cyc[-1]:
                side = runs[-1]["side"] if runs[-1]["len"] < cyc[-1] else opposite_code(runs[-1]["side"])
                score_L += 0.20 if side == "L" else 0.0
                score_N += 0.20 if side == "N" else 0.0
                active_bridges.append({"id": cid, "side": side})

    if n >= 5:
        last5 = seq[-5:]
        t5 = last5.count("L")
        if t5 == 4:
            score_L += 0.26
            active_bridges.append({"id": "ct_nhip_nghieng_5", "side": "L"})
        elif t5 == 1:
            score_N += 0.26
            active_bridges.append({"id": "ct_nhip_nghieng_5", "side": "N"})

    if n >= 7:
        last7 = seq[-7:]
        t7 = last7.count("L")
        if t7 == 5:
            score_L += 0.26
            active_bridges.append({"id": "ct_nhip_nghieng_7", "side": "L"})
        elif t7 == 2:
            score_N += 0.26
            active_bridges.append({"id": "ct_nhip_nghieng_7", "side": "N"})

    tot = score_L + score_N
    if tot <= 0:
        p_L = 0.5
        pred_side = "L" if n % 2 == 0 else "N"
    else:
        p_L = clamp(score_L / tot, 0.25, 0.75)
        pred_side = "L" if p_L >= 0.5 else "N"

    return {
        "p_L": round(p_L, 4),
        "pred_side": pred_side,
        "active_bridges": active_bridges,
    }


def detect_market_regime_16(seq: list[str], runs: list[dict], loss_streak: int, win_streak: int) -> dict:
    r16 = seq[-16:]
    r30 = seq[-30:]
    runs16 = encode_rle(r16)
    active = runs16[-1] if runs16 else None
    prev = runs16[-2] if len(runs16) >= 2 else None
    prev2 = runs16[-3] if len(runs16) >= 3 else None

    sw8 = 0
    r8 = seq[-8:]
    for i in range(1, len(r8)):
        if r8[i] != r8[i - 1]:
            sw8 += 1
    sw_rate8 = (sw8 / (len(r8) - 1)) if len(r8) > 1 else 0.5

    sw16 = 0
    for i in range(1, len(r16)):
        if r16[i] != r16[i - 1]:
            sw16 += 1
    sw_rate16 = (sw16 / (len(r16) - 1)) if len(r16) > 1 else 0.5

    l30 = r30.count("L")
    n30 = len(r30) - l30
    macro_skew = ((l30 / len(r30)) - 0.5) if r30 else 0.0
    r10 = seq[-10:]
    micro_skew = ((r10.count("L") / len(r10)) - 0.5) if r10 else 0.0

    tail_lens = [r["len"] for r in runs16[-4:]]
    is_pair22 = len(tail_lens) >= 3 and all(x == 2 for x in tail_lens[-3:])
    is_triple33 = len(tail_lens) >= 2 and all(x == 3 for x in tail_lens[-2:])
    is_ladder = len(tail_lens) >= 3 and (
        (tail_lens[-3] < tail_lens[-2] < tail_lens[-1])
        or (tail_lens[-3] > tail_lens[-2] > tail_lens[-1])
    )
    is_pocket = bool(
        prev2 and prev and active
        and prev2["len"] >= 2 and prev["len"] == 1 and active["len"] >= 2
        and prev2["side"] == active["side"]
    )

    regime = "M01_EQUILIBRIUM"
    label = "TT-M01: Cân Bằng Vi Mô"
    detail = f"L30: {l30}L-{n30}N"
    family_boosts = {"trend": 1.10, "pattern": 1.15, "markov": 1.15, "reversal": 0.95, "chaos": 1.00, "bayes": 1.08}

    if loss_streak >= 2:
        regime = "M16_CIRCUIT_BREAKER"
        label = f"TT-M16: Ngắt Mạch Sửa Sai ({loss_streak}x)"
        detail = "Tái cân bằng nhịp • Lọc tín hiệu nhiễu"
        family_boosts = {"trend": 0.85, "pattern": 1.20, "markov": 1.24, "reversal": 1.22, "chaos": 1.10, "bayes": 1.08}
    elif loss_streak == 1:
        regime = "M15_MICRO_RECALIBRATE"
        label = "TT-M15: Hiệu Chỉnh Vi Sai (Sai 1)"
        detail = "Giảm trọng số hướng vừa trượt • Lọc nhiễu"
        family_boosts = {"trend": 0.92, "pattern": 1.08, "markov": 1.15, "reversal": 1.22, "chaos": 1.10, "bayes": 1.08}
    elif active and active["len"] >= 10:
        regime = "M04_HYPER_STREAK"
        label = f"TT-M04: Chuỗi Cực Đại {code_to_label(active['side'])} x{active['len']}"
        detail = "Sóng quá giãn (>=10) • Chống bẻ muộn"
        family_boosts = {"trend": 0.85, "pattern": 1.05, "markov": 1.05, "reversal": 1.40, "chaos": 1.20, "bayes": 0.98}
    elif active and 4 <= active["len"] <= 9:
        regime = "M03_STRONG_TREND"
        label = f"TT-M03: Sóng Thuận Mạnh {code_to_label(active['side'])} x{active['len']}"
        detail = "Động lượng áp đảo • Bám cầu thuận"
        family_boosts = {"trend": 1.45, "pattern": 1.35, "markov": 1.22, "reversal": 0.55, "chaos": 0.88, "bayes": 1.10}
    elif active and 2 <= active["len"] <= 3:
        regime = "M02_EMERGING_TREND"
        label = f"TT-M02: Tăng Tốc Xu Hướng {code_to_label(active['side'])} x{active['len']}"
        detail = f"Xác nhận {active['len']} nhịp • Bám nhịp thuận"
        family_boosts = {"trend": 1.32, "pattern": 1.25, "markov": 1.16, "reversal": 0.70, "chaos": 0.92, "bayes": 1.08}
    elif sw_rate8 >= 0.82 and sw_rate16 >= 0.68:
        regime = "M05_PINGPONG_FAST"
        label = f"TT-M05: Đảo Chiều Tốc Độ ({round(sw_rate8 * 100)}%)"
        detail = "Đảo pha liên tục • Bám cầu đảo"
        family_boosts = {"trend": 0.65, "pattern": 1.28, "markov": 1.32, "reversal": 1.35, "chaos": 1.12, "bayes": 0.98}
    elif is_pair22 and active:
        regime = "M06_DOUBLE_RHYTHM"
        label = f"TT-M06: Nhịp Đôi Đối Xứng ({code_to_label(active['side'])} x{active['len']})"
        detail = "Chu kỳ đôi ổn định • Bám nhịp 2-2"
        family_boosts = {"trend": 1.12, "pattern": 1.42, "markov": 1.20, "reversal": 0.92, "chaos": 0.92, "bayes": 1.02}
    elif is_triple33 and active:
        regime = "M07_TRIPLE_RHYTHM"
        label = f"TT-M07: Nhịp Ba Đối Xứng ({code_to_label(active['side'])} x{active['len']})"
        detail = "Chu kỳ 3 nhịp chuẩn • Bám nhịp 3-3"
        family_boosts = {"trend": 1.15, "pattern": 1.45, "markov": 1.18, "reversal": 0.90, "chaos": 0.92, "bayes": 1.02}
    elif is_pocket and active:
        regime = "M08_POCKET_CLAMP"
        label = f"TT-M08: Hồi Phục Nhịp Chính ({code_to_label(active['side'])})"
        detail = "Khôi phục sóng chính sau 1 nhịp nhiễu"
        family_boosts = {"trend": 1.26, "pattern": 1.38, "markov": 1.16, "reversal": 0.75, "chaos": 0.95, "bayes": 1.05}
    elif is_ladder:
        regime = "M09_LADDER_WAVE"
        label = "TT-M09: Sóng Bậc Thang"
        detail = "Biên độ nhịp thay đổi bậc thang"
        family_boosts = {"trend": 1.15, "pattern": 1.34, "markov": 1.15, "reversal": 0.98, "chaos": 1.00, "bayes": 1.02}
    elif prev and prev["len"] >= 3 and active and active["len"] == 1:
        regime = "M10_TREND_REVERSAL_BREAK"
        label = f"TT-M10: Chuyển Pha Mới ({code_to_label(active['side'])})"
        detail = "Cắt đứt chuỗi dài • Theo dõi chuyển pha"
        family_boosts = {"trend": 1.12, "pattern": 1.22, "markov": 1.22, "reversal": 0.95, "chaos": 1.06, "bayes": 1.04}
    elif abs(macro_skew) >= 0.22 and abs(micro_skew) < 0.25:
        regime = "M13_MACRO_SKEW_REVERT"
        label = f"TT-M13: Lệch Vĩ Mô {code_to_label('L' if macro_skew > 0 else 'N')} {round((0.5 + abs(macro_skew)) * 100)}%"
        detail = f"L30: {l30}L/{n30}N • Áp lực cân bằng lại"
        family_boosts = {"trend": 0.92, "pattern": 1.05, "markov": 1.10, "reversal": 1.28, "chaos": 1.10, "bayes": 1.18}

    if win_streak >= 2 and loss_streak == 0:
        detail = f"{detail} • Chuỗi thắng {win_streak}"

    return {
        "regime": regime,
        "label": label,
        "detail": detail,
        "family_boosts": family_boosts,
        "loss_streak": loss_streak,
        "win_streak": win_streak,
    }


class AntiChaosPatternAnalyzer:
    def __init__(self):
        self.locked_family = "CHUA_CO"
        self.lock_age = 0

    def analyze(self, records: list[dict], loss_streak: int = 0, win_streak: int = 0) -> dict:
        seq = [r["ma_cau"] for r in records if r["ma_cau"] in ("L", "N")]
        if not seq:
            return {
                "nhom_cau": "CHƯA CÓ",
                "ten_cau": "Chưa có dữ liệu",
                "dang_cau": "Chưa xác định",
                "nhip_cau": "-",
                "trang_thai_cau": "Khởi tạo",
                "entropy": 1.0,
                "du_doan": "L",
                "conf": 0.5,
                "chuoi_15": "",
                "mo_ta": "",
                "tt_m16": detect_market_regime_16([], [], loss_streak, win_streak),
            }

        runs = encode_rle(seq[-16:])
        tt_m16 = detect_market_regime_16(seq, encode_rle(seq), loss_streak, win_streak)
        bridge_sig = analyze_bridge_signals(seq, encode_rle(seq))
        entropy_12 = calc_shannon_entropy(seq[-12:])

        recent_runs = runs[-6:]
        nhip_cau = "-".join(f"{r['side']}{r['len']}" for r in recent_runs)
        nhip_so = [r["len"] for r in recent_runs]
        streak_char = seq[-1]
        streak_len = runs[-1]["len"]

        detected_family = "CAU_NHIEU"
        ten_cau = "Cầu Nhiễu / Biến Động Tự Do"
        dang_cau = "Cầu Loạn"
        du_doan = bridge_sig["pred_side"]
        conf = 0.52
        mo_ta = "Không khớp mẫu cầu chuẩn, cân bằng theo cầu ngầm"

        if streak_len >= 3:
            detected_family = "CAU_BET"
            if streak_len <= 5:
                ten_cau = f"Cầu Bệt {streak_char} (Tay {streak_len})"
                dang_cau = "Cầu Bệt Thuận"
                du_doan = streak_char
                conf = 0.70
                mo_ta = f"Đang bệt {streak_len} tay {streak_char} -> Theo bệt"
            else:
                ten_cau = f"Cầu Bệt Dài {streak_char} (Tay {streak_len})"
                dang_cau = "Cầu Bệt Dài"
                du_doan = opposite_code(streak_char)
                conf = 0.65
                mo_ta = f"Bệt đã {streak_len} tay -> Canh bẻ sang {du_doan}"

        elif len(nhip_so) >= 4 and all(x == 1 for x in nhip_so[-4:]):
            detected_family = "CAU_1_1"
            alt_cnt = sum(1 for r in reversed(runs) if r["len"] == 1)
            du_doan = opposite_code(streak_char)
            ten_cau = f"Cầu 1-1 ({alt_cnt} nhịp đảo)"
            dang_cau = "Cầu 1-1"
            conf = 0.72
            mo_ta = f"Đảo L-N đều -> Bắt đảo {du_doan}"

        elif len(nhip_so) >= 3 and nhip_so[-2] == 2 and nhip_so[-3] == 2:
            detected_family = "CAU_2_2"
            if nhip_so[-1] == 1:
                ten_cau = "Cầu 2-2 (Lên tay 2)"
                dang_cau = "Cầu 2-2 Thuận"
                du_doan = streak_char
                conf = 0.71
            else:
                du_doan = opposite_code(streak_char)
                ten_cau = "Cầu 2-2 (Tròn cặp -> Đảo)"
                dang_cau = "Cầu 2-2 Đảo"
                conf = 0.69
            mo_ta = f"Nhịp 2-2 -> {du_doan}"

        elif len(nhip_so) >= 2 and nhip_so[-2] in (3, 4):
            t_len = nhip_so[-2]
            detected_family = f"CAU_{t_len}_{t_len}"
            if nhip_so[-1] < t_len:
                ten_cau = f"Cầu {t_len}-{t_len} (Tay {nhip_so[-1]}/{t_len})"
                dang_cau = f"Cầu {t_len}-{t_len} Thuận"
                du_doan = streak_char
                conf = 0.68
            else:
                du_doan = opposite_code(streak_char)
                ten_cau = f"Cầu {t_len}-{t_len} (Đủ khối -> Đảo)"
                dang_cau = f"Cầu {t_len}-{t_len} Đảo"
                conf = 0.66
            mo_ta = f"Khối {t_len} -> {du_doan}"

        elif len(nhip_so) >= 3 and tuple(nhip_so[-3:]) in {
            (2, 1, 2), (1, 2, 1), (3, 1, 3), (1, 3, 1), (4, 1, 4), (1, 4, 1)
        }:
            last3 = tuple(nhip_so[-3:])
            detected_family = "CAU_LECH_NHIP"
            du_doan = opposite_code(streak_char)
            ten_cau = f"Cầu Lệch Nhịp {'-'.join(map(str, last3))}"
            dang_cau = f"Cầu Nhịp {'-'.join(map(str, last3))}"
            conf = 0.68
            mo_ta = f"Khớp nhịp {last3} -> Đảo sang {du_doan}"

        elif len(seq) >= 4 and seq[-1] == seq[-4] and seq[-2] == seq[-3] and seq[-1] != seq[-2]:
            detected_family = "CAU_DOI_XUNG"
            du_doan = opposite_code(streak_char)
            ten_cau = "Cầu Đối Xứng (A-B-B-A)"
            dang_cau = "Cầu Đối Xứng"
            conf = 0.66
            mo_ta = f"Mẫu gương {''.join(seq[-4:])} -> Bắt {du_doan}"

        if detected_family == "CAU_NHIEU":
            if entropy_12 >= 0.96:
                trang_thai = f"{tt_m16['label']} • Vùng nhiễu cao"
                conf = 0.51
            else:
                trang_thai = f"{tt_m16['label']} • Đang dò nhịp"
        else:
            if detected_family == self.locked_family:
                self.lock_age += 1
                trang_thai = f"{tt_m16['label']} • Khóa cầu ({detected_family} x{self.lock_age})"
                conf = min(0.75, conf + 0.02)
            else:
                self.locked_family = detected_family
                self.lock_age = 1
                trang_thai = f"{tt_m16['label']} • Cầu mới ({detected_family})"

        return {
            "nhom_cau": detected_family,
            "ten_cau": ten_cau,
            "dang_cau": dang_cau,
            "nhip_cau": nhip_cau,
            "trang_thai_cau": trang_thai,
            "entropy": round(entropy_12, 3),
            "du_doan": du_doan,
            "conf": round(conf, 3),
            "chuoi_15": "".join(seq[-15:]),
            "mo_ta": mo_ta,
            "tt_m16": tt_m16,
            "bridge_signals": bridge_sig,
        }


def analyze_windows_1_to_8(records: list[dict]) -> list[dict]:
    seq = [r["ma_cau"] for r in records if r["ma_cau"] in ("L", "N")]
    results = []
    if not seq:
        return results

    for k in range(1, 9):
        sub = seq[-k:]
        actual_k = len(sub)
        c_L = sub.count("L")
        c_N = sub.count("N")
        pct_L = round(c_L / actual_k * 100, 1)

        w_L = sum(1.15 ** idx for idx, ch in enumerate(sub) if ch == "L")
        w_N = sum(1.15 ** idx for idx, ch in enumerate(sub) if ch == "N")
        w_prob_L = round(w_L / (w_L + w_N), 3)

        runs = encode_rle(sub)
        nhip_str = "-".join(str(r["len"]) for r in runs)

        if actual_k == 1:
            trend = f"Vừa ra {sub[-1]}"
            pred_k = sub[-1]
        elif c_L == actual_k:
            trend = f"Bệt L ({actual_k} tay)"
            pred_k = "L" if actual_k <= 5 else "N"
        elif c_N == actual_k:
            trend = f"Bệt N ({actual_k} tay)"
            pred_k = "N" if actual_k <= 5 else "L"
        elif all(r["len"] == 1 for r in runs) and actual_k >= 3:
            trend = "Đảo 1-1 liên tục"
            pred_k = opposite_code(sub[-1])
        elif pct_L >= 75:
            trend = f"Lệch L ({pct_L}%) -> Canh N"
            pred_k = "N"
        elif pct_L <= 25:
            trend = f"Lệch N ({100 - pct_L:.1f}%) -> Canh L"
            pred_k = "L"
        else:
            trend = "Giằng co cân bằng"
            pred_k = "L" if w_prob_L >= 0.5 else "N"

        results.append({
            "so_phien": k,
            "chuoi": "".join(sub),
            "L": c_L,
            "N": c_N,
            "pct_L": pct_L,
            "w_prob_L": w_prob_L,
            "nhip": nhip_str,
            "xu_huong": trend,
            "du_doan": pred_k,
        })
    return results


# ==========================================
# 4. HỆ THỐNG ĐA CHIẾN THUẬT + TT-M01..M16 + CÂN BẰNG DỮ LIỆU & DỰ ĐOÁN
# ==========================================
class AdvancedMultiStrategyEngine:
    def __init__(self, store: RealDataStore1000, log_file: str = STRATEGY_LOG_FILE):
        self.store = store
        self.log_file = log_file
        self.cau_analyzer = AntiChaosPatternAnalyzer()
        self.logs: list[dict] = []
        self.locked_champion: str | None = None
        self.last_raw_prediction: str | None = None
        self.pending_round: dict | None = None
        self.load_logs()

    def load_logs(self):
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self.logs = data.get("logs", [])[-MAX_STRATEGY_LOGS:]
                    champ = data.get("locked_champion")
                    if champ and champ != "RANDOM_BALANCED_FALLBACK":
                        self.locked_champion = champ
                    self.last_raw_prediction = data.get("last_raw_prediction")
                elif isinstance(data, list):
                    self.logs = data[-MAX_STRATEGY_LOGS:]
            except Exception:
                pass

    def save_logs(self):
        try:
            with open(self.log_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "locked_champion": self.locked_champion,
                        "last_raw_prediction": self.last_raw_prediction,
                        "logs": self.logs[-MAX_STRATEGY_LOGS:],
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        except Exception:
            pass

    def _current_run_len(self, seq: list[str]) -> int:
        if not seq:
            return 0
        last = seq[-1]
        cnt = 0
        for ch in reversed(seq):
            if ch == last:
                cnt += 1
            else:
                break
        return cnt

    def _markov_prediction(self, seq: list[str], lookback: int = 80) -> tuple[str, float, str]:
        if len(seq) < 2:
            fallback = "L" if len(seq) % 2 == 0 else "N"
            return fallback, 0.5, "Thiếu lịch sử -> Balanced fallback"

        sub = seq[-lookback:] if lookback > 0 else seq
        # Laplace prior cân bằng (1.5 mỗi nhánh) để tránh lệch khi mẫu ít
        tt = tx = xt = xx = 1.5
        for i in range(len(sub) - 1):
            w = 0.7 + 0.7 * ((i + 1) / len(sub))
            a, b = sub[i], sub[i + 1]
            if a == "L" and b == "L":
                tt += w
            elif a == "L" and b == "N":
                tx += w
            elif a == "N" and b == "L":
                xt += w
            elif a == "N" and b == "N":
                xx += w

        last_res = seq[-1]
        if last_res == "L":
            p_l = tt / (tt + tx)
            p_n = tx / (tt + tx)
        else:
            p_l = xt / (xt + xx)
            p_n = xx / (xt + xx)

        pred = "L" if p_l >= p_n else "N"
        conf = max(p_l, p_n)
        return pred, conf, f"Markov({last_res}) P_L={p_l:.2f} P_N={p_n:.2f}"

    def run_all_strategies(self, seq: list[str]) -> dict[str, dict]:
        outputs: dict[str, dict] = {}
        last_res = seq[-1] if seq else ("L" if len(seq) % 2 == 0 else "N")
        markov_pred, markov_conf, markov_reason = self._markov_prediction(seq, lookback=80)
        rev_last_pred = opposite_code(last_res)
        run_len = self._current_run_len(seq)

        outputs["FOLLOW_LAST"] = {
            "name": "FOLLOW_LAST",
            "prediction": last_res,
            "local_confidence": 52,
            "reason": f"Theo kết quả gần nhất ({code_to_label(last_res)})",
        }
        outputs["REVERSE_LAST"] = {
            "name": "REVERSE_LAST",
            "prediction": rev_last_pred,
            "local_confidence": 52,
            "reason": f"Đảo kết quả gần nhất ({code_to_label(rev_last_pred)})",
        }

        recent_6 = seq[-6:]
        alt_hits = 0
        if len(recent_6) >= 2:
            for i in range(1, len(recent_6)):
                if recent_6[i] != recent_6[i - 1]:
                    alt_hits += 1
            alt_rate = alt_hits / (len(recent_6) - 1)
        else:
            alt_rate = 0.0

        if len(seq) >= 4 and alt_rate >= 0.6:
            outputs["ALTERNATING_PATTERN"] = {
                "name": "ALTERNATING_PATTERN",
                "prediction": rev_last_pred,
                "local_confidence": int(min(68, round(50 + alt_rate * 20))),
                "reason": f"Nhịp đảo L/N ({alt_rate*100:.0f}%) -> Bắt {code_to_label(rev_last_pred)}",
            }
        else:
            fb_pred = markov_pred if len(seq) >= 10 else rev_last_pred
            outputs["ALTERNATING_PATTERN"] = {
                "name": "ALTERNATING_PATTERN",
                "prediction": fb_pred,
                "local_confidence": 51,
                "reason": f"Không rõ nhịp đảo ({alt_rate*100:.0f}%) -> {markov_reason}",
            }

        if run_len >= 3:
            rb_pred = opposite_code(last_res)
            outputs["RUN_BREAK"] = {
                "name": "RUN_BREAK",
                "prediction": rb_pred,
                "local_confidence": int(min(68, round(54 + (run_len - 3) * 4))),
                "reason": f"Bệt {run_len} tay -> Bẻ cầu sang {code_to_label(rb_pred)}",
            }
        else:
            fb_pred = markov_pred if len(seq) >= 10 else rev_last_pred
            outputs["RUN_BREAK"] = {
                "name": "RUN_BREAK",
                "prediction": fb_pred,
                "local_confidence": 51,
                "reason": f"Bệt {run_len} < 3 -> {markov_reason}",
            }

        if 2 <= run_len <= 3:
            outputs["RUN_FOLLOW"] = {
                "name": "RUN_FOLLOW",
                "prediction": last_res,
                "local_confidence": 56,
                "reason": f"Bệt {run_len} tay (2-3) -> Theo cầu {code_to_label(last_res)}",
            }
        elif run_len >= 5:
            rf_pred = opposite_code(last_res)
            outputs["RUN_FOLLOW"] = {
                "name": "RUN_FOLLOW",
                "prediction": rf_pred,
                "local_confidence": 58,
                "reason": f"Bệt dài {run_len} >= 5 -> Đảo sang {code_to_label(rf_pred)}",
            }
        else:
            outputs["RUN_FOLLOW"] = {
                "name": "RUN_FOLLOW",
                "prediction": markov_pred,
                "local_confidence": 51,
                "reason": f"Bệt {run_len} < 2 -> {markov_reason}",
            }

        w20 = seq[-20:]
        p_l_20 = (w20.count("L") / len(w20)) if w20 else 0.5
        if p_l_20 >= 0.60:
            outputs["BIAS_MEAN_REVERSION"] = {
                "name": "BIAS_MEAN_REVERSION",
                "prediction": "N",
                "local_confidence": int(min(66, round(52 + (p_l_20 - 0.60) * 60))),
                "reason": f"Tỷ lệ L 20 tay = {p_l_20*100:.0f}% >= 60% -> Hồi quy NHỎ",
            }
        elif p_l_20 <= 0.40:
            outputs["BIAS_MEAN_REVERSION"] = {
                "name": "BIAS_MEAN_REVERSION",
                "prediction": "L",
                "local_confidence": int(min(66, round(52 + (0.40 - p_l_20) * 60))),
                "reason": f"Tỷ lệ L 20 tay = {p_l_20*100:.0f}% <= 40% -> Hồi quy LỚN",
            }
        else:
            outputs["BIAS_MEAN_REVERSION"] = {
                "name": "BIAS_MEAN_REVERSION",
                "prediction": rev_last_pred,
                "local_confidence": 51,
                "reason": f"Tỷ lệ L 20 tay = {p_l_20*100:.0f}% cân bằng -> Reverse Last",
            }

        w12 = seq[-12:]
        p_l_12 = (w12.count("L") / len(w12)) if w12 else 0.5
        if p_l_12 >= 0.58:
            outputs["BIAS_MOMENTUM"] = {
                "name": "BIAS_MOMENTUM",
                "prediction": "L",
                "local_confidence": int(min(65, round(52 + (p_l_12 - 0.58) * 55))),
                "reason": f"Đà L 12 tay = {p_l_12*100:.0f}% >= 58% -> Theo LỚN",
            }
        elif p_l_12 <= 0.42:
            outputs["BIAS_MOMENTUM"] = {
                "name": "BIAS_MOMENTUM",
                "prediction": "N",
                "local_confidence": int(min(65, round(52 + (0.42 - p_l_12) * 55))),
                "reason": f"Đà L 12 tay = {p_l_12*100:.0f}% <= 42% -> Theo NHỎ",
            }
        else:
            outputs["BIAS_MOMENTUM"] = {
                "name": "BIAS_MOMENTUM",
                "prediction": last_res,
                "local_confidence": 51,
                "reason": f"Đà 12 tay = {p_l_12*100:.0f}% trung tính -> Follow Last",
            }

        outputs["MARKOV_TRANSITION"] = {
            "name": "MARKOV_TRANSITION",
            "prediction": markov_pred,
            "local_confidence": int(max(50, min(70, round(markov_conf * 100)))),
            "reason": markov_reason,
        }

        recent_20_logs = [
            x for x in self.logs[-20:]
            if x.get("raw_prediction") in ("L", "N") and x.get("actual") in ("L", "N")
        ]
        wrong_20 = sum(1 for x in recent_20_logs if x["raw_prediction"] != x["actual"])
        wrong_rate_20 = (wrong_20 / len(recent_20_logs)) if recent_20_logs else 0.0

        if self.last_raw_prediction in ("L", "N") and len(recent_20_logs) >= 5 and wrong_rate_20 >= 0.55:
            anti_pred = opposite_code(self.last_raw_prediction)
            outputs["ANTI_RAW"] = {
                "name": "ANTI_RAW",
                "prediction": anti_pred,
                "local_confidence": int(min(67, round(53 + (wrong_rate_20 - 0.55) * 40))),
                "reason": f"Raw sai {wrong_rate_20*100:.0f}% (20 tay) -> Đánh ngược {code_to_label(anti_pred)}",
            }
        else:
            outputs["ANTI_RAW"] = {
                "name": "ANTI_RAW",
                "prediction": rev_last_pred,
                "local_confidence": 50,
                "reason": "Raw chưa thua nhiều -> Fallback Reverse Last",
            }

        bal_pred = "L" if len(seq) % 2 == 0 else "N"
        outputs["RANDOM_BALANCED_FALLBACK"] = {
            "name": "RANDOM_BALANCED_FALLBACK",
            "prediction": bal_pred,
            "local_confidence": 50,
            "reason": f"Balanced fallback theo độ dài chuỗi ({len(seq)}) -> {code_to_label(bal_pred)}",
        }

        for name in STRATEGY_NAMES:
            if outputs[name]["prediction"] not in ("L", "N"):
                outputs[name]["prediction"] = bal_pred

        return outputs

    def getStrategyStats(self, logs: list[dict], strategy_name: str, window: int) -> dict:
        subset = logs[-window:] if window > 0 else logs
        valid = [
            row
            for row in subset
            if row.get("actual") in ("L", "N")
            and isinstance(row.get("strategy_predictions"), dict)
            and row["strategy_predictions"].get(strategy_name) in ("L", "N")
        ]
        total = len(valid)
        win = sum(1 for row in valid if row["strategy_predictions"][strategy_name] == row["actual"])
        loss = total - win
        # Shrinkage nhẹ về 0.50 khi số mẫu còn nhỏ để cân bằng dữ liệu
        smoothed_wr = (win + 1.0) / (total + 2.0) if total > 0 else 0.50
        return {
            "strategy": strategy_name,
            "total": total,
            "win": win,
            "loss": loss,
            "win_rate": round(smoothed_wr, 4),
        }

    def _strategy_loss_streak(self, logs: list[dict], strategy_name: str) -> int:
        streak = 0
        for row in reversed(logs):
            pred = (row.get("strategy_predictions") or {}).get(strategy_name)
            act = row.get("actual")
            if pred in ("L", "N") and act in ("L", "N"):
                if pred != act:
                    streak += 1
                else:
                    break
        return streak

    def _score_strategy(self, logs: list[dict], strategy_name: str) -> dict:
        s20 = self.getStrategyStats(logs, strategy_name, 20)
        s50 = self.getStrategyStats(logs, strategy_name, 50)
        s100 = self.getStrategyStats(logs, strategy_name, 100)
        loss_streak = self._strategy_loss_streak(logs, strategy_name)

        wr20 = s20["win_rate"]
        wr50 = s50["win_rate"]
        wr100 = s100["win_rate"]

        score = 0.50 * wr20 + 0.35 * wr50 + 0.15 * wr100

        if strategy_name == "RANDOM_BALANCED_FALLBACK":
            score -= 0.15
        if s20["total"] < 10:
            score -= 0.05
        if s50["total"] < 25:
            score -= 0.05
        if loss_streak >= 3:
            score -= 0.07
        if s20["total"] > 0 and wr20 < 0.45:
            score -= 0.10
        if s50["total"] > 0 and wr50 < 0.48:
            score -= 0.05
        if s20["total"] >= 5 and wr20 >= 0.55:
            score += 0.05
        if s50["total"] >= 10 and wr50 >= 0.53:
            score += 0.05

        eligible = (
            strategy_name != "RANDOM_BALANCED_FALLBACK"
            and ((s20["total"] >= 10) or (s50["total"] >= 25))
            and (score >= 0.50)
        )

        return {
            "strategy": strategy_name,
            "performance_score": round(score, 4),
            "eligible": eligible,
            "loss_streak": loss_streak,
            "stats_20": s20,
            "stats_50": s50,
            "stats_100": s100,
        }

    def selectChampionStrategy(self, logs: list[dict]) -> tuple[str, dict[str, dict]]:
        scored_map = {name: self._score_strategy(logs, name) for name in STRATEGY_NAMES}
        eligible_list = [info for info in scored_map.values() if info["eligible"]]
        best_candidate = max(eligible_list, key=lambda x: x["performance_score"]) if eligible_list else None

        cur_champ = self.locked_champion
        if cur_champ in scored_map and cur_champ != "RANDOM_BALANCED_FALLBACK":
            cur_info = scored_map[cur_champ]
            cur_wr20 = cur_info["stats_20"]["win_rate"]
            cur_streak = cur_info["loss_streak"]

            keep_old = (cur_streak < 3) and (cur_wr20 >= 0.48) and cur_info["eligible"]
            allow_switch = False
            if best_candidate and best_candidate["strategy"] != cur_champ:
                gain = best_candidate["performance_score"] - cur_info["performance_score"]
                if gain >= 0.08 or cur_streak >= 3 or (cur_info["stats_20"]["total"] >= 5 and cur_wr20 < 0.45):
                    allow_switch = True

            if keep_old and not allow_switch:
                return cur_champ, scored_map

        if best_candidate:
            self.locked_champion = best_candidate["strategy"]
            return self.locked_champion, scored_map

        if scored_map["MARKOV_TRANSITION"]["stats_20"]["total"] >= 5:
            self.locked_champion = "MARKOV_TRANSITION"
            return "MARKOV_TRANSITION", scored_map

        self.locked_champion = "REVERSE_LAST"
        return "REVERSE_LAST", scored_map

    def _overall_loss_streak(self, logs: list[dict]) -> int:
        streak = 0
        for row in reversed(logs):
            pred = row.get("final_prediction")
            act = row.get("actual")
            if pred in ("L", "N") and act in ("L", "N"):
                if pred != act:
                    streak += 1
                else:
                    break
        return streak

    def _overall_win_streak(self, logs: list[dict]) -> int:
        streak = 0
        for row in reversed(logs):
            pred = row.get("final_prediction")
            act = row.get("actual")
            if pred in ("L", "N") and act in ("L", "N"):
                if pred == act:
                    streak += 1
                else:
                    break
        return streak

    def _overall_win_rate(self, logs: list[dict], window: int) -> tuple[float, int]:
        sub = [
            r for r in logs[-window:]
            if r.get("final_prediction") in ("L", "N") and r.get("actual") in ("L", "N")
        ]
        if not sub:
            return 0.5, 0
        wins = sum(1 for r in sub if r["final_prediction"] == r["actual"])
        return (wins + 1.0) / (len(sub) + 2.0), len(sub)

    def _calc_anti_phase_and_reverse_rates(self, logs: list[dict]) -> dict:
        recent_20 = [
            r for r in logs[-20:]
            if r.get("final_prediction") in ("L", "N") and r.get("actual") in ("L", "N")
        ]
        anti_lon = 0.0
        anti_nho = 0.0
        wrong_20 = 0
        if recent_20:
            for r in recent_20:
                pred = r["final_prediction"]
                act = r["actual"]
                if pred != act:
                    wrong_20 += 1
                    if pred == "L":
                        anti_nho += 1.0
                    elif pred == "N":
                        anti_lon += 1.0

        wrong_rate_20 = (wrong_20 / len(recent_20)) if recent_20 else 0.0
        if wrong_rate_20 >= 0.55 and wrong_20 > 0:
            anti_lon = round(anti_lon / wrong_20, 4)
            anti_nho = round(anti_nho / wrong_20, 4)
        else:
            anti_lon = 0.0
            anti_nho = 0.0

        valid_all = [
            r for r in logs[-100:]
            if r.get("final_prediction") in ("L", "N") and r.get("actual") in ("L", "N")
        ]
        if valid_all:
            normal_wins = sum(1 for r in valid_all if r["final_prediction"] == r["actual"])
            reverse_wins = sum(1 for r in valid_all if opposite_code(r["final_prediction"]) == r["actual"])
            normal_win_rate = round((normal_wins + 1.0) / (len(valid_all) + 2.0), 4)
            reverse_win_rate = round((reverse_wins + 1.0) / (len(valid_all) + 2.0), 4)
        else:
            normal_win_rate = 0.5
            reverse_win_rate = 0.5

        return {
            "wrong_rate_20": round(wrong_rate_20, 4),
            "anti_lon": anti_lon,
            "anti_nho": anti_nho,
            "anti_tai": anti_lon,
            "anti_xiu": anti_nho,
            "normal_win_rate": normal_win_rate,
            "reverse_win_rate": reverse_win_rate,
        }

    def record_prediction_for_round(self, round_id: str, final_pred: str, champion_name: str, strategy_preds: dict[str, str]):
        self.last_raw_prediction = final_pred
        self.pending_round = {
            "round": str(round_id),
            "actual": None,
            "raw_prediction": final_pred,
            "final_prediction": final_pred,
            "champion_strategy": champion_name,
            "strategy_predictions": dict(strategy_preds),
            "strategy_correct": {},
        }
        self.save_logs()

    def settle_round_actual(self, round_id: str, actual_code: str):
        if actual_code not in ("L", "N"):
            return
        r_str = str(round_id)

        if self.pending_round and self.pending_round.get("round") == r_str:
            entry = dict(self.pending_round)
            entry["actual"] = actual_code
            entry["strategy_correct"] = {
                k: (v == actual_code) for k, v in entry.get("strategy_predictions", {}).items()
            }
            self.logs.append(entry)
            self.logs = self.logs[-MAX_STRATEGY_LOGS:]
            self.pending_round = None
            self.save_logs()
            return

        for row in reversed(self.logs):
            if row.get("round") == r_str and row.get("actual") not in ("L", "N"):
                row["actual"] = actual_code
                row["strategy_correct"] = {
                    k: (v == actual_code) for k, v in row.get("strategy_predictions", {}).items()
                }
                self.save_logs()
                break

    def evaluate_next_round(self, round_id: str) -> dict:
        records = self.store.records
        seq = [r["ma_cau"] for r in records if r["ma_cau"] in ("L", "N")]
        win_1_8 = analyze_windows_1_to_8(records)

        wr20, tot20 = self._overall_win_rate(self.logs, 20)
        wr50, tot50 = self._overall_win_rate(self.logs, 50)
        loss_streak = self._overall_loss_streak(self.logs)
        win_streak = self._overall_win_streak(self.logs)

        cau_info = self.cau_analyzer.analyze(records, loss_streak=loss_streak, win_streak=win_streak)
        tt_m16 = cau_info.get("tt_m16", {})
        boosts = tt_m16.get("family_boosts", {"trend": 1.0, "pattern": 1.0, "markov": 1.0, "reversal": 1.0, "chaos": 1.0, "bayes": 1.0})
        bridge_sig = cau_info.get("bridge_signals", {"p_L": 0.5, "pred_side": "L", "active_bridges": []})

        strat_objs = self.run_all_strategies(seq)
        strat_preds = {k: v["prediction"] for k, v in strat_objs.items()}

        champion_name, scored_map = self.selectChampionStrategy(self.logs)
        champ_pred = strat_preds.get(champion_name) or strat_preds["MARKOV_TRANSITION"]

        anti_rev_info = self._calc_anti_phase_and_reverse_rates(self.logs)

        recovery_mode = bool(
            (tot50 >= 5 and wr50 < 0.45)
            or (tot20 >= 5 and wr20 < 0.40)
            or (loss_streak >= 5)
        )

        strong_1_1 = (cau_info.get("nhom_cau") == "CAU_1_1") and (cau_info.get("conf", 0) >= 0.72)
        reverse_mode = bool(
            not strong_1_1
            and (
                (tot20 >= 20 and wr20 < 0.45)
                or ((anti_rev_info["reverse_win_rate"] - anti_rev_info["normal_win_rate"]) >= 0.15 and tot20 >= 10)
            )
        )

        if recovery_mode:
            weights_cfg = {
                "run": 0.5,
                "pattern": 0.6 if strong_1_1 else 0.4,
                "ema": 0.7,
                "bias": 1.0,
                "hotcold": 0.9,
                "anti_phase": 1.2 if strong_1_1 else 1.5,
                "min_gap": 0.15,
            }
        else:
            weights_cfg = {
                "run": 1.0,
                "pattern": 1.2 if strong_1_1 else 1.0,
                "ema": 1.0,
                "bias": 1.0,
                "hotcold": 1.0,
                "anti_phase": 0.6 if anti_rev_info["wrong_rate_20"] >= 0.55 else 0.0,
                "min_gap": 0.05,
            }

        score_L = 0.0
        score_N = 0.0

        champ_weight = 1.5 if not recovery_mode else 1.1
        if champ_pred == "L":
            score_L += champ_weight
        else:
            score_N += champ_weight

        for s_name in ("RUN_BREAK", "RUN_FOLLOW"):
            w_run = 0.6 * weights_cfg["run"] * boosts.get("trend", 1.0)
            if strat_preds[s_name] == "L":
                score_L += w_run
            else:
                score_N += w_run

        w_pat = 0.6 * weights_cfg["pattern"] * boosts.get("pattern", 1.0)
        if strat_preds["ALTERNATING_PATTERN"] == "L":
            score_L += w_pat
        else:
            score_N += w_pat

        if cau_info["du_doan"] == "L":
            score_L += 0.65 * weights_cfg["pattern"] * boosts.get("pattern", 1.0)
        else:
            score_N += 0.65 * weights_cfg["pattern"] * boosts.get("pattern", 1.0)

        w_mk = 0.7 * weights_cfg["ema"] * boosts.get("markov", 1.0)
        if strat_preds["MARKOV_TRANSITION"] == "L":
            score_L += w_mk
        else:
            score_N += w_mk

        for s_name in ("BIAS_MEAN_REVERSION", "BIAS_MOMENTUM"):
            w_b = 0.5 * weights_cfg["bias"] * boosts.get("bayes", 1.0)
            if strat_preds[s_name] == "L":
                score_L += w_b
            else:
                score_N += w_b

        # Tín hiệu từ bộ cầu / chu kỳ / công thức ngầm
        if bridge_sig["pred_side"] == "L":
            score_L += 0.45 * boosts.get("pattern", 1.0)
        else:
            score_N += 0.45 * boosts.get("pattern", 1.0)

        w20_seq = seq[-20:]
        hot_ratio_L = (w20_seq.count("L") / len(w20_seq)) if w20_seq else 0.5
        hot_pred = "N" if hot_ratio_L >= 0.55 else ("L" if hot_ratio_L <= 0.45 else champ_pred)
        w_hc = 0.5 * weights_cfg["hotcold"] * boosts.get("reversal", 1.0)
        if hot_pred == "L":
            score_L += w_hc
        else:
            score_N += w_hc

        if anti_rev_info["wrong_rate_20"] >= 0.55 and weights_cfg["anti_phase"] > 0:
            score_L += anti_rev_info["anti_lon"] * weights_cfg["anti_phase"]
            score_N += anti_rev_info["anti_nho"] * weights_cfg["anti_phase"]

        # Cân bằng kết quả dự đoán: nếu 20 dự đoán gần nhất lệch quá 70/30 thì bù nhẹ chiều ngược lại
        recent_preds = [
            r.get("final_prediction") for r in self.logs[-20:]
            if r.get("final_prediction") in ("L", "N")
        ]
        balanced_applied = False
        if len(recent_preds) >= 8:
            pred_l_ratio = recent_preds.count("L") / len(recent_preds)
            if pred_l_ratio >= 0.70 and score_L > score_N:
                score_N += (pred_l_ratio - 0.60) * 1.6
                balanced_applied = True
            elif pred_l_ratio <= 0.30 and score_N > score_L:
                score_L += (0.40 - pred_l_ratio) * 1.6
                balanced_applied = True

        total_score = max(1e-6, score_L + score_N)
        gap = abs(score_L - score_N) / total_score

        forced_prediction = gap < weights_cfg["min_gap"]
        base_pred = champ_pred if forced_prediction else ("L" if score_L >= score_N else "N")

        final_code = opposite_code(base_pred) if reverse_mode else base_pred
        if final_code not in ("L", "N"):
            final_code = "L" if len(seq) % 2 == 0 else "N"

        if recovery_mode and reverse_mode:
            engine_mode = "Recovery + Reverse Mode"
        elif recovery_mode:
            engine_mode = "Recovery Mode"
        elif reverse_mode:
            engine_mode = "Reverse Mode"
        elif forced_prediction:
            engine_mode = "Forced Prediction"
        elif balanced_applied:
            engine_mode = "Balanced Mode"
        else:
            engine_mode = "Normal"

        champ_info = scored_map.get(champion_name, {})
        c_s20 = champ_info.get("stats_20", {"win_rate": 0.5, "total": 0})
        c_s50 = champ_info.get("stats_50", {"win_rate": 0.5, "total": 0})
        c_wr20 = c_s20.get("win_rate", 0.5)
        c_wr50 = c_s50.get("win_rate", 0.5)
        c_tot20 = c_s20.get("total", 0)
        c_streak = champ_info.get("loss_streak", 0)

        model_confidence = (
            50.0
            + max(0.0, c_wr20 - 0.50) * 100.0
            + max(0.0, c_wr50 - 0.50) * 50.0
        )

        if c_tot20 < 10:
            model_confidence -= 5.0
        if c_streak >= 3:
            model_confidence -= 8.0
        if c_tot20 > 0 and c_wr20 < 0.48:
            model_confidence -= 8.0
        if c_s50.get("total", 0) > 0 and c_wr50 < 0.50:
            model_confidence -= 5.0
        if recovery_mode:
            model_confidence -= 6.0

        model_confidence = clamp(model_confidence, 45.0, 75.0)

        recent_wr_for_disp = wr20 if tot20 > 0 else c_wr20
        if (tot20 >= 5 and recent_wr_for_disp < 0.45) or recovery_mode:
            display_conf = min(58.0, model_confidence + 2.0)
        else:
            if model_confidence < 55:
                display_conf = min(58.0, model_confidence + 3.0)
            elif model_confidence < 65:
                display_conf = min(68.0, model_confidence + 5.0)
            else:
                display_conf = min(78.0, model_confidence + 6.0)

        display_conf = min(78.0, round(display_conf, 1))

        eff_wr = wr20 if tot20 >= 5 else c_wr20
        if recovery_mode:
            status_label = "NGUY HIỂM" if eff_wr < 0.35 else "YẾU"
        elif model_confidence >= 65 and c_wr20 >= 0.55 and eff_wr >= 0.50:
            status_label = "MẠNH"
        elif model_confidence >= 58 and eff_wr >= 0.48:
            status_label = "TRUNG BÌNH"
        elif model_confidence >= 50:
            status_label = "YẾU"
        else:
            status_label = "NGUY HIỂM"

        if c_tot20 < 10 and status_label in ("MẠNH", "TRUNG BÌNH"):
            status_label = "YẾU"

        prob_L_pct = round(display_conf if final_code == "L" else (100.0 - display_conf), 1)
        prob_N_pct = round(100.0 - prob_L_pct, 1)

        chot = code_to_label(final_code)
        chot_chi_tiet = mo_ta_lon_nho_chi_tiet(final_code)

        self.record_prediction_for_round(round_id, final_code, champion_name, strat_preds)

        return {
            "chot_cuoi": chot,
            "chot_chi_tiet": chot_chi_tiet,
            "ma_chot": final_code,
            "tin_cay": display_conf,
            "model_confidence": round(model_confidence, 1),
            "display_confidence": display_conf,
            "status_danh_gia": status_label,
            "engine_mode": engine_mode,
            "champion_strategy": champion_name,
            "recovery_mode": recovery_mode,
            "reverse_mode": reverse_mode,
            "anti_lon": anti_rev_info["anti_lon"],
            "anti_nho": anti_rev_info["anti_nho"],
            "anti_tai": anti_rev_info["anti_tai"],
            "anti_xiu": anti_rev_info["anti_xiu"],
            "normal_win_rate": anti_rev_info["normal_win_rate"],
            "reverse_win_rate": anti_rev_info["reverse_win_rate"],
            "prob_L": prob_L_pct,
            "prob_N": prob_N_pct,
            "win_1_8": win_1_8,
            "real_kb": self.store.query_real_pattern(seq),
            "cau_info": cau_info,
            "strategies": strat_objs,
            "weights_cfg": weights_cfg,
            "_debug_strategy_rankings": scored_map,
        }


# ==========================================
# 5. TRẠNG THÁI SHARED & VÒNG LẶP CHẠY NỀN 24/7
# ==========================================
store = RealDataStore1000(REAL_DB_FILE)
engine = AdvancedMultiStrategyEngine(store, STRATEGY_LOG_FILE)

STATE_LOCK = threading.Lock()
LIVE_STATE = {
    "trang_thai_hoc": f"{len(store.records)}/{MIN_LEARN_RECORDS} phiên thật",
    "phien_ke_tiep": {},
    "ket_qua_gan_nhat": {},
    "thong_ke_thang_thua": {
        "tong_thang": 0,
        "tong_thua": 0,
    },
    "thong_bao_tach_roi": {
        "thong_bao_1_ket_qua": "",
        "thong_bao_2_thang_thua": "Tổng thắng: 0 | Tổng thua: 0",
        "thong_bao_3_phien_ke_tiep": f"Đang học dữ liệu thật: {len(store.records)}/{MIN_LEARN_RECORDS} phiên (Chưa mở phân tích)",
    },
}


def background_worker():
    last_current_issue = None
    last_prediction = None
    win_count = 0
    lose_count = 0

    while True:
        try:
            current_info, latest_items = fetch_current_and_latest()
            cur_issue = current_info.get("current_issue", "")
            new_real_rows = store.add_new_real_records(latest_items)
            total_real = len(store.records)

            for row in new_real_rows:
                actual_code = row["ma_cau"]
                engine.settle_round_actual(row["ma_phien"], actual_code)

                tb1 = f"Phiên {row['ma_phien']}: {row['ket_qua']} -> {row['lon_nho_chi_tiet']}"

                with STATE_LOCK:
                    tb2 = LIVE_STATE["thong_bao_tach_roi"]["thong_bao_2_thang_thua"]

                if last_prediction and last_prediction["issue"] == row["ma_phien"]:
                    pred_code = last_prediction["code"]
                    if actual_code == pred_code:
                        win_count += 1
                    else:
                        lose_count += 1

                    tb2 = f"Tổng thắng: {win_count} | Tổng thua: {lose_count}"

                    with STATE_LOCK:
                        LIVE_STATE["thong_ke_thang_thua"] = {
                            "tong_thang": win_count,
                            "tong_thua": lose_count,
                        }

                with STATE_LOCK:
                    LIVE_STATE["trang_thai_hoc"] = f"{total_real}/{MIN_LEARN_RECORDS} phiên thật"
                    LIVE_STATE["ket_qua_gan_nhat"] = row
                    LIVE_STATE["thong_bao_tach_roi"]["thong_bao_1_ket_qua"] = tb1
                    LIVE_STATE["thong_bao_tach_roi"]["thong_bao_2_thang_thua"] = tb2

            if cur_issue and cur_issue != last_current_issue:
                last_current_issue = cur_issue

                if not store.is_ready_to_predict():
                    wait_msg = (
                        f"Phiên kế tiếp: {cur_issue}\n"
                        f"Trạng thái: Đang học dữ liệu thật ({total_real}/{MIN_LEARN_RECORDS} phiên) - Đủ 30 phiên sẽ bắt đầu phân tích"
                    )
                    with STATE_LOCK:
                        LIVE_STATE["trang_thai_hoc"] = f"{total_real}/{MIN_LEARN_RECORDS} phiên thật"
                        LIVE_STATE["phien_ke_tiep"] = {
                            "ma_phien": cur_issue,
                            "trang_thai": "DANG_HOC_DU_LIEU",
                            "da_hoc": f"{total_real}/{MIN_LEARN_RECORDS}",
                        }
                        LIVE_STATE["thong_bao_tach_roi"]["thong_bao_3_phien_ke_tiep"] = wait_msg
                    last_prediction = None
                else:
                    pred = engine.evaluate_next_round(cur_issue)
                    cau = pred["cau_info"]
                    tt_label = cau.get("tt_m16", {}).get("label", cau["dang_cau"])

                    tb3 = (
                        f"Phiên kế tiếp: {cur_issue}\n"
                        f"Dự đoán: {pred['chot_chi_tiet']}\n"
                        f"Tỉ lệ: {pred['tin_cay']}% | Mode: {pred['engine_mode']}\n"
                        f"Champion: {pred['champion_strategy']} | Trạng thái: {pred['status_danh_gia']}\n"
                        f"Dạng cầu: {cau['dang_cau']} | {tt_label}"
                    )

                    with STATE_LOCK:
                        LIVE_STATE["trang_thai_hoc"] = f"{total_real}/{MAX_REAL_RECORDS} phiên thật (Sẵn sàng)"
                        LIVE_STATE["phien_ke_tiep"] = {
                            "ma_phien": cur_issue,
                            "bat_dau": current_info.get("current_start", ""),
                            "ket_thuc_du_kien": current_info.get("current_end", ""),
                            "du_doan": pred["chot_cuoi"],
                            "du_doan_chi_tiet": pred["chot_chi_tiet"],
                            "ti_le": f"{pred['tin_cay']}%",
                            "model_confidence": pred["model_confidence"],
                            "display_confidence": pred["display_confidence"],
                            "status": pred["status_danh_gia"],
                            "mode": pred["engine_mode"],
                            "champion_strategy": pred["champion_strategy"],
                            "recovery_mode": pred["recovery_mode"],
                            "reverse_mode": pred["reverse_mode"],
                            "anti_lon": pred["anti_lon"],
                            "anti_nho": pred["anti_nho"],
                            "anti_tai": pred["anti_tai"],
                            "anti_xiu": pred["anti_xiu"],
                            "normal_win_rate": pred["normal_win_rate"],
                            "reverse_win_rate": pred["reverse_win_rate"],
                            "ti_le_chi_tiet": {
                                "lon_5_9": f"{pred['prob_L']}%",
                                "nho_0_4": f"{pred['prob_N']}%",
                            },
                            "dang_cau": cau["dang_cau"],
                            "trang_thai_thi_truong": cau.get("tt_m16", {}),
                            "loai_cau": {
                                "ten_cau": cau["ten_cau"],
                                "dang_cau": cau["dang_cau"],
                                "nhip_cau": cau["nhip_cau"],
                                "bo_loc_chong_loan": cau["trang_thai_cau"],
                                "entropy": cau["entropy"],
                                "chuoi_15_phien": cau["chuoi_15"],
                            },
                            "thong_ke_1_den_8_phien": pred["win_1_8"],
                            "chi_tiet_thuat_toan": {
                                "kho_1000_that": pred["real_kb"],
                                "phan_biet_cau": cau,
                                "chien_thuat": pred["strategies"],
                                "trong_so_che_do": pred["weights_cfg"],
                            },
                            "du_lieu_hoc_that": f"{total_real}/{MAX_REAL_RECORDS}",
                        }
                        LIVE_STATE["thong_bao_tach_roi"]["thong_bao_3_phien_ke_tiep"] = tb3

                    last_prediction = {
                        "issue": cur_issue,
                        "code": pred["ma_chot"],
                    }
        except Exception:
            pass

        time.sleep(POLL_INTERVAL)


threading.Thread(target=background_worker, daemon=True).start()


# ==========================================
# 6. CÁC ENDPOINT API TRẢ VỀ LINK JSON
# ==========================================
@app.route("/", methods=["GET"])
@app.route("/api/predict", methods=["GET"])
def api_predict():
    with STATE_LOCK:
        return jsonify({
            "status": "online",
            "cap_nhat_luc": now_str(),
            "trang_thai_hoc": LIVE_STATE["trang_thai_hoc"],
            "phien_ke_tiep": LIVE_STATE["phien_ke_tiep"],
            "thong_ke_thang_thua": LIVE_STATE["thong_ke_thang_thua"],
            "ket_qua_gan_nhat": LIVE_STATE["ket_qua_gan_nhat"],
            "thong_bao_tach_roi": LIVE_STATE["thong_bao_tach_roi"],
        })


@app.route("/api/history", methods=["GET"])
def api_history():
    return jsonify({
        "tong_so_phien_that": len(store.records),
        "toi_thieu_de_phan_tich": MIN_LEARN_RECORDS,
        "du_lieu_30_phien_gan_nhat": store.records[-30:],
        "locked_champion": engine.locked_champion,
        "so_log_chien_thuat": len(engine.logs),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)