#!/usr/bin/env python3
"""NAVIX server-side scanner.

Computes the exact NAVIX signal engine (Bollinger 20/2, ADX 14 Wilder
+DI/-DI, CCI 20, ATR 14 Wilder) on the last CLOSED 30-minute candle for
exactly 7 symbols and writes signals.json for the app. This is a faithful
port of the Dart engine in lib/core/{indicators,signal_engine,models}.dart
and the Cairo session rules in lib/core/data_service.dart.

Data: Yahoo Finance chart API (no key). If TWELVE_DATA_API_KEY_PRIMARY
and/or TWELVE_DATA_API_KEY_BACKUP are set in the environment (server-side
secrets only, never printed), Twelve Data time_series is used instead.
No fake/demo data: a symbol that cannot be fetched or evaluated is
published as {"symbol": ..., "error": "<arabic message>"} and the other
symbols continue.

Usage: python3 scanner.py [output_path]   (default: signals.json)
Stdlib only.
"""

import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

# ------------------------------------------------------------------- symbols
# Exactly the 7 locked symbols, in locked order (models.dart kSymbols).
# decimals mirror SymbolInfo.decimals (used in check-reason formatting).
SYMBOLS = [
    {"symbol": "XAU/USD", "priority": True, "decimals": 2, "yahoo": "GC=F"},
    {"symbol": "WTI/USD", "priority": True, "decimals": 2, "yahoo": "CL=F"},
    {"symbol": "GBP/JPY", "priority": True, "decimals": 3, "yahoo": "GBPJPY=X"},
    {"symbol": "USD/JPY", "priority": True, "decimals": 3, "yahoo": "USDJPY=X"},
    {"symbol": "GBP/USD", "priority": False, "decimals": 4, "yahoo": "GBPUSD=X"},
    {"symbol": "EUR/USD", "priority": False, "decimals": 4, "yahoo": "EURUSD=X"},
    {"symbol": "USD/CAD", "priority": False, "decimals": 4, "yahoo": "USDCAD=X"},
]

INTERVAL_SECONDS = {"15min": 15 * 60, "30min": 30 * 60, "1h": 60 * 60}
# Yahoo interval/range per app interval; ranges give well over 120 closed
# 30m candles (10d of 30m is ~420-480 bars) and enough 15m/1h history.
YAHOO_PARAMS = {
    "15min": ("15m", "10d"),
    "30min": ("30m", "10d"),
    "1h": ("60m", "1mo"),
}
MAX_CANDLES = 300  # Dart data service caps closed candles at the latest 300.

KIND_ARABIC = {"buy": "شراء", "sell": "بيع", "wait": "انتظار", "noTrade": "لا تدخل"}


class Candle:
    __slots__ = ("epoch", "open", "high", "low", "close")

    def __init__(self, epoch, open_, high, low, close):
        self.epoch = int(epoch)  # candle open time, UTC epoch seconds
        self.open = float(open_)
        self.high = float(high)
        self.low = float(low)
        self.close = float(close)

    @property
    def range(self):
        return self.high - self.low

    @property
    def bullish(self):
        return self.close >= self.open


# --------------------------------------------------------------- Cairo rules
# Mirror of data_service.dart: Egypt UTC+2, UTC+3 during DST (last Friday
# of April to last Thursday of October).

def _last_weekday_of_month(year, month, weekday):
    """weekday: Monday=0 .. Sunday=6 (Python convention)."""
    if month == 12:
        d = datetime(year + 1, 1, 1, tzinfo=timezone.utc) - timedelta(days=1)
    else:
        d = datetime(year, month + 1, 1, tzinfo=timezone.utc) - timedelta(days=1)
    while d.weekday() != weekday:
        d -= timedelta(days=1)
    return d.day


def cairo_offset_hours(utc_dt):
    u = utc_dt.astimezone(timezone.utc)
    last_friday_april = _last_weekday_of_month(u.year, 4, 4)  # Friday
    last_thursday_october = _last_weekday_of_month(u.year, 10, 3)  # Thursday
    dst_start = datetime(u.year, 4, last_friday_april, tzinfo=timezone.utc) - timedelta(hours=2)
    dst_end = datetime(u.year, 10, last_thursday_october, 21, tzinfo=timezone.utc)
    return 3 if dst_start <= u < dst_end else 2


def cairo_now(utc_dt):
    """Cairo wall clock as a naive datetime (display/session logic only)."""
    u = utc_dt.astimezone(timezone.utc)
    return (u + timedelta(hours=cairo_offset_hours(u))).replace(tzinfo=None)


def is_weekend_cairo(utc_dt):
    return cairo_now(utc_dt).weekday() in (5, 6)  # Saturday, Sunday


def current_session_arabic(utc_dt):
    """Asia 01-09, London 09-16, America 16-24 Cairo; weekend/else closed."""
    cairo = cairo_now(utc_dt)
    if cairo.weekday() in (5, 6):
        return "مغلق"
    hour = cairo.hour
    if 1 <= hour < 9:
        return "آسيا"
    if 9 <= hour < 16:
        return "لندن"
    if hour >= 16:
        return "أمريكا"
    return "مغلق"


# ---------------------------------------------------------------- indicators
# Faithful port of indicators.dart. Series are aligned to the input;
# entries are None until enough data exists.

def bollinger(closes, period=20, deviation=2):
    n = len(closes)
    upper = [None] * n
    middle = [None] * n
    lower = [None] * n
    if period <= 0 or n < period:
        return upper, middle, lower
    window_sum = 0.0
    for i in range(n):
        window_sum += closes[i]
        if i >= period:
            window_sum -= closes[i - period]
        if i < period - 1:
            continue
        mean = window_sum / period
        squared = 0.0
        for j in range(i - period + 1, i + 1):
            d = closes[j] - mean
            squared += d * d
        sd = math.sqrt(squared / period)  # population stdev, per spec
        middle[i] = mean
        upper[i] = mean + deviation * sd
        lower[i] = mean - deviation * sd
    return upper, middle, lower


def _true_range(candles, i):
    c = candles[i]
    prev_close = candles[i - 1].close
    return max(c.high - c.low,
               max(abs(c.high - prev_close), abs(c.low - prev_close)))


def adx_wilder(candles, period=14):
    """ADX/+DI/-DI, Wilder smoothing. +DI/-DI from index `period`,
    ADX from index `2*period-1` (mean of first `period` DX, then Wilder)."""
    n = len(candles)
    adx = [None] * n
    plus_di = [None] * n
    minus_di = [None] * n
    if period <= 0 or n <= period:
        return adx, plus_di, minus_di

    tr = [0.0] * n
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        tr[i] = _true_range(candles, i)
        up = candles[i].high - candles[i - 1].high
        down = candles[i - 1].low - candles[i].low
        plus_dm[i] = up if (up > down and up > 0) else 0.0
        minus_dm[i] = down if (down > up and down > 0) else 0.0

    smooth_tr = sum(tr[1:period + 1])
    smooth_plus = sum(plus_dm[1:period + 1])
    smooth_minus = sum(minus_dm[1:period + 1])

    dx = [None] * n
    for i in range(period, n):
        if i > period:
            smooth_tr = smooth_tr - smooth_tr / period + tr[i]
            smooth_plus = smooth_plus - smooth_plus / period + plus_dm[i]
            smooth_minus = smooth_minus - smooth_minus / period + minus_dm[i]
        p_di = 0.0 if smooth_tr == 0 else 100 * smooth_plus / smooth_tr
        m_di = 0.0 if smooth_tr == 0 else 100 * smooth_minus / smooth_tr
        plus_di[i] = p_di
        minus_di[i] = m_di
        di_sum = p_di + m_di
        dx[i] = 0.0 if di_sum == 0 else 100 * abs(p_di - m_di) / di_sum

    first_adx = 2 * period - 1
    if n > first_adx:
        current = sum(dx[i] or 0.0 for i in range(period, first_adx + 1)) / period
        adx[first_adx] = current
        for i in range(first_adx + 1, n):
            current = ((current * (period - 1)) + (dx[i] or 0.0)) / period
            adx[i] = current
    return adx, plus_di, minus_di


def cci(candles, period=20):
    """CCI on typical price, constant 0.015, first value at period-1."""
    n = len(candles)
    result = [None] * n
    if period <= 0 or n < period:
        return result
    typical = [(c.high + c.low + c.close) / 3 for c in candles]
    window_sum = 0.0
    for i in range(n):
        window_sum += typical[i]
        if i >= period:
            window_sum -= typical[i - period]
        if i < period - 1:
            continue
        mean = window_sum / period
        deviation_sum = sum(abs(typical[j] - mean)
                            for j in range(i - period + 1, i + 1))
        mean_deviation = deviation_sum / period
        result[i] = 0.0 if mean_deviation == 0 else \
            (typical[i] - mean) / (0.015 * mean_deviation)
    return result


def atr_wilder(candles, period=14):
    """ATR Wilder: first value at index `period` (mean TR of 1..period)."""
    n = len(candles)
    result = [None] * n
    if period <= 0 or n <= period:
        return result
    current = sum(_true_range(candles, i) for i in range(1, period + 1)) / period
    result[period] = current
    for i in range(period + 1, n):
        current = ((current * (period - 1)) + _true_range(candles, i)) / period
        result[i] = current
    return result


# ------------------------------------------------------------- signal engine
# Faithful port of signal_engine.dart evaluateSignal().

SETUP_NAME = {
    "breakout": "كسر ترند",
    "pullback": "تصحيح لخط النص",
    "rangeReversal": "ارتداد عرضي",
}
SETUP_ENTRY_LABEL = {
    "breakout": "تأكيد كسر",
    "pullback": "تأكيد تصحيح",
    "rangeReversal": "ارتداد من الحد",
}


def _num(v, digits=1):
    return f"{v:.{digits}f}"


def evaluate_signal(info, closed_candles, usd_cad_result=None):
    """Evaluate the last closed candle. None if < 60 candles / warm-up."""
    if len(closed_candles) < 60:
        return None
    last = len(closed_candles) - 1
    candle = closed_candles[last]

    bb_upper, bb_middle, bb_lower = bollinger([c.close for c in closed_candles])
    adx_series, plus_series, minus_series = adx_wilder(closed_candles)
    cci_series = cci(closed_candles)
    atr_series = atr_wilder(closed_candles)

    upper, middle, lower = bb_upper[last], bb_middle[last], bb_lower[last]
    adx, adx_prev = adx_series[last], adx_series[last - 1]
    plus_di, minus_di = plus_series[last], minus_series[last]
    cci_value, cci_prev = cci_series[last], cci_series[last - 1]
    atr = atr_series[last]
    if None in (upper, middle, lower, adx, adx_prev, plus_di, minus_di,
                cci_value, cci_prev, atr):
        return None

    close = candle.close
    adx_rising = adx > adx_prev
    adx_falling = adx < adx_prev
    buy = plus_di > minus_di  # candidate direction from DI dominance only

    band_width = upper - lower
    percent_b = 0.5 if band_width == 0 else (close - lower) / band_width
    bandwidth = 0.0 if middle == 0 else band_width / middle

    # Regime
    exhausted = adx > 40 and adx_falling
    if exhausted:
        regime = "ترند مستهلك"
    elif adx < 20:
        regime = "عرضي"
    elif adx <= 25 and adx_rising:
        regime = "ترند بيبدأ"
    elif adx > 25 and adx_rising:
        regime = "ترند قوي"
    else:
        regime = "ترند بيضعف"

    # Setup detection (candidate direction only, exact thresholds)
    setup = None
    if buy:
        if adx > 22 and adx_rising and close > upper \
                and candle.range > atr and cci_value < 150:
            setup = "breakout"
        elif adx > 25 and candle.low <= middle * 1.001 and close > middle \
                and candle.bullish and -50 <= cci_value <= 80:
            setup = "pullback"
        elif adx < 20 and candle.low <= lower and close > lower \
                and cci_prev < -100 and cci_value > cci_prev:
            setup = "rangeReversal"
    else:
        if adx > 22 and adx_rising and close < lower \
                and candle.range > atr and cci_value > -150:
            setup = "breakout"
        elif adx > 25 and candle.high >= middle * 0.999 and close < middle \
                and not candle.bullish and -80 <= cci_value <= 50:
            setup = "pullback"
        elif adx < 20 and candle.high >= upper and close < upper \
                and cci_prev > 100 and cci_value < cci_prev:
            setup = "rangeReversal"
    if exhausted and setup != "rangeReversal":
        setup = None

    # Middle zone: no trade whatever the score says.
    middle_zone = 0.35 <= percent_b <= 0.65 and adx < 25
    if middle_zone:
        setup = None

    if buy:
        pullback_location = candle.low <= middle * 1.001 \
            and close > middle and candle.bullish
    else:
        pullback_location = candle.high >= middle * 0.999 \
            and close < middle and not candle.bullish

    # The 5 checks
    di_gap = abs(plus_di - minus_di)
    check1 = di_gap >= 2
    if setup == "breakout":
        check2 = adx > 22 and adx_rising
    elif setup == "pullback":
        check2 = adx > 25
    elif setup == "rangeReversal":
        check2 = adx < 20
    else:
        check2 = (adx > 25 and adx_rising) or adx < 20
    check3 = (not middle_zone) and \
        (percent_b >= 0.65 or percent_b <= 0.35 or pullback_location)
    check4 = candle.range > atr
    check5 = cci_value < 150 if buy else cci_value > -150

    direction_word = "صاعد" if buy else "هابط"
    adx_dir = "صاعد" if adx_rising else ("هابط" if adx_falling else "ثابت")
    decimals = info["decimals"]
    if middle_zone:
        check3_reason = (f"السعر في المنطقة الوسطى من البولينجر "
                         f"(%B {_num(percent_b * 100, 0)}%) وADX أقل من 25 — لا مكان لصفقة")
    elif check3:
        extra = " مع تأكيد من خط النص" if (
            pullback_location and 0.35 < percent_b < 0.65) else ""
        check3_reason = (f"المكان واضح على البولينجر "
                         f"(%B {_num(percent_b * 100, 0)}%){extra}")
    else:
        check3_reason = (f"السعر في المنطقة الوسطى من البولينجر "
                         f"(%B {_num(percent_b * 100, 0)}%) بدون تأكيد تصحيح من خط النص")
    checks = [
        {"label": "اتجاه DI", "passed": check1, "reason":
            f"+DI {_num(plus_di)} مقابل -DI {_num(minus_di)} — الاتجاه {direction_word} بفارق {_num(di_gap)} نقطة"
            if check1 else
            f"+DI {_num(plus_di)} مقابل -DI {_num(minus_di)} — الفارق {_num(di_gap)} نقطة أقل من نقطتين، الاتجاه غير محسوم"},
        {"label": "قوة ADX", "passed": check2, "reason":
            f"ADX {_num(adx)} ({adx_dir}) — {regime} ومتوافق مع الإعداد"
            if check2 else
            f"ADX {_num(adx)} ({adx_dir}) — {regime}، لا يطابق شروط الإعداد"},
        {"label": "المكان على البولينجر", "passed": check3,
         "reason": check3_reason},
        {"label": "قوة الشمعة مقابل ATR", "passed": check4, "reason":
            f"مدى الشمعة {_num(candle.range, decimals)} أكبر من ATR {_num(atr, decimals)} — حركة قوية"
            if check4 else
            f"مدى الشمعة {_num(candle.range, decimals)} لا يتجاوز ATR {_num(atr, decimals)} — حركة ضعيفة"},
        {"label": "توقيت CCI", "passed": check5, "reason":
            f"CCI {_num(cci_value, 0)} — التوقيت مقبول لاتجاه {'الشراء' if buy else 'البيع'}"
            if check5 else
            f"CCI {_num(cci_value, 0)} — تشبع ضد توقيت {'الشراء (فوق 150)' if buy else 'البيع (تحت -150)'} " .strip()},
    ]

    score = sum(1 for c in checks if c["passed"])
    if middle_zone and score > 3:
        score = 3

    # Squeeze: bandwidth in the lowest quartile of the last 60 values.
    bandwidths = [(bb_upper[i] - bb_lower[i]) / bb_middle[i]
                  for i in range(last + 1)
                  if bb_upper[i] is not None and bb_middle[i] not in (None, 0)
                  and bb_lower[i] is not None]
    squeeze = False
    if bandwidths:
        recent = bandwidths[-60:]
        quartile = sorted(recent)[len(recent) // 4]
        squeeze = bandwidth <= quartile

    # WTI / USD-CAD correlation
    correlation_warning = None
    if info["symbol"] == "WTI/USD" and usd_cad_result is not None:
        cad_sell = usd_cad_result["minusDi"] > usd_cad_result["plusDi"]
        cad_buy = usd_cad_result["plusDi"] > usd_cad_result["minusDi"]
        if buy and cad_sell:
            correlation_warning = \
                "تأكيد إيجابي: الدولار/كندي في اتجاه هابط معاكس — يدعم صعود النفط"
        elif not buy and cad_buy:
            correlation_warning = \
                "تأكيد إيجابي: الدولار/كندي في اتجاه صاعد معاكس — يدعم هبوط النفط"
        elif (buy and cad_buy) or (not buy and cad_sell):
            correlation_warning = \
                "تحذير: الدولار/كندي في نفس الاتجاه — تأكيد ضعيف"

    # Decision
    plan = None
    missing_condition = ""

    def first_failed_reason():
        for c in checks:
            if not c["passed"]:
                return f"الشرط الناقص: {c['label']} — {c['reason']}"
        return ("لا يوجد إعداد مكتمل (كسر ترند / تصحيح لخط النص / ارتداد عرضي) "
                "رغم تحقق الشروط")

    if middle_zone:
        kind = "noTrade"
        missing_condition = ("السعر في المنطقة الوسطى من البولينجر وADX أقل من 25 — "
                             "انتظر وصول السعر لحد من حدود البولينجر أو قيام ترند واضح")
    elif score >= 4 and setup is not None:
        entry = close
        swing_window = closed_candles[-5:]
        if buy:
            swing_low = min(c.low for c in swing_window)
            stop_loss = min(entry - 1.5 * atr, swing_low - 0.1 * atr)
        else:
            swing_high = max(c.high for c in swing_window)
            stop_loss = max(entry + 1.5 * atr, swing_high + 0.1 * atr)
        sign = 1 if buy else -1
        candidate = {
            "entry": entry,
            "stopLoss": stop_loss,
            "tp1": entry + sign * 1.5 * atr,
            "tp2": entry + sign * 2.5 * atr,
            "tp3": entry + sign * 4 * atr,
            "entryLabel": SETUP_ENTRY_LABEL[setup],
        }
        risk = abs(entry - stop_loss)
        rr_tp1 = 0 if risk == 0 else abs(candidate["tp1"] - entry) / risk
        if rr_tp1 < 1:
            kind = "wait"
            missing_condition = ("العائد مقابل المخاطرة للهدف الأول أقل من 1 — "
                                 "وقف الخسارة بعيد (خلف قاع/قمة آخر 5 شموع)، "
                                 "انتظر مكان دخول أقرب")
        else:
            kind = "buy" if buy else "sell"
            plan = candidate
    elif score >= 3:
        kind = "wait"
        missing_condition = first_failed_reason()
    else:
        kind = "noTrade"
        missing_condition = first_failed_reason()

    setup_name = SETUP_NAME[setup] if setup else "لا يوجد إعداد"
    explanation = (
        f"سبب الإشارة: {setup_name} — {regime}، "
        f"ADX {_num(adx)} ({adx_dir})، "
        f"+DI {_num(plus_di)} مقابل -DI {_num(minus_di)}، "
        f"المكان على البولينجر %B {_num(percent_b * 100, 0)}%، "
        f"CCI {_num(cci_value, 0)}"
        f"{'، والبولينجر في حالة انضغاط (Squeeze)' if squeeze else ''}."
    )

    return {
        "close": close,
        "lastClosedEpoch": candle.epoch,
        "bbUpper": upper, "bbMiddle": middle, "bbLower": lower,
        "percentB": percent_b, "bandwidth": bandwidth,
        "adx": adx, "adxPrev": adx_prev,
        "plusDi": plus_di, "minusDi": minus_di,
        "cci": cci_value, "atr": atr,
        "score": score, "kind": kind,
        "setupName": setup_name, "regime": regime,
        "checks": checks, "explanation": explanation,
        "missingCondition": missing_condition,
        "plan": plan, "correlationWarning": correlation_warning,
        "squeeze": squeeze,
    }


# ------------------------------------------------------------------ fetching

class FetchError(Exception):
    """Arabic, user-safe fetch failure (never contains keys or URLs)."""

    def __init__(self, arabic, is_rate_limit=False):
        super().__init__(arabic)
        self.arabic = arabic
        self.is_rate_limit = is_rate_limit


def closed_only(raw, interval, now_epoch):
    """Keep candles with epoch + interval <= now, dedupe, sort, cap 300.

    Candles must sit on the UTC epoch boundary for their interval (as the
    Dart engine assumes). Yahoo appends a final pseudo-bar stamped with
    the last-tick time (e.g. 21:59:56) duplicating the last close; the
    alignment check drops it so it never becomes the "last closed" candle.
    """
    step = INTERVAL_SECONDS[interval]
    by_epoch = {}
    for c in raw:
        if c.epoch % step != 0:
            continue  # off-boundary pseudo-bar, not a real candle
        if c.epoch + step > now_epoch:
            continue  # still forming
        by_epoch[c.epoch] = c
    closed = [by_epoch[k] for k in sorted(by_epoch)]
    return closed[-MAX_CANDLES:]


def _http_get_json(url, timeout=25):
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (NAVIX scanner)",
        "Accept": "application/json",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_yahoo(payload):
    """Yahoo chart JSON -> [Candle], dropping null-OHLC bars."""
    try:
        result = payload["chart"]["result"][0]
        timestamps = result["timestamp"]
        quote = result["indicators"]["quote"][0]
        opens, highs = quote["open"], quote["high"]
        lows, closes = quote["low"], quote["close"]
    except (KeyError, IndexError, TypeError):
        raise FetchError("استجابة غير صالحة من مصدر الأسعار")
    candles = []
    for i, epoch in enumerate(timestamps):
        try:
            o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        except (IndexError, TypeError):
            continue
        if None in (epoch, o, h, l, c):
            continue
        candles.append(Candle(epoch, o, h, l, c))
    return candles


def fetch_yahoo(info, interval):
    y_interval, y_range = YAHOO_PARAMS[interval]
    symbol = urllib.parse.quote(info["yahoo"], safe="")
    last_error = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = (f"https://{host}/v8/finance/chart/{symbol}"
               f"?interval={y_interval}&range={y_range}")
        try:
            candles = parse_yahoo(_http_get_json(url))
            if candles:
                return candles
            last_error = FetchError("لا توجد بيانات متاحة حاليًا لهذا الرمز")
        except FetchError as e:
            last_error = e
        except Exception:
            last_error = FetchError("تعذر الاتصال بمصدر الأسعار — تحقق من الإنترنت")
        time.sleep(1)
    raise last_error


def parse_twelve(payload):
    if not isinstance(payload, dict):
        raise FetchError("استجابة غير صالحة من Twelve Data")
    if payload.get("status") == "error":
        message = str(payload.get("message") or "")
        code = payload.get("code")
        rate = code == 429 or any(s in message.lower() for s in (
            "rate limit", "api credits", "too many requests", "limit reached"))
        raise FetchError(
            "تم الوصول إلى حد طلبات Twelve Data — جارٍ التبديل إلى مفتاح آخر"
            if rate else "خطأ من Twelve Data",
            is_rate_limit=rate)
    values = payload.get("values")
    if not isinstance(values, list) or not values:
        raise FetchError("لا توجد بيانات متاحة من Twelve Data لهذا الرمز")
    candles = []
    for item in values:
        try:
            stamp = str(item["datetime"]).strip().replace(" ", "T")
            if not stamp.endswith("Z"):
                stamp += "Z"
            epoch = int(datetime.strptime(
                stamp, "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc).timestamp())
            candles.append(Candle(epoch, float(item["open"]),
                                  float(item["high"]), float(item["low"]),
                                  float(item["close"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not candles:
        raise FetchError("بيانات Twelve Data غير صالحة لهذا الرمز")
    return candles


def _fetch_twelve_symbol(key, symbol, interval):
    params = urllib.parse.urlencode({
        "symbol": symbol, "interval": interval,
        "outputsize": "300", "timezone": "UTC", "apikey": key,
    })
    try:
        payload = _http_get_json(f"https://api.twelvedata.com/time_series?{params}")
    except urllib.error.HTTPError as e:
        if e.code == 429:
            raise FetchError(
                "تم الوصول إلى حد طلبات Twelve Data — جارٍ التبديل إلى مفتاح آخر",
                is_rate_limit=True)
        raise FetchError("تعذر الاتصال بمصدر الأسعار — تحقق من الإنترنت")
    except Exception:
        raise FetchError("تعذر الاتصال بمصدر الأسعار — تحقق من الإنترنت")
    return parse_twelve(payload)


def fetch_twelve(info, interval, keys):
    """Primary key, then backup; WTI/USD falls back to XTI/USD on
    no-data errors (never on rate limit, which switches key)."""
    last_error = None
    for key in keys:
        try:
            return _fetch_twelve_symbol(key, info["symbol"], interval)
        except FetchError as e:
            last_error = e
            if info["symbol"] == "WTI/USD" and not e.is_rate_limit:
                try:
                    return _fetch_twelve_symbol(key, "XTI/USD", interval)
                except FetchError as e2:
                    last_error = e2
    raise last_error or FetchError("تعذر جلب الأسعار الحقيقية من جميع المزودين")


def twelve_keys_from_env():
    keys = []
    for name in ("TWELVE_DATA_API_KEY_PRIMARY", "TWELVE_DATA_API_KEY_BACKUP"):
        value = (os.environ.get(name) or "").strip()
        if value:
            keys.append(value)
    return keys


def fetch_candles(info, interval, now_epoch, keys=None):
    """Closed candles only, ascending, latest 300. Raises FetchError."""
    if keys is None:
        keys = twelve_keys_from_env()
    raw = fetch_twelve(info, interval, keys) if keys else fetch_yahoo(info, interval)
    closed = closed_only(raw, interval, now_epoch)
    if not closed:
        raise FetchError("لا توجد شموع مغلقة متاحة حاليًا لهذا الرمز")
    return closed


# ------------------------------------------------------------------- payload

def _iso_z(epoch):
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def _round6(value):
    return round(float(value), 6)


def _candle_rows(candles, limit):
    return [[c.epoch, _round6(c.open), _round6(c.high),
             _round6(c.low), _round6(c.close)] for c in candles[-limit:]]


def _trend_1h(candles_1h):
    """app_state.dart strings from last 1h +DI/-DI, or None."""
    if not candles_1h:
        return None
    _, plus_series, minus_series = adx_wilder(candles_1h)
    plus = next((v for v in reversed(plus_series) if v is not None), None)
    minus = next((v for v in reversed(minus_series) if v is not None), None)
    if plus is None or minus is None:
        return None
    return "صاعد (+DI أكبر من -DI)" if plus > minus else "هابط (-DI أكبر من +DI)"


def build_payload(now_utc=None, fetch=None):
    """Full signals.json payload. `fetch(info, interval, now_epoch)` is
    injectable for tests; defaults to the real provider fetch."""
    now_utc = now_utc or datetime.now(timezone.utc)
    now_epoch = int(now_utc.timestamp())
    keys = twelve_keys_from_env()
    if fetch is None:
        def fetch(info, interval, epoch):
            return fetch_candles(info, interval, epoch, keys=keys)

    # USD/CAD first so WTI can use it for the correlation check.
    order = [s for s in SYMBOLS if s["symbol"] == "USD/CAD"] + \
            [s for s in SYMBOLS if s["symbol"] != "USD/CAD"]
    entries = {}
    usd_cad_result = None

    for info in order:
        symbol = info["symbol"]
        try:
            candles_30 = fetch(info, "30min", now_epoch)
        except FetchError as e:
            entries[symbol] = {"symbol": symbol, "error": e.arabic}
            continue
        except Exception:
            entries[symbol] = {"symbol": symbol,
                               "error": "حدث خطأ أثناء جلب البيانات، حاول مرة أخرى."}
            continue

        result = evaluate_signal(
            info, candles_30,
            usd_cad_result=usd_cad_result if symbol == "WTI/USD" else None)
        if result is None:
            entries[symbol] = {
                "symbol": symbol,
                "error": "بيانات غير كافية لحساب المؤشرات بعد، انتظر اكتمال الشموع.",
            }
            continue
        if symbol == "USD/CAD":
            usd_cad_result = result

        # Extras/chart candles: failure here never fails the symbol.
        candles_15, candles_1h = [], []
        try:
            candles_15 = fetch(info, "15min", now_epoch)
        except Exception:
            candles_15 = []
        try:
            candles_1h = fetch(info, "1h", now_epoch)
        except Exception:
            candles_1h = []

        extra15 = None
        if info["priority"] and candles_15:
            r15 = evaluate_signal(info, candles_15)
            if r15 is not None:
                extra15 = f"{KIND_ARABIC[r15['kind']]} ({r15['score']}/5)"

        plan = result["plan"]
        entries[symbol] = {
            "symbol": symbol,
            "close": _round6(result["close"]),
            "lastClosedCandleTimeUtc": _iso_z(result["lastClosedEpoch"]),
            "bbUpper": _round6(result["bbUpper"]),
            "bbMiddle": _round6(result["bbMiddle"]),
            "bbLower": _round6(result["bbLower"]),
            "percentB": _round6(result["percentB"]),
            "bandwidth": _round6(result["bandwidth"]),
            "adx": _round6(result["adx"]),
            "adxPrev": _round6(result["adxPrev"]),
            "plusDi": _round6(result["plusDi"]),
            "minusDi": _round6(result["minusDi"]),
            "cci": _round6(result["cci"]),
            "atr": _round6(result["atr"]),
            "score": result["score"],
            "kind": result["kind"],
            "setupName": result["setupName"],
            "regime": result["regime"],
            "checks": result["checks"],
            "explanation": result["explanation"],
            "missingCondition": result["missingCondition"],
            "plan": None if plan is None else {
                "entry": _round6(plan["entry"]),
                "stopLoss": _round6(plan["stopLoss"]),
                "tp1": _round6(plan["tp1"]),
                "tp2": _round6(plan["tp2"]),
                "tp3": _round6(plan["tp3"]),
                "entryLabel": plan["entryLabel"],
            },
            "correlationWarning": result["correlationWarning"],
            "squeeze": result["squeeze"],
            "extra15": extra15,
            "trend1h": _trend_1h(candles_1h),
            "candles": {
                "15min": _candle_rows(candles_15, 80),
                "30min": _candle_rows(candles_30, 120),
                "1h": _candle_rows(candles_1h, 80),
            },
        }

    session = current_session_arabic(now_utc)
    return {
        "version": 1,
        "generatedAtUtc": _iso_z(now_epoch),
        "generatedAtCairo": cairo_now(now_utc).strftime("%Y-%m-%d %H:%M"),
        "source": "Twelve Data" if keys else "Yahoo Finance",
        "sourceNote": ("البيانات من Twelve Data" if keys else
                       "الذهب والنفط من العقود الآجلة وقد يختلفان قليلًا عن السعر الفوري"),
        "marketOpen": session != "مغلق",
        "sessionArabic": session,
        "symbols": [entries[s["symbol"]] for s in SYMBOLS],
    }


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    output_path = argv[0] if argv else "signals.json"
    payload = build_payload()
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"NAVIX signals -> {output_path} "
          f"({len(text.encode('utf-8'))} bytes) "
          f"source={payload['source']} session={payload['sessionArabic']} "
          f"marketOpen={payload['marketOpen']} "
          f"generatedAtUtc={payload['generatedAtUtc']} "
          f"cairo={payload['generatedAtCairo']}")
    ok = 0
    for entry in payload["symbols"]:
        if "error" in entry:
            print(f"  {entry['symbol']}: ERROR {entry['error']}")
        else:
            ok += 1
            print(f"  {entry['symbol']}: close={entry['close']} "
                  f"score={entry['score']}/5 kind={entry['kind']} "
                  f"setup={entry['setupName']} "
                  f"lastClosed={entry['lastClosedCandleTimeUtc']}")
    if ok == 0:
        # Every symbol failed: signal failure so automation keeps the
        # previous published signals.json instead of overwriting it.
        print("All symbols failed; refusing to report success.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
