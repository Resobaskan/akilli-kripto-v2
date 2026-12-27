
import streamlit as st
import pandas as pd
import numpy as np
import ccxt
from datetime import datetime
import time

st.set_page_config(
    page_title="Akıllı Kripto V2",
    page_icon="📈",
    layout="wide"
)

# ==========================================
# AKILLI KRIPTO V2
# GERCEK PIYASA VERISI - EMIR GONDERMEZ
# ==========================================

EXCHANGES = ["binance", "mexc", "bybit", "okx"]

st.markdown("""
<style>
.stApp {
    background-color: #0c1421;
    color: #e8eef7;
}
[data-testid="stHeader"] {
    background: #0c1421;
}
.block-container {
    padding-top: 1.2rem;
    max-width: 1600px;
}
div[data-testid="stMetric"] {
    background: #172538;
    border: 1px solid #263a52;
    padding: 14px;
    border-radius: 12px;
}
section[data-testid="stSidebar"] {
    background: #111d2d;
}
</style>
""", unsafe_allow_html=True)

st.title("📈 AKILLI KRİPTO V2")
st.caption("MULTI EXCHANGE SCANNER | PROFESSIONAL TERMINAL")

# ==========================================
# SESSION STATE
# ==========================================

if "results" not in st.session_state:
    st.session_state.results = pd.DataFrame()

if "last_scan" not in st.session_state:
    st.session_state.last_scan = 0

if "errors" not in st.session_state:
    st.session_state.errors = []

# ==========================================
# INDICATORS
# ==========================================

def calculate_ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def calculate_rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    return 100 - (100 / (1 + rs))


def calculate_adx(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up = high.diff()
    down = -low.diff()

    plus_dm = pd.Series(
        np.where((up > down) & (up > 0), up, 0),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where((down > up) & (down > 0), down, 0),
        index=df.index
    )

    tr = pd.concat([
        high - low,
        abs(high - close.shift()),
        abs(low - close.shift())
    ], axis=1).max(axis=1)

    atr = tr.ewm(
        alpha=1 / period, adjust=False
    ).mean()

    plus_di = (
        100 * plus_dm.ewm(
            alpha=1 / period, adjust=False
        ).mean() / atr
    )

    minus_di = (
        100 * minus_dm.ewm(
            alpha=1 / period, adjust=False
        ).mean() / atr
    )

    dx = (
        100 * abs(plus_di - minus_di)
        / (plus_di + minus_di).replace(0, np.nan)
    )

    adx = dx.ewm(
        alpha=1 / period, adjust=False
    ).mean()

    return adx, plus_di, minus_di


# ==========================================
# EXCHANGE CONNECTION
# ==========================================

@st.cache_resource
def get_exchange(exchange_id):
    cls = getattr(ccxt, exchange_id)

    return cls({
        "enableRateLimit": True,
        "timeout": 20000,
        "options": {"defaultType": "spot"}
    })


STABLES = {
    "USDT", "USDC", "BUSD", "FDUSD",
    "TUSD", "DAI", "EUR", "TRY",
    "USD", "USDE", "USTC"
}


@st.cache_data(ttl=900, show_spinner=False)
def get_market_list(exchange_id, coin_limit):

    ex = get_exchange(exchange_id)

    markets = ex.load_markets()
    tickers = ex.fetch_tickers()

    rows = []

    for symbol, market in markets.items():

        if not market.get("spot"):
            continue

        if market.get("active") is False:
            continue

        if market.get("quote") != "USDT":
            continue

        base = market.get("base")

        if not base or base in STABLES:
            continue

        ticker = tickers.get(symbol, {})

        volume = ticker.get("quoteVolume")
        price = ticker.get("last")

        try:
            volume = float(volume)
            price = float(price)
        except (TypeError, ValueError):
            continue

        if volume <= 0 or price <= 0:
            continue

        rows.append({
            "coin": base,
            "symbol": symbol,
            "exchange": exchange_id.upper(),
            "volume": volume,
            "price": price,
            "change24": ticker.get("percentage")
        })

    rows.sort(
        key=lambda x: x["volume"],
        reverse=True
    )

    return rows[:coin_limit]


# ==========================================
# CANDLE DATA
# ==========================================

def get_candles(ex, symbol, timeframe, limit):

    data = ex.fetch_ohlcv(
        symbol,
        timeframe=timeframe,
        limit=limit
    )

    df = pd.DataFrame(
        data,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]
    )

    if len(df) < 60:
        raise ValueError("Yetersiz mum verisi")

    # Son tamamlanmamış mum kullanılmaz.
    return df.iloc[:-1].copy()


# ==========================================
# COIN ANALYSIS
# ==========================================

def analyze_coin(item):

    ex = get_exchange(item["exchange"].lower())
    symbol = item["symbol"]

    daily = get_candles(ex, symbol, "1d", 220)
    four_hour = get_candles(ex, symbol, "4h", 120)
    hourly = get_candles(ex, symbol, "1h", 120)

    for df in [daily, four_hour, hourly]:

        df["ema20"] = calculate_ema(df["close"], 20)
        df["ema50"] = calculate_ema(df["close"], 50)
        df["rsi"] = calculate_rsi(df["close"])

    daily["ema200"] = calculate_ema(
        daily["close"], 200
    )

    adx, plus_di, minus_di = calculate_adx(hourly)

    hourly["adx"] = adx
    hourly["plus_di"] = plus_di
    hourly["minus_di"] = minus_di

    D = daily.iloc[-1]
    H = four_hour.iloc[-1]
    E = hourly.iloc[-1]

    # DAILY TREND
    daily_up = (
        D["close"] > D["ema50"]
        and D["ema50"] > D["ema200"]
    )

    # FOUR HOUR CONFIRMATION
    four_up = (
        H["close"] > H["ema20"]
        and H["ema20"] > H["ema50"]
    )

    # HOURLY ENTRY
    hourly_up = (
        E["close"] > E["ema20"]
        and 48 <= E["rsi"] <= 72
    )

    # TREND STRENGTH
    strong = (
        pd.notna(E["adx"])
        and E["adx"] >= 18
        and E["plus_di"] > E["minus_di"]
    )

    volume_average = hourly["volume"].rolling(20).mean().iloc[-1]

    volume_ratio = (
        E["volume"] / volume_average
        if pd.notna(volume_average) and volume_average > 0
        else 0
    )

    # ======================================
    # SCORING
    # ======================================

    score = 0

    score += 30 if daily_up else (
        12 if D["close"] > D["ema50"] else 0
    )

    score += 25 if four_up else (
        10 if H["close"] > H["ema50"] else 0
    )

    score += 20 if hourly_up else (
        8 if E["close"] > E["ema20"] else 0
    )

    score += 15 if strong else 0

    score += 10 if volume_ratio >= 1.2 else (
        5 if volume_ratio >= 0.8 else 0
    )

    score = min(100, int(score))

    if (
        daily_up and four_up and hourly_up
        and strong and volume_ratio >= 0.8
        and score >= 75
    ):
        signal = "ALIM OLUMLU"

    elif score >= 50:
        signal = "TEYIT BEKLE"

    else:
        signal = "RISKLI / UZAK DUR"

    # ======================================
    # SUPPORT / RESISTANCE
    # ======================================

    support = float(
        four_hour["low"].tail(20).min()
    )

    resistance = float(
        four_hour["high"].tail(20).max()
    )

    price = float(E["close"])

    stop_watch = support * 0.985

    change7 = (
        daily["close"].iloc[-1]
        / daily["close"].iloc[-8] - 1
    ) * 100

    return {
        "COIN": item["coin"],
        "BORSA": item["exchange"],
        "PARITE": symbol,
        "FIYAT": price,
        "24S HACIM": item["volume"],
        "24S %": item["change24"],
        "7G %": change7,
        "RSI": float(E["rsi"]),
        "ADX": float(E["adx"]),
        "DI+": float(E["plus_di"]),
        "DI-": float(E["minus_di"]),
        "HACIM ORANI": float(volume_ratio),
        "DESTEK": support,
        "DIRENC": resistance,
        "STOP IZLEME": stop_watch,
        "PUAN": score,
        "SINYAL": signal,
        "chart": hourly[
            ["timestamp", "close", "ema20", "ema50"]
        ].tail(100).copy()
    }


# ==========================================
# SCAN ENGINE
# ==========================================

def run_scan(exchange_ids, coin_limit):

    candidates = []
    errors = []

    progress = st.progress(0)

    for i, exchange_id in enumerate(exchange_ids):

        try:
            rows = get_market_list(
                exchange_id, coin_limit
            )

            candidates.extend(rows)

        except Exception as exc:
            errors.append(
                f"{exchange_id.upper()}: {str(exc)[:150]}"
            )

        progress.progress(
            (i + 1) / (len(exchange_ids) + 1)
        )

    # Aynı coin için en yüksek hacimli seçili borsa.
    unique = {}

    for item in candidates:

        key = item["coin"]

        if (
            key not in unique
            or item["volume"] > unique[key]["volume"]
        ):
            unique[key] = item

    candidates = sorted(
        unique.values(),
        key=lambda x: x["volume"],
        reverse=True
    )

    results = []

    for i, item in enumerate(candidates):

        try:
            result = analyze_coin(item)
            results.append(result)

        except Exception as exc:
            errors.append(
                f"{item['exchange']} {item['symbol']}: {str(exc)[:120]}"
            )

        progress.progress(
            (len(exchange_ids) + i + 1)
            / (len(exchange_ids) + len(candidates))
        )

    progress.empty()

    return results, errors


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("⚙️ TARAMA AYARLARI")

    selected_exchanges = st.multiselect(
        "Borsalar",
        EXCHANGES,
        default=EXCHANGES,
        format_func=lambda x: x.upper()
    )

    coin_limit = st.slider(
        "Borsa başına coin",
        3, 30, 10
    )

    auto_scan = st.toggle(
        "15 dakika otomatik tarama",
        value=False
    )

    st.divider()

    st.caption(
        "Spot USDT pariteleri kullanılır. "
        "API anahtarı ve emir yetkisi gerekmez."
    )


# ==========================================
# AUTO REFRESH
# ==========================================

scan_clicked = False

if auto_scan:

    try:
        from streamlit_autorefresh import st_autorefresh

        st_autorefresh(
            interval=15 * 60 * 1000,
            key="auto_refresh"
        )

        if (
            st.session_state.last_scan == 0
            or time.time() - st.session_state.last_scan >= 900
        ):
            scan_clicked = True

    except ImportError:
        st.warning(
            "Otomatik yenileme paketi kurulu değil."
        )


# ==========================================
# SCAN BUTTON
# ==========================================

col1, col2 = st.columns([1, 3])

with col1:

    if st.button(
        "🔄 TARAMAYI BAŞLAT",
        type="primary",
        use_container_width=True
    ):
        scan_clicked = True

with col2:

    if st.session_state.last_scan:
        st.caption(
            "Son tarama: "
            + datetime.fromtimestamp(
                st.session_state.last_scan
            ).strftime("%d.%m.%Y %H:%M:%S")
        )
    else:
        st.caption("Henüz tarama yapılmadı.")


if scan_clicked:

    if not selected_exchanges:

        st.warning("En az bir borsa seçmelisin.")

    else:

        with st.spinner(
            "Borsalar taranıyor ve analiz yapılıyor..."
        ):

            rows, errors = run_scan(
                selected_exchanges,
                coin_limit
            )

        if rows:

            result_df = pd.DataFrame(rows)

            result_df = result_df.sort_values(
                ["PUAN", "24S HACIM"],
                ascending=[False, False]
            )

            st.session_state.results = result_df

        st.session_state.errors = errors
        st.session_state.last_scan = time.time()


# ==========================================
# TERMINAL DISPLAY
# ==========================================

df = st.session_state.results.copy()

if not df.empty:

    buy = df[df["SINYAL"] == "ALIM OLUMLU"]
    wait = df[df["SINYAL"] == "TEYIT BEKLE"]
    risk = df[df["SINYAL"] == "RISKLI / UZAK DUR"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("ANALIZ EDILEN", len(df))
    c2.metric("ALIM OLUMLU", len(buy))
    c3.metric("TEYIT BEKLE", len(wait))
    c4.metric("RISKLI", len(risk))

    st.divider()

    st.subheader("📊 SINYAL MERKEZI")

    tab1, tab2, tab3, tab4 = st.tabs([
        "🟢 ALIM OLUMLU",
        "🟡 TEYIT BEKLE",
        "🔴 RISKLI",
        "📋 TUM COINLER"
    ])

    columns = [
        "COIN", "BORSA", "FIYAT",
        "24S HACIM", "7G %",
        "RSI", "ADX", "DESTEK",
        "DIRENC", "PUAN", "SINYAL"
    ]

    with tab1:
        st.dataframe(
            buy[columns],
            use_container_width=True,
            hide_index=True
        )

    with tab2:
        st.dataframe(
            wait[columns],
            use_container_width=True,
            hide_index=True
        )

    with tab3:
        st.dataframe(
            risk[columns],
            use_container_width=True,
            hide_index=True
        )

    with tab4:
        st.dataframe(
            df[columns],
            use_container_width=True,
            hide_index=True
        )

    # ======================================
    # COIN DETAIL
    # ======================================

    st.divider()
    st.subheader("🔍 COIN ANALIZ TERMINALI")

    options = [
        f"{row['COIN']} | {row['BORSA']} | {row['PARITE']}"
        for _, row in df.iterrows()
    ]

    selected = st.selectbox(
        "Coin seç",
        options
    )

    index = options.index(selected)
    item = df.iloc[index]

    a, b, c, d = st.columns(4)

    a.metric("PUAN", f"{item['PUAN']}/100")
    b.metric("RSI", f"{item['RSI']:.1f}")
    c.metric("ADX", f"{item['ADX']:.1f}")
    d.metric("HACIM ORANI", f"{item['HACIM ORANI']:.2f}x")

    st.write(
        f"**{item['COIN']} / {item['BORSA']}**"
    )

    x, y, z = st.columns(3)

    x.metric("DESTEK", f"{item['DESTEK']:.8g}")
    y.metric("DIRENC", f"{item['DIRENC']:.8g}")
    z.metric("STOP IZLEME", f"{item['STOP IZLEME']:.8g}")

    chart = item["chart"].copy()

    chart["ZAMAN"] = pd.to_datetime(
        chart["timestamp"],
        unit="ms"
    )

    chart = chart.set_index("ZAMAN")[
        ["close", "ema20", "ema50"]
    ]

    chart.columns = ["FIYAT", "EMA20", "EMA50"]

    st.line_chart(chart)

    st.caption(
        "Puanlar otomatik ön eleme içindir. "
        "Kesin alım tavsiyesi veya getiri garantisi değildir."
    )

else:

    st.info(
        "Tarama başlatıldığında sonuçlar burada görünecek."
    )

    st.markdown("""
    **ANALIZ MOTORU**

    - Günlük: Ana trend
    - 4 Saat: Trend teyidi
    - 1 Saat: Giriş teyidi
    - EMA20 / EMA50 / EMA200
    - RSI14 / ADX14 / DI
    - Hacim ve destek-direnç
    """)

# ==========================================
# ERRORS
# ==========================================

if st.session_state.errors:

    with st.expander(
        f"Veri alınamayan kaynaklar ({len(st.session_state.errors)})"
    ):

        for error in st.session_state.errors:
            st.write("• " + error)
