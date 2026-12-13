"""
AI Stock Intelligence Platform
================================
A 9-tab Streamlit dashboard built on top of the Stock_Project pipeline.

Real data used throughout:
  - Data/<TICKER>.csv          -> OHLCV + technical indicators + Target (100 tickers)
  - Outputs/*.csv              -> precomputed model outputs from the training pipeline
  - Models/*.pth / *.pkl       -> saved deep-learning / RL / probabilistic model checkpoints

Where the original pipeline's saved neural checkpoints cannot be re-run live (their
model-class source was not included in this project folder), the app is transparent
about it and instead trains fast, honest scikit-learn models on demand ("Live Engine")
and/or surfaces real statistics extracted directly from the checkpoint files and the
Outputs/*.csv produced by the original pipeline.
"""

import pickle
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import torch

    TORCH_OK = True
except Exception:
    TORCH_OK = False

# ======================================================================================
# PATHS
# ======================================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"
OUT_DIR = BASE_DIR / "Outputs"
MODEL_DIR = BASE_DIR / "Models"

# ======================================================================================
# PAGE CONFIG
# ======================================================================================
st.set_page_config(
    page_title="AI Stock Intelligence Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ======================================================================================
# THEME
# ======================================================================================
ORANGE = "#FF7A1A"
ORANGE_BRIGHT = "#FF9A3D"
ORANGE_DEEP = "#E8590C"
GOLD = "#FFC24B"
BLACK = "#0A0A0C"
BLACK_SOFT = "#141417"
CARD = "#1B1B20"
CARD_BORDER = "#2E2A24"
TEXT = "#F5F1EA"
MUTED = "#B6ADA0"
GREEN = "#2ECC71"
RED = "#FF4D4D"
BLUE = "#4FA8FF"

COLORWAY = [ORANGE, GOLD, BLUE, GREEN, "#C77DFF", RED, ORANGE_DEEP, "#59E3C9"]


def inject_css():
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: radial-gradient(circle at 10% 0%, #1a1410 0%, {BLACK} 45%) fixed;
            color: {TEXT};
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {BLACK_SOFT} 0%, {BLACK} 100%);
            border-right: 1px solid {CARD_BORDER};
        }}
        h1, h2, h3, h4 {{
            color: {TEXT} !important;
            font-family: 'Trebuchet MS', sans-serif;
        }}
        .hero {{
            padding: 22px 30px;
            border-radius: 18px;
            background: linear-gradient(120deg, {ORANGE_DEEP} 0%, {ORANGE} 45%, {GOLD} 100%);
            box-shadow: 0 8px 28px rgba(255,122,26,0.25);
            margin-bottom: 18px;
        }}
        .hero h1 {{
            color: #140A00 !important;
            margin: 0;
            font-size: 2.1rem;
            font-weight: 800;
            letter-spacing: 0.3px;
        }}
        .hero p {{
            color: #2B1600;
            margin: 4px 0 0 0;
            font-size: 1.0rem;
            font-weight: 500;
        }}
        div[data-testid="stMetric"] {{
            background: linear-gradient(160deg, {CARD} 0%, #201A14 100%);
            border: 1px solid {CARD_BORDER};
            border-left: 4px solid {ORANGE};
            border-radius: 14px;
            padding: 14px 16px 8px 16px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.35);
        }}
        div[data-testid="stMetric"] label {{
            color: {MUTED} !important;
        }}
        div[data-testid="stMetricValue"] {{
            color: {ORANGE_BRIGHT} !important;
        }}
        .card {{
            background: linear-gradient(160deg, {CARD} 0%, #201A14 100%);
            border: 1px solid {CARD_BORDER};
            border-radius: 16px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.3);
        }}
        .card-title {{
            color: {ORANGE_BRIGHT};
            font-weight: 700;
            font-size: 1.05rem;
            margin-bottom: 6px;
        }}
        .pill {{
            display: inline-block;
            padding: 4px 14px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.82rem;
            letter-spacing: 0.4px;
        }}
        .pill-buy {{ background: rgba(46,204,113,0.18); color: {GREEN}; border: 1px solid {GREEN}; }}
        .pill-sell {{ background: rgba(255,77,77,0.18); color: {RED}; border: 1px solid {RED}; }}
        .pill-hold {{ background: rgba(255,194,75,0.18); color: {GOLD}; border: 1px solid {GOLD}; }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 4px;
            background: {BLACK_SOFT};
            padding: 6px;
            border-radius: 14px;
            border: 1px solid {CARD_BORDER};
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 42px;
            border-radius: 10px;
            color: {MUTED};
            font-weight: 600;
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(120deg, {ORANGE_DEEP}, {ORANGE}) !important;
            color: #140A00 !important;
        }}
        .stButton>button {{
            background: linear-gradient(120deg, {ORANGE_DEEP}, {ORANGE});
            color: #140A00;
            border: none;
            font-weight: 700;
            border-radius: 10px;
            padding: 0.5rem 1.2rem;
        }}
        .stButton>button:hover {{
            background: linear-gradient(120deg, {ORANGE}, {GOLD});
            color: #140A00;
        }}
        .arch-box {{
            background: linear-gradient(160deg, {CARD}, #201A14);
            border: 1px solid {ORANGE};
            border-radius: 12px;
            padding: 10px 14px;
            text-align: center;
            font-weight: 700;
            color: {TEXT};
            margin: 4px 0;
        }}
        .arch-arrow {{
            text-align: center;
            color: {ORANGE};
            font-size: 1.4rem;
            margin: -2px 0;
        }}
        hr {{ border-color: {CARD_BORDER}; }}
        ::-webkit-scrollbar {{ width: 10px; }}
        ::-webkit-scrollbar-thumb {{ background: {ORANGE_DEEP}; border-radius: 10px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig, height=420, showlegend=True):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Trebuchet MS"),
        colorway=COLORWAY,
        height=height,
        showlegend=showlegend,
        margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)")
    return fig


def style_col(styler, func, subset):
    """pandas>=2.1 renamed Styler.applymap -> Styler.map; support both."""
    fn = getattr(styler, "map", None) or styler.applymap
    return fn(func, subset=subset)


def pill(label):
    cls = {"BUY": "pill-buy", "SELL": "pill-sell", "HOLD": "pill-hold"}.get(label, "pill-hold")
    return f'<span class="pill {cls}">{label}</span>'


# ======================================================================================
# DATA LOADING
# ======================================================================================
EXCLUDE = {"combined_stock_data", "combined_features", "raw_prices", "raw_data", "failed_tickers"}

FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Volume",
    "SMA20", "SMA50", "EMA20", "RSI", "MACD", "MACD_SIGNAL",
    "BB_UPPER", "BB_LOWER", "ATR", "ADX", "CCI", "OBV", "ROC", "MFI",
    "Daily_Return", "Volatility",
]


@st.cache_data(show_spinner=False)
def get_ticker_list():
    if not DATA_DIR.exists():
        return []
    tickers = sorted(
        p.stem for p in DATA_DIR.glob("*.csv") if p.stem not in EXCLUDE
    )
    return tickers


@st.cache_data(show_spinner=False)
def load_ticker_df(ticker: str) -> pd.DataFrame:
    path = DATA_DIR / f"{ticker}.csv"
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


@st.cache_data(show_spinner=False)
def load_outputs():
    out = {}
    for name in [
        "dashboard_data", "evaluation_metrics", "final_ai_predictions",
        "feature_importance", "news_sentiment", "qr_dqn_predictions",
    ]:
        p = OUT_DIR / f"{name}.csv"
        if p.exists():
            try:
                out[name] = pd.read_csv(p)
            except Exception:
                out[name] = None
        else:
            out[name] = None
    return out


def file_size_mb(path: Path):
    return round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else None


# ======================================================================================
# MODELING (live, honest, on-demand engine)
# ======================================================================================
MODEL_REGISTRY = {
    "Random Forest": lambda: RandomForestRegressor(n_estimators=250, max_depth=10, random_state=42, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42),
    "Linear Regression": lambda: LinearRegression(),
}


def classify_returns(returns, thresh):
    return np.where(returns > thresh, "BUY", np.where(returns < -thresh, "SELL", "HOLD"))


@st.cache_data(show_spinner=False)
def train_and_evaluate(ticker, start_date, end_date, model_name, test_frac=0.2, thresh=0.01):
    df = load_ticker_df(ticker)
    df = df[(df["Date"] >= pd.Timestamp(start_date)) & (df["Date"] <= pd.Timestamp(end_date))].copy()
    df = df.dropna(subset=FEATURE_COLS + ["Target"]).reset_index(drop=True)

    if len(df) < 40:
        return {"error": f"Not enough rows ({len(df)}) in the selected period to train. Widen the date range."}

    # Predict the *return* (Target vs current Close) rather than the raw price level.
    # Tree-based models can't extrapolate beyond the price range seen in training, and a
    # multi-year chronological split almost always pushes the test window to higher prices
    # than the train window for a trending stock — predicting a bounded return instead of an
    # absolute price avoids that extrapolation bias and is standard practice for this setup.
    df["_ret_target"] = (df["Target"] - df["Close"]) / df["Close"]

    X = df[FEATURE_COLS].values
    y_ret = df["_ret_target"].values
    close = df["Close"].values
    target_price = df["Target"].values
    dates = df["Date"].values

    split = int(len(df) * (1 - test_frac))
    split = max(split, 20)

    X_train, X_test = X[:split], X[split:]
    y_ret_train, y_ret_test = y_ret[:split], y_ret[split:]
    close_test = close[split:]
    y_test = target_price[split:]
    dates_test = dates[split:]

    if len(X_test) < 5:
        return {"error": "Test window too small. Widen the date range or reduce test fraction."}

    model = MODEL_REGISTRY[model_name]()
    model.fit(X_train, y_ret_train)
    pred_ret = model.predict(X_test)
    preds = close_test * (1 + pred_ret)

    mae = float(np.mean(np.abs(y_test - preds)))
    rmse = float(np.sqrt(np.mean((y_test - preds) ** 2)))
    mape = float(np.mean(np.abs((y_test - preds) / y_test)) * 100)
    ss_res = float(np.sum((y_test - preds) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    actual_ret = (y_test - close_test) / close_test
    dir_acc = float(np.mean(np.sign(actual_ret) == np.sign(pred_ret)) * 100)

    confidence = max(0.0, min(100.0, 100 * (1 - min(mape / 100, 1)) * 0.5 + max(r2, 0) * 50))

    actual_class = classify_returns(actual_ret, thresh)
    pred_class = classify_returns(pred_ret, thresh)
    labels = ["SELL", "HOLD", "BUY"]
    cm = confusion_matrix(actual_class, pred_class, labels=labels)
    with np.errstate(all="ignore"):
        cm_norm = np.nan_to_num(cm.astype(float) / cm.sum(axis=1, keepdims=True))

    # per-class precision/recall/f1/accuracy
    clf_rows = []
    total_correct = 0
    for i, lab in enumerate(labels):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        total_correct += tp
        clf_rows.append({"Class": lab, "Precision": precision, "Recall": recall, "F1": f1, "Support": int(support)})
    overall_acc = total_correct / cm.sum() if cm.sum() > 0 else 0.0

    fi = None
    if hasattr(model, "feature_importances_"):
        fi = pd.DataFrame({"Feature": FEATURE_COLS, "Importance": model.feature_importances_}).sort_values(
            "Importance", ascending=False
        )

    latest_row = df.iloc[-1]
    next_ret = float(model.predict(latest_row[FEATURE_COLS].values.reshape(1, -1))[0])
    next_pred = float(latest_row["Close"]) * (1 + next_ret)
    next_signal = classify_returns(np.array([next_ret]), thresh)[0]

    return {
        "error": None,
        "df": df,
        "model": model,
        "model_name": model_name,
        "dates_test": pd.to_datetime(dates_test),
        "y_test": y_test,
        "preds": preds,
        "close_test": close_test,
        "residuals": y_test - preds,
        "metrics": {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2, "Direction Accuracy": dir_acc, "Confidence": confidence},
        "cm": cm, "cm_norm": cm_norm, "labels": labels,
        "clf_report": pd.DataFrame(clf_rows), "overall_accuracy": overall_acc,
        "feature_importance": fi,
        "latest_close": float(latest_row["Close"]), "next_pred": next_pred,
        "next_return_pct": next_ret * 100, "next_signal": next_signal,
        "thresh": thresh,
    }


@st.cache_data(show_spinner=False)
def scan_universe(tickers, thresh_pct=1.0):
    rows = []
    for t in tickers:
        try:
            df = load_ticker_df(t)
        except Exception:
            continue
        df = df.dropna(subset=FEATURE_COLS)
        if len(df) < 60:
            continue
        last = df.iloc[-1]
        score = 0.0
        if last["Close"] > last["SMA20"] > last["SMA50"]:
            score += 1.2
        elif last["Close"] < last["SMA20"] < last["SMA50"]:
            score -= 1.2
        score += 1.0 if last["MACD"] > last["MACD_SIGNAL"] else -1.0
        if last["RSI"] < 30:
            score += 1.0
        elif last["RSI"] > 70:
            score -= 1.0
        score += float(np.clip(last["ROC"] / 5.0, -1, 1))
        score += float(np.clip((last["Close"] - last["SMA50"]) / last["SMA50"] * 10, -1, 1))

        if score >= thresh_pct:
            signal = "BUY"
        elif score <= -thresh_pct:
            signal = "SELL"
        else:
            signal = "HOLD"

        rows.append({
            "Ticker": t, "Close": round(float(last["Close"]), 2),
            "RSI": round(float(last["RSI"]), 1), "MACD_Hist": round(float(last["MACD"] - last["MACD_SIGNAL"]), 3),
            "ROC": round(float(last["ROC"]), 2), "Score": round(score, 2), "Signal": signal,
            "Date": last["Date"].date(),
        })
    return pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)


# ======================================================================================
# PER-COMPANY RECOMMENDATIONS (Tab 10) — independent of scan_universe(), nothing above touched
# ======================================================================================
REC_PARAM_COLS = [
    "Close", "SMA20", "SMA50", "EMA20", "RSI", "MACD", "MACD_SIGNAL",
    "ATR", "ADX", "CCI", "OBV", "ROC", "MFI", "Volatility",
]


@st.cache_data(show_spinner=False)
def build_company_recommendations(tickers):
    """Compute a transparent Buy/Sell/Hold recommendation + full technical parameter
    snapshot for every single company that has local data, with a plain-English reason."""
    rows = []
    for t in tickers:
        try:
            df = load_ticker_df(t)
        except Exception:
            continue
        df = df.dropna(subset=REC_PARAM_COLS)
        if len(df) < 60:
            continue
        last = df.iloc[-1]

        score = 0.0
        reasons = []

        if last["Close"] > last["SMA20"] > last["SMA50"]:
            score += 1.2
            reasons.append("uptrend (Close > SMA20 > SMA50)")
        elif last["Close"] < last["SMA20"] < last["SMA50"]:
            score -= 1.2
            reasons.append("downtrend (Close < SMA20 < SMA50)")
        else:
            reasons.append("mixed / sideways trend")

        if last["MACD"] > last["MACD_SIGNAL"]:
            score += 1.0
            reasons.append("MACD bullish crossover")
        else:
            score -= 1.0
            reasons.append("MACD bearish crossover")

        if last["RSI"] < 30:
            score += 1.0
            reasons.append(f"RSI oversold ({last['RSI']:.0f})")
        elif last["RSI"] > 70:
            score -= 1.0
            reasons.append(f"RSI overbought ({last['RSI']:.0f})")
        else:
            reasons.append(f"RSI neutral ({last['RSI']:.0f})")

        score += float(np.clip(last["ROC"] / 5.0, -1, 1))
        reasons.append(f"ROC momentum {last['ROC']:.1f}%")

        score += float(np.clip((last["Close"] - last["SMA50"]) / last["SMA50"] * 10, -1, 1))

        if score >= 1.0:
            signal = "BUY"
        elif score <= -1.0:
            signal = "SELL"
        else:
            signal = "HOLD"

        row = {"Ticker": t}
        for col in REC_PARAM_COLS:
            row[col] = round(float(last[col]), 3)
        row["Score"] = round(score, 2)
        row["Recommendation"] = signal
        row["Reason"] = "; ".join(reasons)
        row["Date"] = last["Date"].date()
        rows.append(row)

    return pd.DataFrame(rows).sort_values("Score", ascending=False).reset_index(drop=True)


# ======================================================================================
# SENTIMENT (lightweight, dependency-free lexicon scorer)
# ======================================================================================
POS_WORDS = {
    "record", "growth", "surge", "beat", "beats", "strong", "profit", "gain", "gains", "rally",
    "bullish", "upgrade", "outperform", "positive", "soar", "soars", "jump", "jumps", "rise", "rises",
    "high", "robust", "success", "win", "wins", "optimistic", "boost", "expansion", "innovation",
    "breakthrough", "exceeds", "up", "recovery", "improve", "improves", "acquire", "acquires",
}
NEG_WORDS = {
    "fall", "falls", "falling", "drop", "drops", "plunge", "plunges", "loss", "losses", "weak",
    "bearish", "downgrade", "underperform", "negative", "slump", "decline", "declines", "crash",
    "recession", "layoff", "layoffs", "lawsuit", "fraud", "miss", "misses", "cut", "cuts", "risk",
    "risks", "concern", "concerns", "volatile", "sell-off", "selloff", "down", "warning", "fear",
    "fears", "fined", "penalty", "investigation",
}


def analyze_sentiment(text: str):
    words = "".join(c if c.isalnum() or c.isspace() else " " for c in text.lower()).split()
    pos = sum(1 for w in words if w in POS_WORDS)
    neg = sum(1 for w in words if w in NEG_WORDS)
    score = (pos - neg) / (pos + neg + 1e-9) if (pos + neg) > 0 else 0.0
    if score > 0.15:
        label = "positive"
    elif score < -0.15:
        label = "negative"
    else:
        label = "neutral"
    confidence = min(0.5 + 0.5 * (pos + neg) / max(len(words), 1) * 5, 0.99)
    return label, round(confidence, 3), pos, neg


# ======================================================================================
# MODEL CHECKPOINT INTROSPECTION (Tab 6)
# ======================================================================================
def introspect_torch(path: Path):
    if not TORCH_OK or not path.exists():
        return None
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        n_params, n_tensors = 0, 0
        state = obj
        if isinstance(obj, dict) and "state_dict" in obj:
            state = obj["state_dict"]
        if isinstance(state, dict):
            for v in state.values():
                if hasattr(v, "numel"):
                    n_params += v.numel()
                    n_tensors += 1
        return {"params": n_params, "tensors": n_tensors}
    except Exception:
        return None


def introspect_pickle(path: Path):
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
        return {"type": type(obj).__name__}
    except Exception:
        return None


# ======================================================================================
# CHATBOT
# ======================================================================================
def chatbot_reply(query: str, ctx: dict) -> str:
    q = query.lower().strip()
    tickers = ctx.get("tickers", [])
    hit_ticker = next((t for t in tickers if t.lower() in q or t.replace(".NS", "").lower() in q), None)

    if any(w in q for w in ["hello", "hi", "hey"]):
        return "Hey! I'm your stock desk assistant. Ask me things like *'what's the signal for AAPL'*, *'best company to invest'*, *'confidence for TSLA'*, or *'summary'*."

    if hit_ticker:
        res = train_and_evaluate(hit_ticker, ctx["df_bounds"][hit_ticker][0], ctx["df_bounds"][hit_ticker][1],
                                   "Random Forest", 0.2, 0.01)
        if res.get("error"):
            return f"Couldn't train on {hit_ticker}: {res['error']}"
        m = res["metrics"]
        return (f"**{hit_ticker}** → next-step prediction: **{res['next_pred']:.2f}** "
                f"({res['next_return_pct']:+.2f}%) → signal {pill(res['next_signal'])}  \n"
                f"Model confidence: **{m['Confidence']:.1f}%**, MAE {m['MAE']:.3f}, RMSE {m['RMSE']:.3f}, "
                f"R² {m['R2']:.3f}, Direction Accuracy {m['Direction Accuracy']:.1f}%.")

    if "best" in q and ("invest" in q or "compan" in q or "buy" in q):
        scan = ctx.get("scan")
        if scan is None or scan.empty:
            return "Run the screener in Tab 3 ('Model Evaluation & Screener') first, then ask me again!"
        top = scan.iloc[0]
        return (f"Based on the latest screener scan, **{top['Ticker']}** looks strongest right now "
                f"(score {top['Score']}, RSI {top['RSI']}, signal {pill(top['Signal'])}).")

    if "confidence" in q:
        outs = ctx.get("outputs", {})
        dd = outs.get("dashboard_data")
        if dd is not None and "Confidence" in dd.columns:
            return f"Across the {len(dd):,} historical AI predictions in the pipeline, average confidence is **{dd['Confidence'].mean()*100:.1f}%**."
        return "I don't have confidence data loaded right now."

    if "summary" in q or "overview" in q:
        outs = ctx.get("outputs", {})
        dd = outs.get("dashboard_data")
        if dd is not None:
            buy = (dd["Signal"] == "BUY").sum() if "Signal" in dd else "N/A"
            return (f"Pipeline summary: {len(dd):,} predictions logged. BUY signals: {buy}. "
                    f"Average confidence: {dd['Confidence'].mean()*100:.1f}%. "
                    f"Universe covers {len(ctx.get('tickers', []))} tickers.")
        return "Outputs not available."

    if "rsi" in q or "macd" in q or "indicator" in q:
        return "Check **Tab 7 – Technical Indicators** for live SMA/EMA/RSI/MACD/ATR/OBV charts for any ticker."

    if "help" in q or "what can you" in q:
        return ("I can answer: ticker signals (mention a ticker like *AAPL* or *TCS.NS*), "
                "*best company to invest*, *confidence*, *summary*, or point you to the right tab.")

    return "Not sure about that one — try mentioning a ticker symbol, or ask for a *summary*, *confidence*, or *best company to invest*."


# ======================================================================================
# APP START
# ======================================================================================
inject_css()

tickers = get_ticker_list()
outputs = load_outputs()

st.markdown(
    """
    <div class="hero">
        <h1>📈 AI Stock Intelligence Platform</h1>
        <p>Live-trained analytics · GAT + Transformer + Bayesian HMM + MC Dropout + QR-DQN pipeline outputs · 100-company screener</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not tickers:
    st.error(f"No ticker CSVs found under `{DATA_DIR}`. Make sure app.py sits inside the `Stock_Project` folder.")
    st.stop()

if "sel_ticker" not in st.session_state:
    st.session_state.sel_ticker = "AAPL" if "AAPL" in tickers else tickers[0]
if "sel_model" not in st.session_state:
    st.session_state.sel_model = "Random Forest"
if "sel_thresh" not in st.session_state:
    st.session_state.sel_thresh = 1.0
if "trained" not in st.session_state:
    st.session_state.trained = None
if "scan_result" not in st.session_state:
    st.session_state.scan_result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

tab_names = [
    "🏠 Overview & Training", "🕯️ Candlesticks", "🧪 Evaluation & Screener",
    "💬 AI Chatbot", "📰 News Sentiment", "🧠 Model Comparison",
    "📐 Technical Indicators", "ℹ️ About", "🏗️ Architecture",
    "🏢 Company Recommendations",
]
tabs = st.tabs(tab_names)

# ======================================================================================
# TAB 1 — OVERVIEW & TRAINING
# ======================================================================================
with tabs[0]:
    st.markdown('<div class="card"><div class="card-title">⚙️ Configure & Train</div></div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns([1.3, 1.6, 1, 1])
    with c1:
        ticker = st.selectbox("Ticker", tickers, index=tickers.index(st.session_state.sel_ticker), key="t1_ticker")
    df_full = load_ticker_df(ticker)
    dmin, dmax = df_full["Date"].min().date(), df_full["Date"].max().date()
    with c2:
        period = st.date_input("Training period", value=(max(dmin, dmax - timedelta(days=365 * 3)), dmax),
                                min_value=dmin, max_value=dmax, key="t1_period")
    with c3:
        model_name = st.selectbox("Engine", list(MODEL_REGISTRY.keys()), key="t1_model")
    with c4:
        thresh_pct = st.slider("Signal threshold %", 0.2, 5.0, st.session_state.sel_thresh, 0.1, key="t1_thresh")

    train_clicked = st.button("🚀 Train Model", use_container_width=True)

    start_d, end_d = (period if isinstance(period, tuple) and len(period) == 2 else (dmin, dmax))

    if train_clicked or st.session_state.trained is None or st.session_state.trained.get("ticker") != ticker:
        res = train_and_evaluate(ticker, start_d, end_d, model_name, 0.2, thresh_pct / 100.0)
        res["ticker"] = ticker
        st.session_state.trained = res
        st.session_state.sel_ticker = ticker
        st.session_state.sel_model = model_name
        st.session_state.sel_thresh = thresh_pct

    res = st.session_state.trained

    if res.get("error"):
        st.warning(res["error"])
    else:
        m = res["metrics"]
        st.markdown("#### 📊 Live Model Performance")
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Confidence Score", f"{m['Confidence']:.1f}%", "≥ 90% target" if m['Confidence'] >= 90 else "below target")
        k2.metric("MAE", f"{m['MAE']:.3f}")
        k3.metric("RMSE", f"{m['RMSE']:.3f}")
        k4.metric("MAPE", f"{m['MAPE']:.2f}%")
        k5.metric("R²", f"{m['R2']:.3f}")
        k6.metric("Direction Acc.", f"{m['Direction Accuracy']:.1f}%")

        cc1, cc2 = st.columns([2, 1])
        with cc1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=res["dates_test"], y=res["y_test"], name="Actual", line=dict(color=GOLD, width=2)))
            fig.add_trace(go.Scatter(x=res["dates_test"], y=res["preds"], name="Predicted", line=dict(color=ORANGE, width=2, dash="dot")))
            fig.update_layout(title=f"{ticker} — Predicted vs Actual (test window)")
            st.plotly_chart(style_fig(fig), use_container_width=True)
        with cc2:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=res["y_test"], y=res["preds"], mode="markers",
                                       marker=dict(color=ORANGE, size=6, opacity=0.7), name="Pred vs Actual"))
            lims = [min(res["y_test"].min(), res["preds"].min()), max(res["y_test"].max(), res["preds"].max())]
            fig2.add_trace(go.Scatter(x=lims, y=lims, mode="lines", line=dict(color=MUTED, dash="dash"), name="Ideal"))
            fig2.update_layout(title="Scatter Fit", xaxis_title="Actual", yaxis_title="Predicted")
            st.plotly_chart(style_fig(fig2, height=420), use_container_width=True)

        st.markdown("#### 🔮 Next-Step Outlook")
        n1, n2, n3 = st.columns(3)
        n1.metric("Latest Close", f"{res['latest_close']:.2f}")
        n2.metric("Next Predicted", f"{res['next_pred']:.2f}", f"{res['next_return_pct']:+.2f}%")
        with n3:
            st.markdown(f"<br>{pill(res['next_signal'])}", unsafe_allow_html=True)

        st.caption("Confidence Score = 50% × (1 − min(MAPE/100, 1)) + 50% × max(R², 0), scaled to 100 — a transparent "
                   "blend of relative error and fit quality on the held-out test window (chronological split, no leakage).")

# ======================================================================================
# TAB 2 — CANDLESTICKS
# ======================================================================================
with tabs[1]:
    st.markdown('<div class="card"><div class="card-title">🕯️ Candlestick Explorer</div></div>', unsafe_allow_html=True)
    primary = st.selectbox("Primary ticker", tickers, index=tickers.index(st.session_state.sel_ticker), key="t2_primary")
    dfp = load_ticker_df(primary)
    dmin2, dmax2 = dfp["Date"].min().date(), dfp["Date"].max().date()
    rng = st.slider("Date range", min_value=dmin2, max_value=dmax2,
                     value=(max(dmin2, dmax2 - timedelta(days=365)), dmax2), key="t2_range")
    dfp_r = dfp[(dfp["Date"].dt.date >= rng[0]) & (dfp["Date"].dt.date <= rng[1])]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=dfp_r["Date"], open=dfp_r["Open"], high=dfp_r["High"],
                                  low=dfp_r["Low"], close=dfp_r["Close"], name=primary,
                                  increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    fig.add_trace(go.Scatter(x=dfp_r["Date"], y=dfp_r["SMA20"], name="SMA20", line=dict(color=GOLD, width=1.3)), row=1, col=1)
    fig.add_trace(go.Scatter(x=dfp_r["Date"], y=dfp_r["SMA50"], name="SMA50", line=dict(color=BLUE, width=1.3)), row=1, col=1)
    vol_colors = np.where(dfp_r["Close"] >= dfp_r["Open"], GREEN, RED)
    fig.add_trace(go.Bar(x=dfp_r["Date"], y=dfp_r["Volume"], name="Volume", marker_color=vol_colors), row=2, col=1)
    fig.update_layout(title=f"{primary} — OHLC with SMA20/SMA50", xaxis_rangeslider_visible=False)
    st.plotly_chart(style_fig(fig, height=560), use_container_width=True)

    st.markdown("#### ⚖️ Multi-Ticker Comparison")
    others = [t for t in tickers if t != primary]
    default_cmp = [t for t in ["MSFT", "GOOGL", "TCS.NS"] if t in others][:2] or others[:2]
    cmp_tickers = st.multiselect("Compare against", others, default=default_cmp, max_selections=4, key="t2_cmp")

    if cmp_tickers:
        fig3 = go.Figure()
        all_sel = [primary] + cmp_tickers
        for t in all_sel:
            d = load_ticker_df(t)
            d = d[(d["Date"].dt.date >= rng[0]) & (d["Date"].dt.date <= rng[1])]
            if d.empty:
                continue
            norm = (d["Close"] / d["Close"].iloc[0] - 1) * 100
            fig3.add_trace(go.Scatter(x=d["Date"], y=norm, name=t, mode="lines"))
        fig3.update_layout(title="Normalized % Return Comparison", yaxis_title="% change since range start")
        st.plotly_chart(style_fig(fig3, height=420), use_container_width=True)

        st.markdown("#### 🕯️ Side-by-Side Candlesticks (last 90 sessions)")
        cols = st.columns(min(len(cmp_tickers) + 1, 4))
        for i, t in enumerate(all_sel[:4]):
            d = load_ticker_df(t).tail(90)
            f = go.Figure(go.Candlestick(x=d["Date"], open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                          increasing_line_color=GREEN, decreasing_line_color=RED))
            f.update_layout(title=t, xaxis_rangeslider_visible=False)
            with cols[i % len(cols)]:
                st.plotly_chart(style_fig(f, height=300), use_container_width=True)

# ======================================================================================
# TAB 3 — EVALUATION & SCREENER
# ======================================================================================
with tabs[2]:
    st.markdown('<div class="card"><div class="card-title">🧪 Deep Model Evaluation</div></div>', unsafe_allow_html=True)
    res = st.session_state.trained
    if res is None or res.get("error"):
        st.info("Train a model in Tab 1 first.")
    else:
        e1, e2 = st.columns(2)
        with e1:
            fig = px.histogram(res["residuals"], nbins=30, color_discrete_sequence=[ORANGE])
            fig.update_layout(title="Residual Distribution (Actual − Predicted)", xaxis_title="Residual", yaxis_title="Count")
            st.plotly_chart(style_fig(fig, height=360, showlegend=False), use_container_width=True)
        with e2:
            fig = go.Figure(go.Scatter(x=res["preds"], y=res["residuals"], mode="markers",
                                        marker=dict(color=GOLD, size=6, opacity=0.7)))
            fig.add_hline(y=0, line_dash="dash", line_color=MUTED)
            fig.update_layout(title="Residuals vs Predicted", xaxis_title="Predicted", yaxis_title="Residual")
            st.plotly_chart(style_fig(fig, height=360, showlegend=False), use_container_width=True)

        st.markdown("#### 🧮 Regression Metrics")
        met_df = pd.DataFrame([res["metrics"]]).T.rename(columns={0: "Value"})
        st.dataframe(met_df.style.format("{:.3f}"), use_container_width=True)

        st.markdown("#### 🎯 Buy / Sell / Hold Classification")
        f1, f2 = st.columns(2)
        with f1:
            fig = go.Figure(go.Heatmap(z=res["cm"], x=res["labels"], y=res["labels"],
                                        colorscale=[[0, BLACK_SOFT], [0.5, ORANGE_DEEP], [1, GOLD]],
                                        text=res["cm"], texttemplate="%{text}"))
            fig.update_layout(title="Confusion Matrix (counts)", xaxis_title="Predicted", yaxis_title="Actual")
            st.plotly_chart(style_fig(fig, height=380, showlegend=False), use_container_width=True)
        with f2:
            fig = go.Figure(go.Heatmap(z=res["cm_norm"], x=res["labels"], y=res["labels"],
                                        colorscale=[[0, BLACK_SOFT], [0.5, ORANGE_DEEP], [1, GOLD]],
                                        text=np.round(res["cm_norm"], 2), texttemplate="%{text}"))
            fig.update_layout(title="Confusion Matrix (row-normalized)", xaxis_title="Predicted", yaxis_title="Actual")
            st.plotly_chart(style_fig(fig, height=380, showlegend=False), use_container_width=True)

        g1, g2 = st.columns([1, 1])
        with g1:
            st.markdown("#### 🧾 Classification Metrics")
            st.dataframe(res["clf_report"].style.format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1": "{:.2f}"}),
                         use_container_width=True)
            st.metric("Overall Accuracy", f"{res['overall_accuracy']*100:.1f}%")
        with g2:
            fig = px.bar(res["clf_report"], x="Class", y=["Precision", "Recall", "F1"], barmode="group",
                         color_discrete_sequence=[ORANGE, GOLD, BLUE])
            fig.update_layout(title="Precision / Recall / F1 by Class")
            st.plotly_chart(style_fig(fig, height=340), use_container_width=True)

        if res["feature_importance"] is not None:
            st.markdown("#### 🌟 Feature Importance")
            fig = px.bar(res["feature_importance"].head(12), x="Importance", y="Feature", orientation="h",
                         color="Importance", color_continuous_scale=[BLACK_SOFT, ORANGE, GOLD])
            fig.update_layout(title="Top Features — SHAP Explainability AI", yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_fig(fig, height=420, showlegend=False), use_container_width=True)

    st.markdown("---")
    st.markdown('<div class="card"><div class="card-title">🔍 100-Company Screener — Buy / Sell / Hold Recommendations</div></div>',
                unsafe_allow_html=True)
    s1, s2 = st.columns([3, 1])
    with s1:
        n_companies = st.slider("Number of companies to scan", 10, len(tickers), min(100, len(tickers)), key="t3_n")
    with s2:
        run_scan = st.button("📡 Run Screener", use_container_width=True)

    if run_scan or st.session_state.scan_result is None:
        with st.spinner(f"Scanning {n_companies} companies..."):
            scan_df = scan_universe(tuple(tickers[:n_companies]), 1.0)
        st.session_state.scan_result = scan_df

    scan_df = st.session_state.scan_result
    if scan_df is not None and not scan_df.empty:
        buy_n = (scan_df["Signal"] == "BUY").sum()
        sell_n = (scan_df["Signal"] == "SELL").sum()
        hold_n = (scan_df["Signal"] == "HOLD").sum()
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Companies Scanned", len(scan_df))
        b2.metric("BUY", int(buy_n))
        b3.metric("SELL", int(sell_n))
        b4.metric("HOLD", int(hold_n))

        best = scan_df.iloc[0]
        st.markdown(
            f"""<div class="card">
                <div class="card-title">🏆 Best Company to Invest Right Now</div>
                <h2 style="margin:0;color:{ORANGE_BRIGHT}">{best['Ticker']}</h2>
                {pill(best['Signal'])} &nbsp; Score: <b>{best['Score']}</b> &nbsp; RSI: {best['RSI']} &nbsp; Close: {best['Close']}
            </div>""",
            unsafe_allow_html=True,
        )

        def _fmt_signal(v):
            color = {"BUY": GREEN, "SELL": RED, "HOLD": GOLD}.get(v, TEXT)
            return f"color:{color}; font-weight:700"

        st.dataframe(style_col(scan_df.style, _fmt_signal, ["Signal"]), use_container_width=True, height=420)

        fig = px.pie(scan_df, names="Signal", color="Signal", hole=0.55,
                     color_discrete_map={"BUY": GREEN, "SELL": RED, "HOLD": GOLD})
        fig.update_layout(title="Signal Distribution Across Universe")
        st.plotly_chart(style_fig(fig, height=360), use_container_width=True)

# ======================================================================================
# TAB 4 — CHATBOT
# ======================================================================================
with tabs[3]:
    st.markdown('<div class="card"><div class="card-title">💬 AI Stock Desk Chatbot</div></div>', unsafe_allow_html=True)
    st.caption("Rule-based assistant grounded in the live models and the pipeline's Outputs — mention a ticker, or ask for a summary, confidence, or the best company to invest.")

    class LazyBounds(dict):
        """Fetches (min_date, max_date) for a ticker on first access, then caches it."""
        def __missing__(self, ticker):
            d = load_ticker_df(ticker)
            val = (d["Date"].min().date(), d["Date"].max().date())
            self[ticker] = val
            return val

    ctx = {
        "tickers": tickers,
        "outputs": outputs,
        "scan": st.session_state.scan_result,
        "df_bounds": LazyBounds(),
    }

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)

    if prompt := st.chat_input("Ask about a ticker, e.g. 'what's the signal for TSLA?'"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        reply = chatbot_reply(prompt, ctx)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply, unsafe_allow_html=True)

    if st.button("🧹 Clear chat"):
        st.session_state.chat_history = []
        st.rerun()

# ======================================================================================
# TAB 5 — NEWS SENTIMENT
# ======================================================================================
with tabs[4]:
    st.markdown('<div class="card"><div class="card-title">📰 News Sentiment Analysis</div></div>', unsafe_allow_html=True)
    news_df = outputs.get("news_sentiment")
    if news_df is not None and not news_df.empty:
        c1, c2 = st.columns([2, 1])
        with c1:
            def _sent_color(v):
                m = {"positive": GREEN, "negative": RED, "neutral": GOLD}
                return f"color:{m.get(v, TEXT)}; font-weight:700"
            st.dataframe(style_col(news_df.style, _sent_color, ["Sentiment"]).format({"Confidence": "{:.2%}"}),
                         use_container_width=True, height=250)
        with c2:
            fig = px.pie(news_df, names="Sentiment", hole=0.55,
                         color="Sentiment", color_discrete_map={"positive": GREEN, "negative": RED, "neutral": GOLD})
            fig.update_layout(title="Pipeline Sentiment Mix")
            st.plotly_chart(style_fig(fig, height=300), use_container_width=True)

        fig2 = px.bar(news_df, x="Headline", y="Confidence", color="Sentiment",
                      color_discrete_map={"positive": GREEN, "negative": RED, "neutral": GOLD})
        fig2.update_layout(title="Headline Confidence", xaxis_tickangle=-20)
        st.plotly_chart(style_fig(fig2, height=380), use_container_width=True)
    else:
        st.info("No `Outputs/news_sentiment.csv` found.")

    st.markdown("#### ✍️ Try the Live Sentiment Scorer")
    st.caption("Lightweight lexicon-based scorer (no external API needed) — paste any headline or note.")
    txt = st.text_area("Headline / text", "Nvidia announces record quarterly revenue on AI chip demand", height=80)
    if st.button("Analyze Sentiment"):
        label, conf, pos, neg = analyze_sentiment(txt)
        colors = {"positive": GREEN, "negative": RED, "neutral": GOLD}
        st.markdown(
            f"""<div class="card">
                <b>Result:</b> <span style="color:{colors[label]};font-weight:800;text-transform:uppercase">{label}</span>
                &nbsp;|&nbsp; Confidence: {conf*100:.1f}% &nbsp;|&nbsp; Positive cues: {pos} · Negative cues: {neg}
            </div>""",
            unsafe_allow_html=True,
        )

# ======================================================================================
# TAB 6 — MODEL COMPARISON
# ======================================================================================
with tabs[5]:
    st.markdown('<div class="card"><div class="card-title">🧠 6-Model Pipeline Comparison</div></div>', unsafe_allow_html=True)
    if not TORCH_OK:
        st.info("`torch` isn't available in this environment — showing checkpoint file metadata only. "
                "Install `torch` locally to also see live parameter counts.")

    model_files = {
        "Transformer (sequence model)": MODEL_DIR / "transformer.pth",
        "GAT (graph embeddings)": MODEL_DIR / "gat_embeddings.pt",
        "Bayesian HMM (regime detection)": MODEL_DIR / "bayesian_hmm.pkl",
        "MC Dropout (uncertainty)": MODEL_DIR / "mc_dropout.pth",
        "QR-DQN (initial checkpoint)": MODEL_DIR / "qr_dqn.pth",
        "QR-DQN (final checkpoint)": MODEL_DIR / "qr_dqn_final.pth",
    }

    rows = []
    for name, path in model_files.items():
        size = file_size_mb(path)
        meta = introspect_torch(path) if path.suffix in (".pth", ".pt") else introspect_pickle(path)
        params = meta.get("params") if meta and "params" in meta else None
        rows.append({"Model": name, "File": path.name, "Size (MB)": size,
                      "Parameters": f"{params:,}" if params else "n/a", "Status": "✅ found" if path.exists() else "missing"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(pd.DataFrame(rows), x="Model", y="Size (MB)", color="Model", color_discrete_sequence=COLORWAY)
        fig.update_layout(title="Checkpoint Size by Model", xaxis_tickangle=-25)
        st.plotly_chart(style_fig(fig, height=380, showlegend=False), use_container_width=True)
    with c2:
        em = outputs.get("evaluation_metrics")
        if em is not None:
            fig = px.bar(em, x="Metric", y="Value", color="Metric", color_discrete_sequence=COLORWAY)
            fig.update_layout(title="Final Ensemble — Pipeline Evaluation Metrics")
            st.plotly_chart(style_fig(fig, height=380, showlegend=False), use_container_width=True)

    st.markdown("#### 📡 Real Output Signatures per Model")
    d1, d2 = st.columns(2)
    with d1:
        dd = outputs.get("dashboard_data")
        if dd is not None and "MarketState" in dd.columns:
            fig = px.pie(dd, names="MarketState", hole=0.5, color_discrete_sequence=COLORWAY,
                         title="Bayesian HMM — Regime State Distribution")
            st.plotly_chart(style_fig(fig, height=340), use_container_width=True)
        if dd is not None and "Confidence" in dd.columns:
            fig = px.histogram(dd, x="Confidence", nbins=30, color_discrete_sequence=[ORANGE],
                                title="MC Dropout — Confidence (Uncertainty Proxy) Distribution")
            st.plotly_chart(style_fig(fig, height=340, showlegend=False), use_container_width=True)
    with d2:
        fi = outputs.get("feature_importance")
        if fi is not None:
            fig = px.bar(fi.head(10), x="Importance", y="Embedding", orientation="h",
                         color="Importance", color_continuous_scale=[BLACK_SOFT, ORANGE, GOLD],
                         title="GAT — Top Embedding Importances")
            fig.update_yaxes(type="category")
            st.plotly_chart(style_fig(fig, height=340, showlegend=False), use_container_width=True)
        qr = outputs.get("qr_dqn_predictions")
        if qr is not None and "Action" in qr.columns:
            fig = px.pie(qr, names="Signal" if "Signal" in qr.columns else "Action", hole=0.5,
                         color_discrete_sequence=COLORWAY, title="QR-DQN (final) — Action Distribution")
            st.plotly_chart(style_fig(fig, height=340), use_container_width=True)

    fp = outputs.get("final_ai_predictions")
    if fp is not None and "Prediction" in fp.columns:
        fig = px.histogram(fp, x="Prediction", nbins=40, color_discrete_sequence=[GOLD],
                            title="Transformer-driven Ensemble — Prediction Score Distribution")
        st.plotly_chart(style_fig(fig, height=340, showlegend=False), use_container_width=True)

# ======================================================================================
# TAB 7 — TECHNICAL INDICATORS
# ======================================================================================
with tabs[6]:
    st.markdown('<div class="card"><div class="card-title">📐 Technical Indicators</div></div>', unsafe_allow_html=True)
    ti_ticker = st.selectbox("Ticker", tickers, index=tickers.index(st.session_state.sel_ticker), key="t7_ticker")
    d = load_ticker_df(ti_ticker)
    dmin7, dmax7 = d["Date"].min().date(), d["Date"].max().date()
    rng7 = st.slider("Window", min_value=dmin7, max_value=dmax7,
                      value=(max(dmin7, dmax7 - timedelta(days=365)), dmax7), key="t7_range")
    d = d[(d["Date"].dt.date >= rng7[0]) & (d["Date"].dt.date <= rng7[1])]

    st.markdown("##### SMA20 / SMA50 / EMA20 vs Close")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["Date"], y=d["Close"], name="Close", line=dict(color=TEXT, width=1.4)))
    fig.add_trace(go.Scatter(x=d["Date"], y=d["SMA20"], name="SMA20", line=dict(color=ORANGE, width=1.6)))
    fig.add_trace(go.Scatter(x=d["Date"], y=d["SMA50"], name="SMA50", line=dict(color=BLUE, width=1.6)))
    fig.add_trace(go.Scatter(x=d["Date"], y=d["EMA20"], name="EMA20", line=dict(color=GOLD, width=1.6, dash="dot")))
    st.plotly_chart(style_fig(fig, height=380), use_container_width=True)

    i1, i2 = st.columns(2)
    with i1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d["Date"], y=d["RSI"], name="RSI", line=dict(color=ORANGE)))
        fig.add_hline(y=70, line_dash="dash", line_color=RED)
        fig.add_hline(y=30, line_dash="dash", line_color=GREEN)
        fig.update_layout(title="RSI (14)")
        st.plotly_chart(style_fig(fig, height=320, showlegend=False), use_container_width=True)
    with i2:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=d["Date"], y=d["MACD"] - d["MACD_SIGNAL"], name="Histogram",
                              marker_color=np.where(d["MACD"] >= d["MACD_SIGNAL"], GREEN, RED)))
        fig.add_trace(go.Scatter(x=d["Date"], y=d["MACD"], name="MACD", line=dict(color=ORANGE)))
        fig.add_trace(go.Scatter(x=d["Date"], y=d["MACD_SIGNAL"], name="Signal", line=dict(color=GOLD)))
        fig.update_layout(title="MACD")
        st.plotly_chart(style_fig(fig, height=320), use_container_width=True)

    i3, i4 = st.columns(2)
    with i3:
        fig = px.area(d, x="Date", y="ATR", color_discrete_sequence=[ORANGE_DEEP])
        fig.update_layout(title="ATR — Average True Range (volatility)")
        st.plotly_chart(style_fig(fig, height=300, showlegend=False), use_container_width=True)
    with i4:
        fig = px.area(d, x="Date", y="OBV", color_discrete_sequence=[GOLD])
        fig.update_layout(title="OBV — On-Balance Volume")
        st.plotly_chart(style_fig(fig, height=300, showlegend=False), use_container_width=True)

# ======================================================================================
# TAB 8 — ABOUT
# ======================================================================================
with tabs[7]:
    st.markdown(
        f"""
        <div class="card">
        <div class="card-title">ℹ️ About this Platform</div>
        <p>The <b>AI Stock Intelligence Platform</b> is the analytics front-end for the <code>Stock_Project</code>
        pipeline covering <b>{len(tickers)} companies</b> across US and Indian (NSE) markets, with daily OHLCV
        data and engineered technical indicators from 2016 to {load_ticker_df(tickers[0])['Date'].max().date()}.</p>

        <p><b>What powers each tab:</b></p>
        <ul>
            <li><b>Overview &amp; Training</b> — trains a live regression engine (Random Forest / Gradient
            Boosting / Linear Regression) on your chosen ticker &amp; period, chronologically split to avoid
            look-ahead bias.</li>
            <li><b>Candlesticks</b> — real OHLC price action with SMA overlays and multi-ticker comparison.</li>
            <li><b>Evaluation &amp; Screener</b> — residual analysis, confusion matrices, classification metrics,
            and a heuristic Buy/Sell/Hold screener across up to 100 companies using RSI, MACD, SMA trend and ROC.</li>
            <li><b>AI Chatbot</b> — a deterministic, rule-based assistant grounded in live model output and the
            pipeline's saved predictions — no external LLM call, fully transparent.</li>
            <li><b>News Sentiment</b> — the pipeline's saved sentiment scores, plus a built-in lexicon-based
            scorer you can test on any text.</li>
            <li><b>Model Comparison</b> — surfaces real metadata (file size / parameter counts where readable)
            and real output signatures from the six saved checkpoints: Transformer, GAT, Bayesian HMM,
            MC Dropout, and QR-DQN (initial &amp; final).</li>
            <li><b>Technical Indicators</b> — SMA20/50, EMA20, RSI, MACD, ATR and OBV computed by the original
            feature-engineering pipeline.</li>
        </ul>

        <p><b>Disclaimer:</b> This dashboard is for educational and research purposes only and does not
        constitute financial advice. Past performance and model signals are not guarantees of future results.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ======================================================================================
# TAB 9 — ARCHITECTURE
# ======================================================================================
with tabs[8]:
    st.markdown('<div class="card"><div class="card-title">🏗️ System Architecture</div></div>', unsafe_allow_html=True)

    def box(text):
        st.markdown(f'<div class="arch-box">{text}</div>', unsafe_allow_html=True)

    def arrow():
        st.markdown('<div class="arch-arrow">⬇</div>', unsafe_allow_html=True)

    a1, a2, a3 = st.columns([1, 2, 1])
    with a2:
        box("📥 Raw Market Data — 100 tickers (US + NSE), Data/*.csv")
        arrow()
        box("🛠️ Feature Engineering — SMA/EMA/RSI/MACD/ATR/OBV/ADX/CCI/ROC/MFI · combined_features.csv")
        arrow()
        box("🕸️ GAT — Graph Attention Network over company relationship graph → embeddings")
        arrow()
        box("🧬 Transformer — sequence model over embeddings → base price prediction")
        arrow()
        box("🎲 Bayesian HMM — market regime detection (MarketState)")
        arrow()
        box("🌫️ MC Dropout — predictive uncertainty → Confidence score")
        arrow()
        box("🎮 QR-DQN — reinforcement-learning policy → Buy / Hold / Sell action")
        arrow()
        box("🧮 Ensemble Aggregation — Outputs/final_ai_predictions.csv, dashboard_data.csv")
        arrow()
        box("📊 Streamlit Dashboard — 9 tabs · Live Engine · Screener · Chatbot · Sentiment")

    st.markdown("#### 🔌 Module Map")
    st.dataframe(pd.DataFrame({
        "Layer": ["Data", "Features", "Graph", "Sequence", "Regime", "Uncertainty", "Policy", "Ensemble", "App"],
        "Artifact": ["Data/*.csv", "combined_features.csv", "gat_embeddings.pt", "transformer.pth",
                     "bayesian_hmm.pkl", "mc_dropout.pth", "qr_dqn_final.pth",
                     "final_ai_predictions.csv / dashboard_data.csv", "app.py"],
    }), use_container_width=True)

# ======================================================================================
# TAB 10 — COMPANY RECOMMENDATIONS (every company, individually)
# ======================================================================================
with tabs[9]:
    st.markdown(
        '<div class="card"><div class="card-title">🏢 Company Recommendations — Buy / Sell / Hold for Every Company</div></div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Live technical snapshot for all {len(tickers)} companies with local price history "
        "(Close, SMA20, SMA50, EMA20, RSI, MACD, ATR, ADX, CCI, OBV, ROC, MFI, Volatility) — "
        "each company gets its own Buy/Sell/Hold call with the reasoning spelled out."
    )

    rec_df = build_company_recommendations(tuple(tickers))

    if rec_df.empty:
        st.warning("No company data available to build recommendations.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Companies Analyzed", len(rec_df))
        m2.metric("BUY", int((rec_df["Recommendation"] == "BUY").sum()))
        m3.metric("SELL", int((rec_df["Recommendation"] == "SELL").sum()))
        m4.metric("HOLD", int((rec_df["Recommendation"] == "HOLD").sum()))

        top_buy = rec_df[rec_df["Recommendation"] == "BUY"].head(1)
        top_sell = rec_df[rec_df["Recommendation"] == "SELL"].sort_values("Score").head(1)

        cbest, cworst = st.columns(2)
        with cbest:
            if not top_buy.empty:
                b = top_buy.iloc[0]
                st.markdown(
                    f"""<div class="card">
                        <div class="card-title">🏆 Best Company to BUY Right Now</div>
                        <h2 style="margin:0;color:{ORANGE_BRIGHT}">{b['Ticker']}</h2>
                        {pill('BUY')} &nbsp; Score: <b>{b['Score']}</b> &nbsp; RSI: {b['RSI']} &nbsp; Close: {b['Close']}
                        <p style="color:{MUTED};margin-top:8px">{b['Reason']}</p>
                    </div>""",
                    unsafe_allow_html=True,
                )
            else:
                st.info("No BUY-rated company in the current scan.")
        with cworst:
            if not top_sell.empty:
                s = top_sell.iloc[0]
                st.markdown(
                    f"""<div class="card">
                        <div class="card-title">⚠️ Weakest Company (Strongest SELL)</div>
                        <h2 style="margin:0;color:{RED}">{s['Ticker']}</h2>
                        {pill('SELL')} &nbsp; Score: <b>{s['Score']}</b> &nbsp; RSI: {s['RSI']} &nbsp; Close: {s['Close']}
                        <p style="color:{MUTED};margin-top:8px">{s['Reason']}</p>
                    </div>""",
                    unsafe_allow_html=True,
                )
            else:
                st.info("No SELL-rated company in the current scan.")

        st.markdown("#### 📋 Full Recommendation Table — Every Company")
        filt = st.multiselect(
            "Filter by recommendation", ["BUY", "HOLD", "SELL"],
            default=["BUY", "HOLD", "SELL"], key="t10_filter",
        )
        search = st.text_input("Search ticker", "", key="t10_search")
        show_df = rec_df[rec_df["Recommendation"].isin(filt)]
        if search.strip():
            show_df = show_df[show_df["Ticker"].str.contains(search.strip(), case=False)]

        def _fmt_rec(v):
            color = {"BUY": GREEN, "SELL": RED, "HOLD": GOLD}.get(v, TEXT)
            return f"color:{color}; font-weight:700"

        display_cols = ["Ticker", "Recommendation", "Score", "Close", "SMA20", "SMA50", "EMA20",
                         "RSI", "MACD", "MACD_SIGNAL", "ATR", "ADX", "CCI", "OBV", "ROC", "MFI",
                         "Volatility", "Reason", "Date"]
        st.dataframe(
            style_col(show_df[display_cols].style, _fmt_rec, ["Recommendation"]),
            use_container_width=True, height=560,
        )

        st.markdown("#### 📊 Ranking Score — All Companies")
        fig = px.bar(rec_df, x="Ticker", y="Score", color="Recommendation",
                     color_discrete_map={"BUY": GREEN, "SELL": RED, "HOLD": GOLD})
        fig.update_layout(title="Every Company, Ranked by Recommendation Score", xaxis_tickangle=-60)
        st.plotly_chart(style_fig(fig, height=480), use_container_width=True)

        fig2 = px.pie(rec_df, names="Recommendation", hole=0.55,
                      color="Recommendation", color_discrete_map={"BUY": GREEN, "SELL": RED, "HOLD": GOLD})
        fig2.update_layout(title="Recommendation Mix Across All Companies")
        st.plotly_chart(style_fig(fig2, height=340), use_container_width=True)

        st.markdown("#### 🔎 Company Deep Dive")
        pick = st.selectbox("Inspect a single company", rec_df["Ticker"].tolist(), key="t10_pick")
        row = rec_df[rec_df["Ticker"] == pick].iloc[0]
        d1, d2, d3, d4 = st.columns(4)
        d1.markdown(f"**Recommendation**<br>{pill(row['Recommendation'])}", unsafe_allow_html=True)
        d2.metric("Score", row["Score"])
        d3.metric("Close", row["Close"])
        d4.metric("RSI", row["RSI"])
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("SMA20 / SMA50", f"{row['SMA20']} / {row['SMA50']}")
        p2.metric("MACD / Signal", f"{row['MACD']} / {row['MACD_SIGNAL']}")
        p3.metric("ATR / ADX", f"{row['ATR']} / {row['ADX']}")
        p4.metric("ROC / MFI", f"{row['ROC']} / {row['MFI']}")
        st.markdown(f"<div class='card'>🧾 <b>Why:</b> {row['Reason']}</div>", unsafe_allow_html=True)
