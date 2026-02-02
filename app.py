import re
import streamlit as st
import nltk
import pandas as pd

from nltk.sentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Sentiment Visualizer (VADER)", page_icon="😊", layout="centered")

st.title("Sentiment Analysis Visualizer")
st.caption(
    "Sentiment analyzer powered by NLTK VADER.\n\n"
    "✅ Uses raw text (minimal cleanup) to preserve VADER’s negation/intensity handling.\n"
    "🟡 Updated neutral handling: if the *neutral score is high* (e.g., “The quality is okay”), "
    "the label will be Neutral even if the compound is slightly positive.\n"
    "🧩 Includes small, transparent rule-overrides for common edge phrases.\n"
    "📊 Batch mode includes a sentiment distribution chart + tabular results by label."
)

@st.cache_resource
def _ensure_nltk_and_sia():
    nltk.download("vader_lexicon", quiet=True)
    sia = SentimentIntensityAnalyzer()

    # Small unigram tweaks (VADER lexicon is unigram-based)
    sia.lexicon.update({
        "unhelpful": -2.5,
        "buggy": -2.0,
        "worthless": -3.0,
    })
    return sia

sia = _ensure_nltk_and_sia()

# -----------------------------
# Minimal cleanup (keep punctuation + apostrophes)
# -----------------------------
def minimal_clean(text: str) -> str:
    text = text.replace("\u2019", "'")  # smart apostrophe → '
    text = re.sub(r"\s+", " ", text).strip()
    return text

# -----------------------------
# Transparent rule overrides (phrases)
# -----------------------------
NEGATIVE_PHRASES = [
    r"\bdo not recommend\b",
    r"\bdon't recommend\b",
    r"\bnot recommend\b",
    r"\bcannot recommend\b",
    r"\bnot helpful\b",
    r"\bwas not helpful\b",
    r"\bnot (very )?good\b",
    r"\bnot worth\b",
]

NEUTRAL_PHRASES = [
    r"\bno strong feelings\b",
    r"\bno strong feeling\b",
    r"\bno opinion\b",
    r"\bthe quality is ok\b",
    r"\bthe quality is okay\b",
    r"\bit is okay\b",
    r"\bit's okay\b",
    r"\bit is ok\b",
    r"\bit's ok\b",
]

def apply_overrides(text: str):
    t = text.lower()

    for pat in NEUTRAL_PHRASES:
        if re.search(pat, t):
            return "neutral", {"reason": f"matched neutral phrase: {pat}"}

    for pat in NEGATIVE_PHRASES:
        if re.search(pat, t):
            return "negative", {"reason": f"matched negative phrase: {pat}"}

    return None, None

# -----------------------------
# Labeling logic (compound + neutral-aware)
# -----------------------------
def label_from_scores(scores: dict, neutral_threshold: float = 0.65, compound_neutral_band: float = 0.25):
    """
    VADER’s default label uses compound only. That can over-call mild positives
    even when the neutral proportion is dominant (e.g., “okay”, “fine”).

    Rules:
      1) If neu >= neutral_threshold => Neutral
      2) Else if abs(compound) <= compound_neutral_band AND neu is the largest component => Neutral
      3) Else fall back to classic compound thresholds.
    """
    compound = float(scores.get("compound", 0.0))
    pos = float(scores.get("pos", 0.0))
    neu = float(scores.get("neu", 0.0))
    neg = float(scores.get("neg", 0.0))

    if neu >= neutral_threshold:
        return "neutral", {"reason": f"neutral score >= {neutral_threshold:.2f}"}

    if abs(compound) <= compound_neutral_band and neu >= pos and neu >= neg:
        return "neutral", {"reason": f"dominant neutral within compound band (±{compound_neutral_band:.2f})"}

    # Default VADER thresholds
    if compound > 0.05:
        return "positive", {}
    elif compound < -0.05:
        return "negative", {}
    else:
        return "neutral", {}

def predict_sentiment(text: str, neutral_threshold: float, compound_neutral_band: float):
    cleaned = minimal_clean(text)

    # 1) Phrase overrides first (explicit intent)
    override_label, override_meta = apply_overrides(cleaned)

    # 2) VADER scores on cleaned text
    scores = sia.polarity_scores(cleaned)

    # 3) Neutral-aware labeling
    label, label_meta = label_from_scores(
        scores,
        neutral_threshold=neutral_threshold,
        compound_neutral_band=compound_neutral_band,
    )

    # 4) If override fired, use it (keep scores for transparency)
    if override_label is not None:
        label = override_label
        scores = {**scores, **override_meta}
    elif label_meta:
        scores = {**scores, **label_meta}

    return label, scores, cleaned

def sentiment_badge(label: str):
    l = (label or "").lower()
    if l == "positive":
        return "🟢😊 Positive"
    if l == "negative":
        return "🔴😠 Negative"
    if l == "neutral":
        return "🟡😐 Neutral"
    return f"🔵🤔 {label}"

# -----------------------------
# UI
# -----------------------------
with st.sidebar:
    st.header("Mode")
    mode = st.radio("Choose analysis mode", ["Single text", "Batch (multiple lines)"], index=0)

    st.divider()
    st.header("Neutral sensitivity")
    neutral_threshold = st.slider(
        "Force Neutral if neutral score ≥",
        min_value=0.50, max_value=0.90, value=0.65, step=0.05,
        help="Higher = fewer items forced to Neutral. Lower = more items forced to Neutral."
    )
    compound_neutral_band = st.slider(
        "Neutral band for compound (±)",
        min_value=0.05, max_value=0.50, value=0.25, step=0.05,
        help="If compound is near zero AND neutral is dominant, label as Neutral."
    )

    st.divider()
    st.header("Display")
    show_cleaned = st.checkbox("Show cleaned text (what VADER sees)", value=False)
    show_scores = st.checkbox("Show VADER score breakdown", value=True)

    st.divider()
    st.header("Overrides")
    st.caption("If these phrases appear, the app forces a label (keeps VADER scores for reference).")
    with st.expander("Show override phrases"):
        st.write("**Negative phrases**")
        st.code("\n".join(NEGATIVE_PHRASES))
        st.write("**Neutral phrases**")
        st.code("\n".join(NEUTRAL_PHRASES))

uploaded = st.file_uploader("Upload a .txt file (optional)", type=["txt"])
default_text = ""
if uploaded is not None:
    default_text = uploaded.read().decode("utf-8", errors="ignore")

if mode == "Single text":
    text = st.text_area(
        "Enter text to analyze",
        value=default_text,
        height=140,
        placeholder="Try: The quality is okay",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        analyze = st.button("Analyze", type="primary", use_container_width=True)
    with col2:
        clear = st.button("Clear", use_container_width=True)

    if clear:
        st.rerun()

    if analyze:
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            with st.spinner("Analyzing..."):
                label, scores, cleaned = predict_sentiment(text, neutral_threshold, compound_neutral_band)

            st.subheader("Result")
            st.markdown(f"### {sentiment_badge(label)}")

            if show_scores:
                st.write("**Scores / details**")
                st.json(scores)

                st.write("**Compound score**")
                st.progress(max(0.0, min(1.0, (scores.get("compound", 0.0) + 1) / 2)))

            if show_cleaned:
                st.write("**Cleaned text (input to VADER)**")
                st.code(cleaned)

else:
    st.write("**Batch mode:** paste multiple lines or upload a .txt file (one entry per line).")
    text_block = st.text_area(
        "Enter text (one entry per line)",
        value=default_text,
        height=220,
        placeholder="Line 1...\nLine 2...\nLine 3...",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        analyze = st.button("Analyze batch", type="primary", use_container_width=True)
    with col2:
        clear = st.button("Clear", use_container_width=True)

    if clear:
        st.rerun()

    if analyze:
        lines = [ln.strip() for ln in (text_block or "").splitlines() if ln.strip()]
        if not lines:
            st.warning("Please provide at least one non-empty line.")
        else:
            with st.spinner(f"Analyzing {len(lines)} entries..."):
                rows = []
                for i, line in enumerate(lines, start=1):
                    label, scores, cleaned = predict_sentiment(line, neutral_threshold, compound_neutral_band)
                    rows.append({
                        "id": i,
                        "text": line,
                        "sentiment": label,
                        "compound": scores.get("compound"),
                        "pos": scores.get("pos"),
                        "neu": scores.get("neu"),
                        "neg": scores.get("neg"),
                        "label_reason": scores.get("reason", ""),
                        "cleaned": cleaned,
                    })

            df = pd.DataFrame(rows)

            # -----------------------------
            # Graphical analysis
            # -----------------------------
            st.subheader("Sentiment distribution")
            counts = df["sentiment"].value_counts().reindex(["positive", "neutral", "negative"], fill_value=0)
            st.bar_chart(counts)

            m1, m2, m3 = st.columns(3)
            m1.metric("Positive", int(counts.get("positive", 0)))
            m2.metric("Neutral", int(counts.get("neutral", 0)))
            m3.metric("Negative", int(counts.get("negative", 0)))

            # -----------------------------
            # Tabular outputs by sentiment
            # -----------------------------
            st.subheader("Tabular results by sentiment")

            base_cols = ["id", "text", "compound", "pos", "neu", "neg", "label_reason"]
            if show_cleaned:
                base_cols.append("cleaned")

            tab_pos, tab_neu, tab_neg, tab_all = st.tabs(["🟢 Positive", "🟡 Neutral", "🔴 Negative", "All"])
            with tab_pos:
                st.dataframe(df[df["sentiment"] == "positive"][base_cols], use_container_width=True)
            with tab_neu:
                st.dataframe(df[df["sentiment"] == "neutral"][base_cols], use_container_width=True)
            with tab_neg:
                st.dataframe(df[df["sentiment"] == "negative"][base_cols], use_container_width=True)
            with tab_all:
                st.dataframe(df[base_cols + ["sentiment"]], use_container_width=True)
