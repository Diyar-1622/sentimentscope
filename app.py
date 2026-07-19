"""
SentimentScope — Real-Time Sentiment Analysis Dashboard
Streamlit app: single text + batch CSV sentiment analysis
Run: streamlit run app.py
Note: Uses TextBlob (lightweight) by default. Swap to HuggingFace for higher accuracy.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import re
import io

# Try HuggingFace first, fall back to TextBlob
HF_AVAILABLE = False
try:
    from transformers import pipeline as hf_pipeline
    HF_AVAILABLE = True
except ImportError:
    pass

try:
    from textblob import TextBlob
    TB_AVAILABLE = True
except ImportError:
    TB_AVAILABLE = False

st.set_page_config(page_title="SentimentScope", page_icon="💬", layout="wide")

# ── Sentiment engine ─────────────────────────────────────────────────────────
@st.cache_resource
def load_hf_model():
    if HF_AVAILABLE:
        return hf_pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    return None

def analyze_text(text, model=None):
    text = text.strip()
    if not text:
        return {"label": "NEUTRAL", "score": 0.5}
    if model:
        result = model(text[:512])[0]
        return {"label": result["label"], "score": result["score"]}
    elif TB_AVAILABLE:
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        if polarity > 0.1:
            label, score = "POSITIVE", min(0.5 + polarity, 0.99)
        elif polarity < -0.1:
            label, score = "NEGATIVE", min(0.5 - polarity, 0.99)
        else:
            label, score = "NEUTRAL", 0.5 + abs(polarity)
        return {"label": label, "score": score}
    else:
        # Ultra-minimal fallback
        pos_words = {"good","great","excellent","amazing","love","best","fantastic","wonderful","happy","perfect"}
        neg_words = {"bad","terrible","awful","hate","worst","horrible","disappointing","poor","ugly","broken"}
        words = set(re.findall(r'\w+', text.lower()))
        pos = len(words & pos_words)
        neg = len(words & neg_words)
        if pos > neg:
            return {"label": "POSITIVE", "score": 0.75}
        elif neg > pos:
            return {"label": "NEGATIVE", "score": 0.75}
        return {"label": "NEUTRAL", "score": 0.55}

@st.cache_data
def get_sample_reviews():
    reviews = [
        ("The product quality exceeded my expectations! Would definitely buy again.", "POSITIVE"),
        ("Terrible experience. Customer service was unhelpful and the product broke in a week.", "NEGATIVE"),
        ("Delivery was fast and the item looks exactly like the photo.", "POSITIVE"),
        ("Average product, nothing special but does the job.", "NEUTRAL"),
        ("Absolutely love this! Best purchase I've made this year.", "POSITIVE"),
        ("Very disappointed. Not worth the price at all.", "NEGATIVE"),
        ("Good value for money. Solid build quality.", "POSITIVE"),
        ("Shipping took forever and packaging was damaged.", "NEGATIVE"),
        ("It's okay. Works as described but not exceptional.", "NEUTRAL"),
        ("Outstanding customer support! They resolved my issue immediately.", "POSITIVE"),
        ("Product stopped working after 3 days. Complete waste of money.", "NEGATIVE"),
        ("Exactly what I needed. Simple, effective, reliable.", "POSITIVE"),
        ("The instructions were confusing but the product itself is decent.", "NEUTRAL"),
        ("I'm extremely happy with this purchase. Highly recommend!", "POSITIVE"),
        ("Do not buy. Mine arrived broken and they refused a refund.", "NEGATIVE"),
    ] * 10  # 150 rows
    np.random.seed(42)
    df = pd.DataFrame(reviews[:150], columns=["review_text", "true_label"])
    df["date"] = pd.date_range("2024-01-01", periods=150, freq="2D")
    return df

XQUIK_TEXT_COLUMNS = ("text", "tweet", "full_text", "content", "body", "message", "caption")

def get_default_text_column(columns):
    normalized = {str(column).strip().lower(): column for column in columns}
    for column in XQUIK_TEXT_COLUMNS:
        if column in normalized:
            return normalized[column]
    return columns[0] if len(columns) else None

# ── Header ────────────────────────────────────────────────────────────────────
hf_model = load_hf_model()

st.title("💬 SentimentScope")
st.caption("Real-Time Sentiment Analysis · Built by Diyar Batyrkhan")

engine_label = "🤗 DistilBERT (HuggingFace)" if hf_model else ("📖 TextBlob" if TB_AVAILABLE else "⚡ Keyword Fallback")
st.info(f"Engine: {engine_label}  |  For production accuracy, use DistilBERT: `pip install transformers torch`")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["✏️ Single Text Analysis", "📁 Batch CSV Analysis", "📊 Demo Dataset"])

# ── TAB 1: Single Text ───────────────────────────────────────────────────────
with tab1:
    st.markdown("### Analyze Any Text")
    sample_texts = [
        "Choose a sample...",
        "The product quality exceeded my expectations! Would definitely buy again.",
        "Terrible experience. Customer service was unhelpful and the product broke in a week.",
        "Delivery was on time but the packaging could be improved.",
    ]
    sample = st.selectbox("Quick samples:", sample_texts)
    text_input = st.text_area(
        "Or type your own text:",
        value="" if sample == "Choose a sample..." else sample,
        height=120,
        placeholder="Paste any review, tweet, comment, or feedback here..."
    )

    if st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True):
        if text_input.strip():
            result = analyze_text(text_input, hf_model)
            label = result["label"]
            score = result["score"]

            color_map = {"POSITIVE": "#2ecc71", "NEGATIVE": "#e74c3c", "NEUTRAL": "#f39c12"}
            emoji_map = {"POSITIVE": "😊", "NEGATIVE": "😠", "NEUTRAL": "😐"}
            color = color_map.get(label, "#3498db")
            emoji = emoji_map.get(label, "🤔")

            col1, col2, col3 = st.columns(3)
            col1.markdown(f"""
            <div style='text-align:center; padding:20px; border-radius:12px; background:{color}22; border:2px solid {color}'>
                <div style='font-size:40px'>{emoji}</div>
                <div style='font-size:24px; font-weight:bold; color:{color}'>{label}</div>
            </div>""", unsafe_allow_html=True)
            col2.metric("Confidence", f"{score:.1%}")
            col3.metric("Characters", len(text_input))

            # Confidence bar
            fig = go.Figure(go.Bar(
                x=[score], y=["Confidence"], orientation="h",
                marker_color=color, text=[f"{score:.1%}"], textposition="inside"
            ))
            fig.update_layout(height=80, margin=dict(l=0, r=0, t=0, b=0),
                              xaxis=dict(range=[0, 1], showticklabels=False),
                              showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Please enter some text to analyze.")

# ── TAB 2: Batch CSV ─────────────────────────────────────────────────────────
with tab2:
    st.markdown("### Batch Sentiment — Upload a CSV")
    st.caption("Your CSV must have a column with text data. Download the sample below to test.")

    sample_df = get_sample_reviews()[["review_text", "date"]]
    csv_buffer = io.BytesIO()
    sample_df.to_csv(csv_buffer, index=False)
    st.download_button("⬇️ Download Sample CSV (150 reviews)", csv_buffer.getvalue(),
                       "sample_reviews.csv", "text/csv")

    uploaded = st.file_uploader("Upload your CSV:", type=["csv"])
    if uploaded:
        df_upload = pd.read_csv(uploaded)
        columns = df_upload.columns.tolist()
        default_text_col = get_default_text_column(columns)
        default_index = columns.index(default_text_col) if default_text_col in columns else 0
        text_col = st.selectbox(
            "Select the text column:",
            columns,
            index=default_index,
            help="Xquik exports are detected from text, tweet, full_text, content, body, message, or caption columns.",
        )

        if st.button("🚀 Run Batch Analysis", type="primary"):
            text_values = df_upload[text_col].fillna("").astype(str).str.strip()
            if text_values.empty or not text_values.astype(bool).any():
                st.warning("The selected column does not contain any text to analyze.")
            else:
                with st.spinner("Analyzing all rows..."):
                    results = []
                    prog = st.progress(0)
                    total_rows = len(text_values)
                    for i, row in enumerate(text_values):
                        r = analyze_text(row, hf_model) if row else {"label": "NEUTRAL", "score": 0.5}
                        results.append(r)
                        prog.progress((i + 1) / total_rows)

                    df_upload["sentiment"] = [r["label"] for r in results]
                    df_upload["confidence"] = [r["score"] for r in results]

                # Summary
                counts = df_upload["sentiment"].value_counts()
                col1, col2, col3 = st.columns(3)
                col1.metric("😊 Positive", counts.get("POSITIVE", 0))
                col2.metric("😠 Negative", counts.get("NEGATIVE", 0))
                col3.metric("😐 Neutral", counts.get("NEUTRAL", 0))

                fig_pie = px.pie(names=counts.index, values=counts.values,
                                 color=counts.index,
                                 color_discrete_map={"POSITIVE": "#2ecc71", "NEGATIVE": "#e74c3c", "NEUTRAL": "#f39c12"},
                                 title="Sentiment Breakdown")
                st.plotly_chart(fig_pie, use_container_width=True)

                st.dataframe(df_upload, use_container_width=True)
                st.download_button("⬇️ Download Results CSV",
                                   df_upload.to_csv(index=False).encode(),
                                   "sentiment_results.csv", "text/csv")

# ── TAB 3: Demo Dataset ───────────────────────────────────────────────────────
with tab3:
    st.markdown("### Pre-loaded Demo: 150 Product Reviews")
    df_demo = get_sample_reviews()

    with st.spinner("Running sentiment on demo dataset..."):
        df_demo["predicted"] = [analyze_text(t, hf_model)["label"] for t in df_demo["review_text"]]
        df_demo["confidence"] = [analyze_text(t, hf_model)["score"] for t in df_demo["review_text"]]

    counts = df_demo["predicted"].value_counts()
    col1, col2, col3 = st.columns(3)
    col1.metric("😊 Positive", counts.get("POSITIVE", 0))
    col2.metric("😠 Negative", counts.get("NEGATIVE", 0))
    col3.metric("😐 Neutral", counts.get("NEUTRAL", 0))

    col_a, col_b = st.columns(2)
    with col_a:
        fig1 = px.pie(names=counts.index, values=counts.values,
                      color=counts.index,
                      color_discrete_map={"POSITIVE": "#2ecc71", "NEGATIVE": "#e74c3c", "NEUTRAL": "#f39c12"},
                      title="Distribution")
        st.plotly_chart(fig1, use_container_width=True)
    with col_b:
        # Trend over time
        df_demo["date"] = pd.to_datetime(df_demo["date"])
        df_trend = df_demo.groupby([df_demo["date"].dt.to_period("W"), "predicted"]).size().unstack(fill_value=0)
        df_trend.index = df_trend.index.astype(str)
        fig2 = px.line(df_trend, title="Weekly Sentiment Trend",
                       color_discrete_map={"POSITIVE": "#2ecc71", "NEGATIVE": "#e74c3c", "NEUTRAL": "#f39c12"})
        st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(df_demo[["review_text", "predicted", "confidence"]].head(20), use_container_width=True)

st.markdown("---")
st.caption("Built by Diyar Batyrkhan · github.com/Diyar-1622/sentimentscope · diyar.1batyrkhan@gmail.com")
