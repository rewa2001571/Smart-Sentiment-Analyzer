import base64
import re
from pathlib import Path

import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# =========================================================
# Page config (modern layout)
# =========================================================
st.set_page_config(
    page_title="Smart Sentiment Analyzer",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)  # Streamlit recommends set_page_config at top. :contentReference[oaicite:1]{index=1}


# =========================================================
# ---------- Styling (Modern UI Theme) ----------
# =========================================================
def inject_global_css() -> None:
    st.markdown(
        """
        <style>
        /* ---- Global typography ---- */
        html, body, [class*="css"]  {
            font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, "Noto Sans", "Helvetica Neue", sans-serif;
        }

        /* تعديل الحاويات لتقليل المساحات الفارغة */
        .block-container { 
            padding-top: 1.2rem; 
            padding-bottom: 0rem !important; /* إلغاء المساحة السفلية */
        }

        /* إخفاء شعار ستريمليت والمساحة المخصصة له في الأسفل */
        footer {
            visibility: hidden;
            height: 0px;
        }

        /* ---- Nice cards ---- */
        .card {
            background: rgba(255,255,255,0.86);
            border: 1px solid rgba(255,255,255,0.35);
            border-radius: 18px;
            padding: 18px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.12);
            backdrop-filter: blur(10px);
        }

        .card-dark {
            background: rgba(0,0,0,0.55);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 22px;
            padding: 28px;
            box-shadow: 0 16px 38px rgba(0,0,0,0.25);
            backdrop-filter: blur(10px);
            color: white;
            margin-bottom: 15px; /* تقليل الهامش السفلي للبطاقة */
        }
        
        /* تقليل الفجوات بين عناصر Streamlit */
        .stVerticalBlock {
            gap: 0.8rem !important;
        }

        .muted { opacity: 0.85; }
        .hero-title {
            font-size: 2.35rem;
            font-weight: 800;
            margin: 0 0 6px 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 1.05rem;
            line-height: 1.7;
            margin: 0;
            opacity: 0.95;
        }

        div.stButton > button {
            border-radius: 14px !important;
            padding: 0.7rem 1rem !important;
            font-weight: 700 !important;
        }

        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, rgba(108,99,255,1), rgba(20,184,166,1)) !important;
            color: white !important;
            border: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_global_css()


# =========================================================
# Background helper (keeps your original idea, but safer)
# =========================================================
@st.cache_data(show_spinner=False)
def _img_to_base64(path: str) -> str | None:
    p = Path(path)
    if not p.exists():
        return None
    return base64.b64encode(p.read_bytes()).decode("utf-8")


def set_background(image_file: str) -> None:
    encoded = _img_to_base64(image_file)

    # Fallback gradient if file is missing
    if not encoded:
        st.markdown(
            """
            <style>
            .stApp {
                background: radial-gradient(circle at 10% 10%, rgba(108,99,255,0.25), transparent 35%),
                            radial-gradient(circle at 90% 20%, rgba(20,184,166,0.22), transparent 40%),
                            radial-gradient(circle at 50% 90%, rgba(255,140,0,0.15), transparent 45%),
                            linear-gradient(180deg, #0b1020 0%, #070a12 100%);
                background-attachment: fixed;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f"""
        <style>
        .stApp {{
            background:
                radial-gradient(circle at 10% 10%, rgba(108,99,255,0.25), transparent 35%),
                radial-gradient(circle at 90% 20%, rgba(20,184,166,0.22), transparent 40%),
                linear-gradient(rgba(0,0,0,0.35), rgba(0,0,0,0.35)),
                url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# NLTK setup (avoid redownloading every rerun)
# =========================================================
@st.cache_resource(show_spinner=False)
def ensure_nltk() -> None:
    # Download only if missing
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)


ensure_nltk()


# =========================================================
# Load ML artifacts (cached: recommended for models/resources)
# =========================================================
@st.cache_resource(show_spinner=False)
def load_artifacts():
    model_path = Path("sentiment_model.pkl")
    vec_path = Path("tfidf_vectorizer.pkl")

    if not model_path.exists() or not vec_path.exists():
        missing = []
        if not model_path.exists():
            missing.append("sentiment_model.pkl")
        if not vec_path.exists():
            missing.append("tfidf_vectorizer.pkl")
        raise FileNotFoundError("Missing file(s): " + ", ".join(missing))

    model = joblib.load(str(model_path))
    vectorizer = joblib.load(str(vec_path))
    return model, vectorizer


try:
    model, vectorizer = load_artifacts()
except Exception as e:
    set_background("nlp_bg.jpg")
    st.error("I can't load your model/vectorizer files.")
    st.code(str(e))
    st.stop()


# =========================================================
# NLP Preprocessing
# =========================================================
CUSTOM_STOPWORDS = set(stopwords.words("english")) - {
    "not",
    "no",
    "never",
    "so",
    "very",
    "too",
}


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in CUSTOM_STOPWORDS]
    return " ".join(tokens)


SENTIMENT_UI = {
    "Positive": {"emoji": "😊", "label": "Positive"},
    "Neutral": {"emoji": "😐", "label": "Neutral"},
    "Negative": {"emoji": "😠", "label": "Negative"},
}


# =========================================================
# Simple built-in assistant (modern chat UI)
# =========================================================
def assistant_reply(q: str) -> tuple[str, str]:
    q = q.lower().strip()

    if any(x in q for x in ["what does", "what is this system", "system do"]):
        return (
            "The Smart Sentiment Analyzer classifies text into **Positive**, **Neutral**, or **Negative** using NLP + machine learning.",
            "info",
        )

    if any(x in q for x in ["purpose", "why this system"]):
        return (
            "Its purpose is to automatically detect opinions/emotions in text to support analysis of feedback and reviews.",
            "info",
        )

    if "sentiment analysis" in q:
        return (
            "Sentiment analysis is an NLP technique that identifies the emotion/attitude expressed in text.",
            "info",
        )

    if any(x in q for x in ["how does", "how it works"]):
        return (
            "It preprocesses your text, converts it into **TF-IDF** features, then predicts sentiment using a trained ML model.",
            "info",
        )

    if any(x in q for x in ["preprocess", "clean text"]):
        return (
            "Preprocessing includes lowercasing, removing special characters, tokenization, and stopword removal.",
            "info",
        )

    if any(x in q for x in ["tf-idf", "tfidf", "features"]):
        return (
            "**TF-IDF** converts text into numbers based on how important each word is in the document vs the dataset.",
            "info",
        )

    if any(x in q for x in ["model", "algorithm"]):
        return (
            "This app uses a trained machine learning classifier to predict sentiment from TF-IDF features.",
            "info",
        )

    if any(x in q for x in ["dataset", "training data"]):
        return (
            "The model was trained on a labeled sentiment dataset (e.g., review-like text with sentiment labels).",
            "info",
        )

    if any(x in q for x in ["accuracy", "performance"]):
        return (
            "Performance depends on the dataset and domain. If you want, I can show you how to display metrics from your evaluation results.",
            "info",
        )

    if any(x in q for x in ["limitations", "weakness"]):
        return (
            "It may struggle with sarcasm, slang, or very short/ambiguous messages.",
            "warning",
        )

    return ("Ask me about: **TF-IDF**, **preprocessing**, **how it works**, **dataset**, or **limitations**.", "warning")


def render_assistant():
    if "assistant_messages" not in st.session_state:
        st.session_state.assistant_messages = [
            {
                "role": "assistant",
                "content": "Hi! Ask me anything about the Smart Sentiment Analyzer 🙂",
            }
        ]

    with st.sidebar.expander("🤖 Assistant", expanded=False):
        for m in st.session_state.assistant_messages:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

        prompt = st.chat_input("Ask a question…")
        if prompt:
            st.session_state.assistant_messages.append({"role": "user", "content": prompt})

            answer, kind = assistant_reply(prompt)
            st.session_state.assistant_messages.append({"role": "assistant", "content": answer})

            # Optional: show toast feedback
            if kind == "warning":
                st.warning(answer)
            else:
                st.info(answer)


# =========================================================
# Navigation (keeps your pages but modernizes the sidebar)
# =========================================================
if "nav" not in st.session_state:
    st.session_state.nav = "Home"

with st.sidebar:
    st.markdown("### 💬 Smart Sentiment Analyzer")
    st.caption("Modern NLP sentiment classification")

    page = st.radio(
        "Navigation",
        ["Home", "About", "Analyzer"],
        index=["Home", "About", "Analyzer"].index(st.session_state.nav),
    )
    st.session_state.nav = page

render_assistant()


# =========================================================
# Background (applies across pages)
# =========================================================
set_background("nlp_bg.jpg")


# =========================================================
# Pages
# =========================================================

if page == "Home":


    st.markdown("<br><br>", unsafe_allow_html=True)

    # section one in the Home page
    st.markdown(
        """
        <div style="max-width: 900px; margin: auto;">
            <div class="card-dark" style="text-align: center; margin-bottom: 20px;">
              <div class="hero-title">Smart Sentiment Analyzer</div>
              <p class="hero-subtitle">
                Analyze any text and classify it into <b>Positive</b>, <b>Neutral</b>, or <b>Negative</b>
                using NLP + Machine Learning.
              </p>
              <p class="muted" style="margin-top:10px;">
                An NLP-Based Text Opinion Analysis System
              </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    #section two : three boxes
    st.write("")
    st.markdown(
        """
        <div style="display: flex; justify-content: center; gap: 20px; flex-wrap: wrap; margin-bottom: 30px;">
            <div class="card-dark" style="width: 280px; height: 130px; text-align: center; padding: 15px; display: flex; flex-direction: column; justify-content: center;">
                <b style="font-size: 1.1rem;">⚡ Fast</b><br/>
                <span class="muted" style="font-size: 0.85rem;">Instant prediction after submit.</span>
            </div>
            <div class="card-dark" style="width: 280px; height: 130px; text-align: center; padding: 15px; display: flex; flex-direction: column; justify-content: center;">
                <b style="font-size: 1.1rem;">🧼 Clean NLP</b><br/>
                <span class="muted" style="font-size: 0.85rem;">Smart Preprocessing + TF-IDF.</span>
            </div>
            <div class="card-dark" style="width: 280px; height: 130px; text-align: center; padding: 15px; display: flex; flex-direction: column; justify-content: center;">
                <b style="font-size: 1.1rem;">📊 Visual</b><br/>
                <span class="muted" style="font-size: 0.85rem;">Clear probability charts.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # section three : start button 
    st.write("")
    _, col_btn, _ = st.columns([1, 1, 1])
    with col_btn:
        if st.button("🚀 Get Started", type="primary", use_container_width=True):
            st.session_state.nav = "Analyzer"
            st.rerun()

    st.write("---")


    st.markdown(
        """
        <div style="max-width: 900px; margin: auto;">
            <div class="card-dark" style="text-align: center; margin-bottom: 20px;">
              <h3 style="margin-top:0;">Try Examples</h3>
              <p class="muted">Click a sample to analyze it quickly.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # section four : examples
    st.markdown("""
    <style>
    div[data-testid="stHorizontalBlock"]{
        gap: 0.2rem !important;   /* جرّب 0.2 أو 0.1 */
    }

    div[data-testid="column"]{
        padding-left: 0.1rem !important;
        padding-right: 0.1rem !important;
    }

    div.stButton > button{
        margin: 0 !important;
    }
    </style>
    """, unsafe_allow_html=True)

    examples = {
        "😊 Positive example": "I love this! The experience was amazing and I’m very happy.",
        "😐 Neutral example": "The box contains one charger and one cable.",
        "😠 Negative example": "This is terrible. It broke quickly and I regret buying it.",
    }

    left, mid, right = st.columns([1, 6, 1])
    with mid:
        c1, c2, c3 = st.columns(3, gap="small") 
        with c1:
            if st.button("😊 Positive example", key="ex_0", use_container_width=True):
                st.session_state["sample_text"] = examples["😊 Positive example"]
                st.session_state.nav = "Analyzer"
                st.rerun()

        with c2:
            if st.button("😐 Neutral example", key="ex_1", use_container_width=True):
                st.session_state["sample_text"] = examples["😐 Neutral example"]
                st.session_state.nav = "Analyzer"
                st.rerun()

        with c3:
            if st.button("😠 Negative example", key="ex_2", use_container_width=True):
                st.session_state["sample_text"] = examples["😠 Negative example"]
                st.session_state.nav = "Analyzer"
                st.rerun()


    
elif page == "About":
    st.markdown("<br><br>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="max-width: 900px; margin: auto;">
            <div class="card-dark" style="text-align: center; margin-bottom: 25px;">
              <div class="hero-title">About the System</div>
              <p class="hero-subtitle">
                Discover the technology behind the Smart Sentiment Analyzer and how it processes your data.
              </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="max-width: 900px; margin: auto;">
            <div class="card-dark" style="margin-bottom: 20px;">
                <h3 style="color: #14b8a6; margin-top:0;">🚀 System Workflow</h3>
                <div style="line-height: 1.8; font-size: 1.05rem;" class="muted">
                    <div style="margin-bottom: 10px;"><b>1. Input:</b> Receives raw text from the user via the analyzer interface.</div>
                    <div style="margin-bottom: 10px;"><b>2. Preprocessing:</b> Cleans text by removing noise, special characters, and stopwords.</div>
                    <div style="margin-bottom: 10px;"><b>3. Vectorization:</b> Converts text into numerical features using <b>TF-IDF</b> technique.</div>
                    <div style="margin-bottom: 10px;"><b>4. Prediction:</b> A trained ML classifier determines the sentiment probability.</div>
                    <div style="margin-bottom: 10px;"><b>5. Output:</b> Displays the final label (Positive, Neutral, or Negative) with a visual chart.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="max-width: 900px; margin: auto;">
            <div class="card-dark">
                <h3 style="color: #6c63ff; margin-top:0;">📝 Technical Notes</h3>
                <ul class="muted" style="line-height: 1.8;">
                    <li>Optimized for English language reviews and feedback.</li>
                    <li>Uses <b>Joblib</b> for high-performance model loading.</li>
                    <li>Built with a mobile-responsive <b>Streamlit</b> framework.</li>
                    <li>Handles nuances using a custom stopword filtering logic.</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    _, col_btn, _ = st.columns([1, 1, 1])
    with col_btn:
        if st.button("Try Analyzer Now", type="primary", use_container_width=True):
            st.session_state.nav = "Analyzer"
            st.rerun()


elif page == "Analyzer":
    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        """
        <div style="max-width: 900px; margin: auto;">
            <div class="card-dark" style="text-align: center; margin-bottom: 25px;">
              <div class="hero-title">Sentiment Analyzer</div>
              <p class="hero-subtitle">
                Enter your text below to detect the emotional tone using AI.
              </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div style="max-width: 900px; margin: auto;">', unsafe_allow_html=True)
    
    default_text = st.session_state.get("sample_text", "")

    with st.form("analyze_form", clear_on_submit=False):
        user_text = st.text_area(
            "📝 Your Text Content",
            height=180,
            value=default_text,
            placeholder="Type a review, a tweet, or any feedback here...",
            help="The model works best with English sentences."
        )

        col_a, col_b = st.columns([1, 1])
        with col_a:
            run = st.form_submit_button("🚀 Analyze Sentiment", type="primary", use_container_width=True)
        with col_b:
            clear = st.form_submit_button("🧹 Clear Text", use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)

    if clear:
        st.session_state["sample_text"] = ""
        st.rerun()

   
    if run:
        st.markdown('<div style="max-width: 900px; margin: auto;">', unsafe_allow_html=True)
    
    if not user_text.strip():
        st.warning("⚠️ Please enter some text before analyzing.")
  
            
    else:
       with st.spinner("🤖 AI is thinking..."):
        cleaned_text = preprocess_text(user_text)

        # 🚨 VALIDATION FIX (ADD THIS)
        if len(cleaned_text.strip()) == 0 or len(cleaned_text.split()) < 2:
            st.warning(
                "⚠️ The input text is too short or does not contain enough "
                "meaningful words to analyze sentiment. "
                "Please enter a complete sentence."
            )
            st.stop()  # ⛔ stop prediction here

        # ✅ Continue only if text is valid
        text_vector = vectorizer.transform([cleaned_text])
        proba = model.predict_proba(text_vector)[0]
        classes = list(model.classes_)
        prediction = classes[int(proba.argmax())]

            ##
        ui = SENTIMENT_UI.get(prediction, {"emoji": "❓", "label": str(prediction)})

        # 1. Analysis Result Header
        st.markdown(f"""
            <div class="card-dark" style="margin-top: 20px; border-left: 5px solid #14b8a6;">
                <h3 style="margin: 0; color: #14b8a6;">Analysis Result</h3>
                <p class="muted">The system classified your text as:</p>
                <div style="font-size: 2rem; font-weight: bold; display: flex; align-items: center; gap: 15px;">
                    <span>{ui['emoji']}</span>
                    <span>{ui['label']}</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        # 2. Details Section
        col1, col2 = st.columns([1, 1])

        with col1:
            # We wrap the chart in a container to apply the "card-dark" styling via CSS
            chart_container = st.container()
            with chart_container:
                st.markdown('<h4 style="color: white; margin-bottom: 10px;">📊 Probability Score</h4>', unsafe_allow_html=True)
                
                chart_data = pd.DataFrame({
                    "Sentiment": classes, 
                    "Probability": [float(x) for x in proba]
                }).set_index("Sentiment")
                
                st.bar_chart(chart_data, height=300, use_container_width=True)
            
            # This CSS snippet targets the specific container to give it the card look
            st.markdown("""
                <style>
                [data-testid="stVerticalBlock"] > div:has(div > [data-testid="stHorizontalBlock"]) + div .element-container:has(iframe) {
                    background: rgba(0,0,0,0.55);
                    border: 1px solid rgba(255,255,255,0.12);
                    border-radius: 22px;
                    padding: 20px;
                    backdrop-filter: blur(10px);
                }
                /* Alternative simpler approach: Wrap the whole column logic in a div */
                </style>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
                <div class="card-dark" style="min-height: 385px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <h4 style="margin: 0 0 20px 0; color: white;">🔍 Processed Data</h4>
                        <p class="muted" style="margin-bottom: 10px;">Cleaned text for the model:</p>
                    </div>
                    <div style="background: rgba(20, 184, 166, 0.1); 
                                padding: 30px 15px; 
                                border-radius: 15px; 
                                border: 1px dashed rgba(20, 184, 166, 0.4); 
                                font-family: 'Courier New', monospace; 
                                color: #14b8a6; 
                                font-size: 1.2rem;
                                text-align: center;
                                word-break: break-all;">
                        "{cleaned_text if cleaned_text else "No key terms"}"
                    </div>
                    <p class="muted" style="font-size: 0.85rem; margin-top: 15px; text-align: center;">
                        Noise and common words were filtered out.
                    </p>
                </div>
            """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.caption("© Smart Sentiment Analyzer • Streamlit UI redesign")


#streamlit run app.py --server.port 8502