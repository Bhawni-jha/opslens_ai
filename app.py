
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime
from src.inference import predict_incident

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="OpsLens AI | Incident Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "opslens_v2.pkl"

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    color-scheme: dark;
    --bg: #0b1120;
    --panel: #111c30;
    --panel2: #15233a;
    --border: #24344e;
    --text: #edf4ff;
    --muted: #8fa3bd;
    --teal: #35d0bd;
    --blue: #619bff;
    --input: #0d1829;
    --input-border: #30445f;
}

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

[data-testid="stSidebar"] {
    background: #0e192b;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text) !important;
}

p, label, span {
    font-family: 'DM Sans', sans-serif;
}

small {
    color: var(--muted);
}

.brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 25px;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -1px;
}

.brand span {
    color: var(--teal);
}

.brand-caption {
    color: #8499b5;
    font-size: 11px;
    letter-spacing: 2px;
    margin-top: 5px;
    text-transform: uppercase;
}

.sidebar-status {
    background: #142b35;
    border: 1px solid #23534f;
    border-radius: 10px;
    padding: 12px;
    margin-top: 25px;
    color: #9ceadd;
    font-size: 12px;
}

.eyebrow {
    color: var(--teal);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.page-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 32px;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 5px;
}

.page-subtitle {
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 25px;
}

.hero {
    background: linear-gradient(115deg, #142b43, #142b38 60%, #123b3c);
    border: 1px solid #28515b;
    border-radius: 18px;
    padding: 28px 30px;
    margin: 12px 0 25px 0;
}

.hero-title {
    color: white;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 25px;
    font-weight: 700;
    margin-bottom: 8px;
}

.hero-text {
    color: #b7cbd9;
    font-size: 14px;
    line-height: 1.7;
}

.hero-tag {
    display: inline-block;
    background: #174c4b;
    border: 1px solid #287c73;
    color: #8ff2df;
    border-radius: 30px;
    padding: 6px 12px;
    font-size: 11px;
    font-weight: 700;
    margin-bottom: 15px;
}

.metric-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 19px;
    min-height: 125px;
}

.metric-label {
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 12px;
}

.metric-value {
    color: var(--text);
    font-family: 'Space Grotesk', sans-serif;
    font-size: 27px;
    font-weight: 700;
}

.metric-note {
    color: var(--teal);
    font-size: 11px;
    margin-top: 7px;
}

.section-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 19px;
    font-weight: 700;
    color: var(--text);
    margin: 27px 0 14px 0;
}

.panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 18px;
}

.panel-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 17px;
    color: var(--text);
    font-weight: 700;
    margin-bottom: 6px;
}

.panel-description {
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 17px;
}

div[data-testid="stTextArea"] textarea {
    background: var(--input) !important;
    color: var(--text) !important;
    border: 1px solid var(--input-border) !important;
    border-radius: 10px !important;
    font-size: 14px !important;
}

div[data-testid="stTextArea"] textarea:focus {
    border-color: var(--teal) !important;
    box-shadow: 0 0 0 1px var(--teal) !important;
}

.stButton > button {
    background: linear-gradient(90deg, #20bba9, #35d0bd);
    color: #071b23;
    border: none;
    border-radius: 9px;
    min-height: 44px;
    font-weight: 800;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #65e6d5;
    color: #071b23;
    border: none;
    transform: translateY(-1px);
}

.result-card {
    background: linear-gradient(140deg, #14283d, #132b35);
    border: 1px solid #28615e;
    border-radius: 16px;
    padding: 24px;
    margin: 15px 0;
}

.result-label {
    color: #9db5c9;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}

.result-priority {
    color: #ffffff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 34px;
    font-weight: 700;
    margin: 8px 0;
}

.result-confidence {
    color: #8debdc;
    font-size: 14px;
}

.info-box {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    color: var(--text);
    font-size: 13px;
    line-height: 1.7;
}

.footer {
    border-top: 1px solid var(--border);
    padding-top: 18px;
    margin-top: 35px;
    color: var(--muted);
    font-size: 11px;
    text-align: center;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    border-bottom: 1px solid var(--border);
}

.stTabs [data-baseweb="tab"] {
    color: var(--muted);
}

.stTabs [aria-selected="true"] {
    color: var(--teal) !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--panel);
}

.stMarkdown, label, [data-testid="stWidgetLabel"] {
    color: var(--text);
}

@media (max-width: 768px) {
    .block-container {
        padding: 1rem 1rem 2rem 1rem;
    }

    .page-title {
        font-size: 25px;
    }

    .hero {
        padding: 20px;
    }

    .hero-title {
        font-size: 21px;
    }

    .metric-card {
        margin-bottom: 10px;
    }

    .result-priority {
        font-size: 27px;
    }
}
</style>
""", unsafe_allow_html=True)

if not st.session_state.dark_mode:
    st.markdown("""
    <style>
    :root {
        color-scheme: light;
        --bg: #f3f6fb;
        --panel: #ffffff;
        --panel2: #f7f9fc;
        --border: #e2e8f0;
        --text: #172b4d;
        --muted: #64748b;
        --teal: #147d73;
        --blue: #2f6fbd;
        --input: #ffffff;
        --input-border: #cbd5e1;
    }
    .stApp {
        background: var(--bg);
        color: var(--text);
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right-color: var(--border);
    }
    .brand-caption { color: #64748b; }
    .sidebar-status {
        background: #ecfdf8;
        border-color: #b7eadb;
        color: #087c68;
    }
    .sidebar-status span { color: #527a75 !important; }
    .page-subtitle, .panel-description { color: var(--muted); }
    .metric-card, .panel {
        background: var(--panel);
        border-color: var(--border);
        box-shadow: 0 4px 16px rgba(28, 48, 78, .035);
    }
    .metric-label { color: var(--muted); }
    .metric-note { color: #147d73; }
    .result-card {
        background: linear-gradient(140deg, #f0f7ff, #edf9f7);
        border-color: #cfe3e9;
    }
    .result-label { color: #52677f; }
    .result-confidence { color: #147d73; }
    .info-box {
        background: #f7f9fc;
        border-color: var(--border);
        color: #334860;
    }
    .footer { border-top-color: var(--border); }
    .stTabs [data-baseweb="tab"] { color: #52677f; }
    div[data-testid="stDataFrame"] {
        border-color: var(--border);
        background: #ffffff;
    }
    div[data-testid="stTextArea"] textarea {
        background: #ffffff !important;
        color: #172b4d !important;
        border-color: #cbd5e1 !important;
    }
    .stMarkdown, label, [data-testid="stWidgetLabel"] { color: var(--text); }
    </style>
    """, unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model(model_path: str):
    model_file = Path(model_path)
    if not model_file.exists():
        return None
    return joblib.load(model_file)


model = load_model(str(MODEL_PATH.resolve()))


# ---------------- SESSION STATE ----------------

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ---------------- HELPER FUNCTIONS ----------------

def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def page_header(title, subtitle):
    st.markdown(f"""
    <div class="eyebrow">OPSLENS AI / INTELLIGENCE PLATFORM</div>
    <div class="page-title">{title}</div>
    <div class="page-subtitle">{subtitle}</div>
    """, unsafe_allow_html=True)


def priority_color(priority):
    return {
        "HIGH": "#ff7777",
        "MEDIUM": "#f6c76b",
        "LOW": "#53d6b2"
    }.get(priority, "#ffffff")


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("""
    <div class="brand">OpsLens<span> AI.</span></div>
    <div class="brand-caption">Incident Intelligence</div>
    """, unsafe_allow_html=True)

    st.write("")
    st.markdown("---")

    st.markdown("##### APPEARANCE")
    st.toggle("Dark mode", key="dark_mode")
    st.caption(
        "Dark theme enabled" if st.session_state.dark_mode
        else "Light theme enabled"
    )

    st.markdown("---")
    st.markdown("##### WORKSPACE")

    page = st.radio(
        "Navigation",
        ["Dashboard", "Prediction History", "About Project"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("##### MODEL STATUS")

    if model is not None:
        st.markdown("""
        <div class="sidebar-status">
            ● Model loaded successfully<br>
            <span style="color:#9bb5b7;">Logistic Regression · LOW cutoff 0.35</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.error("Model file not found.")

    st.write("")
    st.caption("OPS LENS AI · VERSION 1.0")
    st.caption("Machine Learning Incident Classification")


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    page_header(
        "Incident Dashboard",
        "Monitor, analyze and predict IT support incident priorities."
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">✦ AI-POWERED INCIDENT INTELLIGENCE</div>
        <div class="hero-title">Make smarter incident decisions.</div>
        <div class="hero-text">
            Analyze IT support incidents using machine learning.
            Automatically classify incidents into Low, Medium and High
            priority to help support teams make faster decisions.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Top metrics

    total_predictions = len(st.session_state.history)

    high_count = sum(
        1 for item in st.session_state.history
        if item["Priority"] == "HIGH"
    )

    medium_count = sum(
        1 for item in st.session_state.history
        if item["Priority"] == "MEDIUM"
    )

    low_count = sum(
        1 for item in st.session_state.history
        if item["Priority"] == "LOW"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card("TOTAL PREDICTIONS", total_predictions, "Current session")

    with col2:
        metric_card("HIGH PRIORITY", high_count, "Session predictions")

    with col3:
        metric_card("MEDIUM PRIORITY", medium_count, "Session predictions")

    with col4:
        metric_card("LOW PRIORITY", low_count, "Session predictions")

    st.caption(
        "LOW-sensitive cutoff: 35% probability. Held-out LOW recall: 63.49% "
        "(up from 56.97%). Review predictions before taking action."
    )

    # Prediction section

    st.markdown('<div class="section-heading">New incident analysis</div>',
                unsafe_allow_html=True)

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">Incident description</div>
            <div class="panel-description">
                Enter the IT support issue you want the AI model to analyze.
            </div>
        </div>
        """, unsafe_allow_html=True)

        incident_text = st.text_area(
            "Incident description",
            placeholder="Example: The company server is down. Employees cannot access the application. This issue is affecting all users.",
            height=190,
            label_visibility="collapsed"
        )

        predict_button = st.button(
            "✦  Analyze Incident",
            use_container_width=True
        )

        if predict_button:

            if model is None:
                st.error("Model not found. Check your models folder.")

            elif not incident_text.strip():
                st.warning("Please enter an incident description.")

            elif len(incident_text.strip()) < 10:
                st.warning("Please enter a more detailed incident description.")

            else:
                try:
                    prediction = predict_incident(model, incident_text)

                    result = {
                        "Description": incident_text.strip(),
                        "Priority": prediction["priority"],
                        "Confidence": round(prediction["confidence"] * 100, 2),
                        "Date & Time": datetime.now().strftime(
                            "%d %b %Y, %I:%M %p"
                        ),
                        "Probabilities": prediction["probabilities"]
                    }

                    st.session_state.last_result = result
                    st.session_state.history.insert(0, result)

                    st.success("Incident analysis completed.")

                except Exception as error:
                    st.error(f"Prediction failed: {error}")

    with right:
        st.markdown("""
        <div class="panel">
            <div class="panel-title">How it works</div>
            <div class="panel-description">
                Your incident goes through three main stages.
            </div>
            <div class="info-box">
                <b style="color:#35d0bd;">01 · Text Processing</b><br>
                The incident description is processed by the trained
                TF-IDF pipeline.
                <br><br>
                <b style="color:#35d0bd;">02 · ML Classification</b><br>
                The Logistic Regression model analyzes the text and predicts
                its priority.
                <br><br>
                <b style="color:#35d0bd;">03 · Priority Result</b><br>
                The application displays the predicted priority and
                class probabilities.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Prediction result

    if st.session_state.last_result is not None:

        result = st.session_state.last_result
        color = priority_color(result["Priority"])

        st.markdown('<div class="section-heading">Latest prediction result</div>',
                    unsafe_allow_html=True)

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">PREDICTED INCIDENT PRIORITY</div>
            <div class="result-priority" style="color:{color};">
                {result["Priority"]}
            </div>
            <div class="result-confidence">
                Model confidence: {result["Confidence"]}%
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("##### Class probability distribution")

        probability_data = pd.DataFrame({
            "Priority": ["LOW", "MEDIUM", "HIGH"],
            "Probability": [
                result["Probabilities"].get("LOW", 0),
                result["Probabilities"].get("MEDIUM", 0),
                result["Probabilities"].get("HIGH", 0)
            ]
        }).set_index("Priority")

        st.bar_chart(probability_data, horizontal=True)

        st.caption(
            "Displayed confidence is the probability for the selected priority. "
            "LOW uses a recall-focused 35% cutoff; review every prediction."
        )


# ---------------- PREDICTION HISTORY ----------------

elif page == "Prediction History":

    page_header(
        "Prediction History",
        "Review the incidents analyzed during this application session."
    )

    history = st.session_state.history

    col1, col2 = st.columns(2)

    with col1:
        metric_card("TOTAL ANALYZED", len(history), "Current session")

    with col2:
        high_count = sum(1 for item in history if item["Priority"] == "HIGH")
        metric_card("HIGH PRIORITY", high_count, "Current session")

    st.markdown('<div class="section-heading">Recent predictions</div>',
                unsafe_allow_html=True)

    if history:

        history_df = pd.DataFrame([
            {
                "Date & Time": item["Date & Time"],
                "Description": item["Description"],
                "Priority": item["Priority"],
                "Confidence": f'{item["Confidence"]}%'
            }
            for item in history
        ])

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download History CSV",
            data=csv_data,
            file_name="opslens_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()

    else:
        st.info("No predictions yet. Go to Dashboard and analyze your first incident.")


# ---------------- ABOUT PROJECT ----------------

elif page == "About Project":

    page_header(
        "About OpsLens AI",
        "Understanding the technology behind the incident intelligence platform."
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">MACHINE LEARNING PROJECT</div>
        <div class="hero-title">AI-powered IT incident classification</div>
        <div class="hero-text">
            OpsLens AI is a machine learning application that classifies
            IT support ticket descriptions into Low, Medium and High
            priority categories.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Technology stack</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("LANGUAGE", "Python", "Core programming language")

    with c2:
        metric_card("ML FRAMEWORK", "Scikit-learn", "Model training and prediction")

    with c3:
        metric_card("WEB FRAMEWORK", "Streamlit", "Interactive dashboard")

    st.markdown('<div class="section-heading">Machine learning models</div>',
                unsafe_allow_html=True)

    model_data = pd.DataFrame({
        "Algorithm": [
            "Logistic Regression",
            "Multinomial Naive Bayes",
            "Random Forest"
        ],
        "Accuracy": ["60.07%", "53.19%", "65.13%"],
        "Macro F1": ["59.12%", "42.15%", "63.31%"],
        "Role": [
            "Active model · higher LOW recall",
            "Probabilistic text classifier",
            "Highest overall accuracy"
        ]
    })

    st.dataframe(model_data, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-heading">Model evaluation</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <b>Active model: Logistic Regression (V2)</b><br><br>
        Accuracy: 57.66%<br>
        Weighted F1 Score: 57.92%<br>
        Macro F1 Score: 57.07%<br>
        LOW cutoff: 35%<br>
        LOW recall: 63.49% · LOW precision: 44.50%<br><br>
        The recall-focused cutoff raises LOW recall from 56.97% to 63.49%
        on the held-out evaluation. This also reduces overall accuracy and
        LOW precision, so some tickets may be overclassified as LOW. Review
        every prediction before taking action.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Project workflow</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        1. Dataset collection and exploration<br>
        2. Data cleaning and text preprocessing<br>
        3. TF-IDF feature extraction<br>
        4. Model training and comparison<br>
        5. Model evaluation<br>
        6. Best model selection and saving<br>
        7. Streamlit dashboard integration
    </div>
    """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    OPSLENS AI · INCIDENT INTELLIGENCE PLATFORM<br>
    Built with Python, Scikit-learn and Streamlit
</div>
""", unsafe_allow_html=True)
