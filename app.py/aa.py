import streamlit as st
import pandas as pd
import joblib
import re
from pathlib import Path
from comment_rewriter import rewrite_comment
import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="bNicer | Cyberbullying Detection",
    page_icon="B",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "bullying_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "vectorizer.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "bnicer_imp.csv"

# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Poppins:wght@400;500;600;700&display=swap');

:root {
    --bg-night: #040408;
    --bg-surface: rgba(14, 14, 24, 0.72);
    --bg-surface-strong: rgba(18, 18, 30, 0.88);
    --border-glass: rgba(255, 255, 255, 0.11);
    --border-glow: rgba(232, 121, 249, 0.36);
    --text-primary: #F7F7FC;
    --text-muted: #A6A8BD;
    --glow-red: rgba(244, 63, 94, 0.28);
    --glow-blue: rgba(59, 130, 246, 0.28);
    --glow-magenta: rgba(217, 70, 239, 0.28);
}

html, body, .stApp {
    background:
        radial-gradient(circle at 15% 10%, rgba(59, 130, 246, 0.08), transparent 36%),
        radial-gradient(circle at 85% 18%, rgba(217, 70, 239, 0.09), transparent 38%),
        radial-gradient(circle at 50% 95%, rgba(244, 63, 94, 0.08), transparent 44%),
        #040408 !important;
    color: var(--text-primary);
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
}

header[data-testid="stHeader"] {
    background: rgba(4, 4, 8, 0.72) !important;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}

.block-container {
    max-width: 1240px;
    padding-top: 2rem;
    padding-bottom: 3.5rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background:
        linear-gradient(180deg, rgba(16, 14, 28, 0.94) 0%, rgba(6, 6, 12, 0.98) 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
    min-width: 276px;
}

section[data-testid="stSidebar"] > div {
    padding: 28px 20px;
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 6px;
}

.brand-mark {
    width: 36px;
    height: 36px;
    border-radius: 12px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, rgba(244, 63, 94, 0.22), rgba(217, 70, 239, 0.22), rgba(59, 130, 246, 0.24));
    border: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow: 0 0 22px rgba(217, 70, 239, 0.24);
    flex-shrink: 0;
}

.brand {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 30px;
    font-weight: 500;
    letter-spacing: -0.04em;
    background: linear-gradient(90deg, #f9a8d4 0%, #ffffff 35%, #ffffff 70%, #c4b5fd 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.1;
}

.brand-subtitle {
    color: var(--text-muted);
    font-family: 'Poppins', sans-serif;
    font-size: 12.5px;
    font-weight: 400;
    letter-spacing: 0.02em;
    margin-bottom: 26px;
    padding-left: 48px;
}

.sidebar-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 7px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.10);
    color: #C7C9DC;
    font-size: 10.5px;
    font-weight: 500;
    letter-spacing: 0.10em;
    text-transform: uppercase;
}

.sidebar-pill-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: linear-gradient(135deg, #f43f5e, #d946ef, #60a5fa);
    box-shadow: 0 0 10px rgba(217, 70, 239, 0.85);
}

/* Sidebar radio navigation styled as Vaultra glass pills */
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 6px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: rgba(255, 255, 255, 0.02);
    border: 1px solid transparent;
    border-radius: 999px;
    padding: 9px 14px !important;
    margin: 0 !important;
    transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
    cursor: pointer;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(255, 255, 255, 0.06);
    border-color: rgba(255, 255, 255, 0.12);
    transform: translateX(2px);
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: linear-gradient(90deg, rgba(249, 168, 212, 0.14), rgba(196, 181, 253, 0.14));
    border: 1px solid rgba(232, 121, 249, 0.38);
    box-shadow: 0 0 22px rgba(217, 70, 239, 0.14);
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
    font-family: 'Poppins', sans-serif !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: #E5E7F5 !important;
}

/* Typography */
h1 {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    font-weight: 300 !important;
    letter-spacing: -0.03em !important;
    background: linear-gradient(90deg, #f9a8d4 0%, #ffffff 28%, #ffffff 74%, #c4b5fd 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

h2, h3, h4 {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    font-weight: 400 !important;
    letter-spacing: -0.02em;
    color: #FFFFFF !important;
}

p, label, li, span, div {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
}

p, label {
    color: #B6B8CC;
}

.page-kicker {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    color: #EAE8FF;
    font-size: 11.5px;
    font-weight: 500;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 6px;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: linear-gradient(160deg, rgba(22, 22, 36, 0.78), rgba(10, 10, 18, 0.88));
    border: 1px solid var(--border-glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    padding: 22px 24px;
    border-radius: 18px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.07);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    border-color: rgba(232, 121, 249, 0.34);
    box-shadow: 0 16px 36px rgba(0, 0, 0, 0.55), 0 0 26px rgba(217, 70, 239, 0.12);
}

div[data-testid="stMetricLabel"] p {
    color: #9EA2BA !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
    letter-spacing: 0.03em;
}

div[data-testid="stMetricValue"] {
    font-family: 'Inter', sans-serif !important;
    font-weight: 400 !important;
    color: #FFFFFF !important;
    letter-spacing: -0.02em;
}

/* Buttons (Vaultra white pill + subtle luminous halo) */
div.stButton > button,
div.stDownloadButton > button {
    background: #FFFFFF !important;
    color: #05050A !important;
    border-radius: 999px !important;
    border: 1px solid rgba(255, 255, 255, 0.9) !important;
    font-family: 'Poppins', sans-serif !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    padding: 10px 26px !important;
    box-shadow: 0 0 24px rgba(249, 168, 212, 0.18), 0 10px 24px rgba(0, 0, 0, 0.45);
    transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1) !important;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #fdf2f8 0%, #ffffff 50%, #f5f3ff 100%) !important;
    color: #05050A !important;
    transform: translateY(-1px);
    box-shadow: 0 0 32px rgba(217, 70, 239, 0.35), 0 14px 28px rgba(0, 0, 0, 0.55) !important;
}

div.stButton > button p,
div.stDownloadButton > button p {
    color: #05050A !important;
    font-weight: 500 !important;
}

/* Inputs, Textareas, Selectboxes, File Uploader */
textarea, input {
    background: rgba(14, 14, 24, 0.85) !important;
    color: #F7F7FC !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 14px !important;
    font-family: 'Poppins', sans-serif !important;
}

textarea:focus, input:focus {
    border-color: rgba(217, 70, 239, 0.55) !important;
    box-shadow: 0 0 0 3px rgba(217, 70, 239, 0.16) !important;
}

div[data-baseweb="select"] > div {
    background: rgba(14, 14, 24, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 14px !important;
    color: #F7F7FC !important;
}

section[data-testid="stFileUploaderDropzone"] {
    background: rgba(14, 14, 24, 0.68) !important;
    border: 1px dashed rgba(232, 121, 249, 0.36) !important;
    border-radius: 18px !important;
    backdrop-filter: blur(12px);
}

div[data-testid="stDataFrame"] {
    border: 1px solid var(--border-glass);
    border-radius: 16px;
    overflow: hidden;
    background: rgba(12, 12, 20, 0.78);
}

div[data-testid="stExpander"] {
    background: rgba(14, 14, 24, 0.72);
    border: 1px solid var(--border-glass);
    border-radius: 16px;
}

div[data-testid="stCode"] pre {
    background: rgba(12, 12, 22, 0.88) !important;
    border: 1px solid rgba(255, 255, 255, 0.11) !important;
    border-radius: 14px !important;
}

div[data-testid="stProgress"] > div > div > div > div {
    background: linear-gradient(90deg, #f43f5e 0%, #d946ef 55%, #60a5fa 100%) !important;
    border-radius: 999px;
}

/* Result & Info Cards */
.result-card {
    background:
        radial-gradient(circle at 100% 0%, rgba(217, 70, 239, 0.12), transparent 55%),
        rgba(14, 14, 24, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border-radius: 18px;
    padding: 22px;
    min-height: 124px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.42);
}

.result-label {
    color: #9EA2BA;
    font-size: 11.5px;
    font-weight: 500;
    letter-spacing: 0.10em;
    margin-bottom: 12px;
}

.result-value {
    font-family: 'Inter', sans-serif;
    font-size: 22px;
    font-weight: 500;
    background: linear-gradient(90deg, #f9a8d4 0%, #ffffff 40%, #c4b5fd 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    overflow-wrap: anywhere;
}

.info-card {
    background:
        radial-gradient(circle at 0% 0%, rgba(59, 130, 246, 0.12), transparent 45%),
        rgba(14, 14, 24, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border-radius: 18px;
    padding: 22px 24px;
    margin-top: 15px;
    color: #D7D9EA;
}

.feature-card {
    background:
        radial-gradient(circle at 85% 15%, rgba(217, 70, 239, 0.10), transparent 50%),
        rgba(14, 14, 24, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 20px;
    padding: 24px;
    margin-bottom: 14px;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
}

/* ==========================================
   VAULTRA-INSPIRED HERO STAGE
   ========================================== */

@keyframes vaultraRiseIn {
    0% {
        opacity: 0;
        transform: translateY(22px);
    }
    100% {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes vaultraVideoFadeIn {
    0% {
        opacity: 0;
    }
    100% {
        opacity: 0.96;
    }
}

@keyframes vaultraScrollDot {
    0%, 100% {
        transform: translateY(0);
        opacity: 0.9;
    }
    50% {
        transform: translateY(7px);
        opacity: 0.35;
    }
}

.hero {
    position: relative;
    overflow: hidden;
    text-align: center;
    min-height: 520px;
    padding: 84px 28px 66px;
    border-radius: 26px;
    border: 1px solid rgba(255, 255, 255, 0.12);
    background: #020205;
    box-shadow:
        0 28px 80px rgba(0, 0, 0, 0.78),
        0 0 60px rgba(217, 70, 239, 0.08),
        inset 0 1px 0 rgba(255, 255, 255, 0.08);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.hero-media-plate {
    position: absolute;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    overflow: hidden;
    -webkit-mask-image: linear-gradient(
        90deg,
        transparent 0%,
        rgba(0, 0, 0, 0.75) 10%,
        #000 22%,
        #000 78%,
        rgba(0, 0, 0, 0.75) 90%,
        transparent 100%
    );
    mask-image: linear-gradient(
        90deg,
        transparent 0%,
        rgba(0, 0, 0, 0.75) 10%,
        #000 22%,
        #000 78%,
        rgba(0, 0, 0, 0.75) 90%,
        transparent 100%
    );
}

.hero-globe-still,
.hero-globe-video {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center 72%;
}

.hero-globe-still {
    opacity: 0.92;
}

.hero-globe-video {
    opacity: 0;
    animation: vaultraVideoFadeIn 1.1s ease 0.2s forwards;
}

.hero-rim-glow {
    position: absolute;
    inset: 0;
    background:
        radial-gradient(ellipse at 22% 86%, rgba(244, 63, 94, 0.24), transparent 44%),
        radial-gradient(ellipse at 50% 96%, rgba(217, 70, 239, 0.24), transparent 48%),
        radial-gradient(ellipse at 78% 86%, rgba(59, 130, 246, 0.24), transparent 44%);
    mix-blend-mode: screen;
}

.hero-vignette {
    position: absolute;
    inset: 0;
    background:
        linear-gradient(180deg, rgba(4, 4, 8, 0.88) 0%, rgba(4, 4, 8, 0.42) 48%, rgba(4, 4, 8, 0.76) 100%);
}

.hero-content {
    position: relative;
    z-index: 2;
    max-width: 820px;
    margin: 0 auto;
}

.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 18px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.16);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    color: #F4ECFF;
    font-family: 'Poppins', sans-serif;
    font-size: 13px;
    font-weight: 500;
    letter-spacing: 0.02em;
    box-shadow: 0 0 28px rgba(217, 70, 239, 0.16);
    margin-bottom: 24px;
    opacity: 0;
    animation: vaultraRiseIn 0.85s cubic-bezier(0.22, 1, 0.36, 1) 0.10s forwards;
}

.hero-pill-bolt {
    color: #f9a8d4;
}

.hero-title {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    font-size: clamp(40px, 5.6vw, 66px) !important;
    font-weight: 300 !important;
    letter-spacing: -0.035em !important;
    line-height: 1.08 !important;
    margin: 0 auto !important;
    background: linear-gradient(90deg, #f9a8d4 0%, #ffffff 24%, #ffffff 76%, #c4b5fd 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    opacity: 0;
    animation: vaultraRiseIn 0.95s cubic-bezier(0.22, 1, 0.36, 1) 0.28s forwards;
}

.hero-description {
    color: #D2D3E5;
    font-family: 'Poppins', sans-serif;
    font-size: 15.5px;
    font-weight: 400;
    max-width: 610px;
    margin: 22px auto 0;
    line-height: 1.75;
    opacity: 0;
    animation: vaultraRiseIn 0.95s cubic-bezier(0.22, 1, 0.36, 1) 0.56s forwards;
}

/* Floating glass chips at edges (inspired by Vaultra coin chips) */
.hero-chip {
    position: absolute;
    z-index: 2;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.16);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    color: #ECEBFF;
    font-family: 'Poppins', sans-serif;
    font-size: 12px;
    font-weight: 500;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.48), 0 0 22px rgba(217, 70, 239, 0.14);
    opacity: 0;
    animation: vaultraRiseIn 0.9s cubic-bezier(0.22, 1, 0.36, 1) 0.85s forwards;
}

.hero-chip-icon {
    width: 22px;
    height: 22px;
    border-radius: 50%;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    background: linear-gradient(135deg, rgba(244, 63, 94, 0.35), rgba(217, 70, 239, 0.35), rgba(59, 130, 246, 0.35));
    border: 1px solid rgba(255, 255, 255, 0.24);
    color: #ffffff;
}

.hero-chip-tl { top: 24%; left: 4%; }
.hero-chip-bl { bottom: 20%; left: 7%; }
.hero-chip-tr { top: 24%; right: 4%; }
.hero-chip-br { bottom: 20%; right: 7%; }

/* Bottom scroll hint */
.hero-scroll-hint {
    position: relative;
    z-index: 2;
    margin-top: 38px;
    display: inline-flex;
    align-items: center;
    gap: 14px;
    color: rgba(235, 236, 252, 0.72);
    font-family: 'Poppins', sans-serif;
    font-size: 10.5px;
    font-weight: 500;
    letter-spacing: 0.22em;
    text-transform: uppercase;
    opacity: 0;
    animation: vaultraRiseIn 0.9s cubic-bezier(0.22, 1, 0.36, 1) 1.05s forwards;
}

.hero-mouse {
    width: 20px;
    height: 32px;
    border-radius: 999px;
    border: 1.5px solid rgba(255, 255, 255, 0.38);
    display: flex;
    justify-content: center;
    padding-top: 6px;
}

.hero-mouse-dot {
    width: 3px;
    height: 7px;
    border-radius: 999px;
    background: linear-gradient(180deg, #f9a8d4, #c4b5fd);
    animation: vaultraScrollDot 1.8s ease-in-out infinite;
}

.footer {
    text-align: center;
    color: #8E92AA;
    font-size: 12.5px;
    padding-top: 42px;
    border-top: 1px solid rgba(255, 255, 255, 0.07);
    margin-top: 40px;
}

hr {
    border-color: rgba(255, 255, 255, 0.08);
}

@media (max-width: 900px) {
    .hero-chip {
        display: none;
    }
    .hero {
        min-height: 440px;
        padding: 64px 20px 50px;
    }
    .hero-media-plate {
        -webkit-mask-image: linear-gradient(180deg, transparent 0%, rgba(0, 0, 0, 0.8) 25%, #000 55%, #000 100%);
        mask-image: linear-gradient(180deg, transparent 0%, rgba(0, 0, 0, 0.8) 25%, #000 55%, #000 100%);
    }
}

@media (prefers-reduced-motion: reduce) {
    .hero-globe-video {
        display: none !important;
    }
    .hero-pill,
    .hero-title,
    .hero-description,
    .hero-chip,
    .hero-scroll-hint {
        animation: none !important;
        opacity: 1 !important;
        transform: none !important;
    }
    .hero-mouse-dot {
        animation: none !important;
    }
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


model = None
vectorizer = None
model_error = None

try:
    model, vectorizer = load_model()
except Exception as e:
    model_error = str(e)


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("""
<div class="brand-wrap">
<span class="brand-mark" aria-hidden="true">
<svg width="18" height="18" viewBox="0 0 24 24" fill="none">
<path d="M9.5 4L4.5 20" stroke="url(#bnG)" stroke-width="2.4" stroke-linecap="round"/>
<path d="M18.5 4L13.5 20" stroke="url(#bnG)" stroke-width="2.4" stroke-linecap="round"/>
<defs>
<linearGradient id="bnG" x1="4" y1="4" x2="19" y2="20" gradientUnits="userSpaceOnUse">
<stop stop-color="#F9A8D4"/>
<stop offset="0.5" stop-color="#FFFFFF"/>
<stop offset="1" stop-color="#C4B5FD"/>
</linearGradient>
</defs>
</svg>
</span>
<span class="brand">bNicer</span>
</div>
""", unsafe_allow_html=True)

    st.markdown(
        '<div class="brand-subtitle">AI Cyberbullying Detection</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Comment Detection",
            "Bulk Analysis",
            "Smart Comment Rewriter",
            "Dashboard",
            "About"
        ],
        key="navigation",
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown(
        '<div class="sidebar-pill">'
        '<span class="sidebar-pill-dot"></span>'
        'AI POWERED CONTENT PROTECTION'
        '</div>',
        unsafe_allow_html=True
    )


# ==========================================
# 5. TEXT PROCESSING
# ==========================================

def clean_text(text):

    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def get_category_name(category):

    names = {
        "age": "Age-based Bullying",
        "gender": "Gender-based Bullying",
        "religion": "Religion-based Bullying",
        "ethnicity": "Ethnicity-based Bullying",
        "other_cyberbullying": "Other Cyberbullying",
        "not_cyberbullying": "Not Cyberbullying"
    }

    return names.get(
        str(category),
        str(category).replace("_", " ").title()
    )


def get_explanation(category):

    explanations = {
        "age": "The model identified language associated with age-based targeting or discrimination.",
        "gender": "The model identified language associated with gender-based targeting or discrimination.",
        "religion": "The model identified language associated with religious targeting or discrimination.",
        "ethnicity": "The model identified language associated with ethnicity-based targeting or discrimination.",
        "other_cyberbullying": "The model identified language that may contain personal insults or other forms of bullying.",
        "not_cyberbullying": "The model classified this comment as not belonging to the cyberbullying categories it was trained to recognize."
    }

    return explanations.get(
        str(category),
        "The model assigned this category based on learned text patterns."
    )


# ==========================================
# 6. SENTIMENT ANALYSIS
# ==========================================

@st.cache_resource
def load_sentiment_analyzer():

    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


def get_sentiment(comment):

    try:

        analyzer = load_sentiment_analyzer()
        score = analyzer.polarity_scores(comment)["compound"]

        if score >= 0.05:
            return "Positive"

        elif score <= -0.05:
            return "Negative"

        return "Neutral"

    except Exception:
        return "Unavailable"


# ==========================================
# 7. ANALYZE COMMENT
# ==========================================

def analyze_comment(comment):

    cleaned = clean_text(comment)

    if not cleaned:
        raise ValueError("Please enter meaningful text.")

    features = vectorizer.transform([cleaned])

    prediction = model.predict(features)[0]

    confidence = 0
    probabilities = {}

    if hasattr(model, "predict_proba"):

        scores = model.predict_proba(features)[0]

        confidence = float(max(scores)) * 100

        probabilities = {
            str(category): round(float(score) * 100, 2)
            for category, score in zip(model.classes_, scores)
        }

    return {
        "category": str(prediction),
        "category_name": get_category_name(prediction),
        "confidence": round(confidence, 2),
        "sentiment": get_sentiment(comment),
        "probabilities": probabilities,
        "explanation": get_explanation(prediction)
    }


# ==========================================
# 8. HOME PAGE
# ==========================================

if page == "Home":

    st.markdown("""
<div class="hero">
<div class="hero-media-plate" aria-hidden="true">
<img class="hero-globe-still" src="https://d2ol7oe51mr4n9.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/f1631235-0a76-464d-8f1d-2c4b48a997d5.jpg" alt="" />
<video class="hero-globe-video" autoplay muted loop playsinline preload="auto">
<source src="https://d2ol7oe51mr4n9.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/e71aea27-a808-4ae3-8231-a469d49285d4.mp4" type="video/mp4" />
</video>
<div class="hero-rim-glow"></div>
<div class="hero-vignette"></div>
</div>
<div class="hero-chip hero-chip-tl"><span class="hero-chip-icon">✦</span> TF-IDF</div>
<div class="hero-chip hero-chip-bl"><span class="hero-chip-icon">◈</span> VADER</div>
<div class="hero-chip hero-chip-tr"><span class="hero-chip-icon">⚡</span> 6 Classes</div>
<div class="hero-chip hero-chip-br"><span class="hero-chip-icon">🛡</span> AI Guard</div>
<div class="hero-content">
<div class="hero-pill"><span class="hero-pill-bolt">⚡</span> AI Powered Content Protection</div>
<div class="hero-title">Make the internet<br>a better place.</div>
<div class="hero-description">Detect potentially harmful language, analyze online comments, and encourage safer digital communities using machine learning.</div>
</div>
<div class="hero-scroll-hint" aria-hidden="true">
<span>SAFE</span>
<span class="hero-mouse"><span class="hero-mouse-dot"></span></span>
<span>GUARD</span>
</div>
</div>
""", unsafe_allow_html=True)

    st.write("")

    st.markdown("## Intelligent protection for digital spaces")

    st.write(
        "bNicer is a machine learning platform that analyzes text "
        "and predicts possible cyberbullying categories."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Detection Categories", "6")

    with col2:
        st.metric("Training Dataset", "6,000")

    with col3:
        st.metric("Analysis Tools", "2")

    st.markdown("---")

    st.markdown("## Explore bNicer")

    def navigate_to(target_page):
        st.session_state["navigation"] = target_page

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("### Comment Detection")

        st.write("Analyze individual comments and view detailed results.")

        st.button(
            "Start Detection",
            on_click=navigate_to,
            args=("Comment Detection",)
        )

    with c2:

        st.markdown("### Bulk Analysis")

        st.write("Analyze multiple comments through a CSV file.")

        st.button(
            "Analyze CSV",
            on_click=navigate_to,
            args=("Bulk Analysis",)
        )


# ==========================================
# 9. COMMENT DETECTION
# ==========================================

elif page == "Comment Detection":

    st.markdown('<div class="page-kicker">⚡ Single Comment Analysis</div>', unsafe_allow_html=True)
    st.title("Comment Detection")

    st.write(
        "Enter a comment below to analyze its category, "
        "sentiment, and prediction confidence."
    )

    comment = st.text_area(
        "Your comment",
        placeholder="Write or paste your comment here...",
        height=160,
        key="comment_input"
    )

    if st.button("Analyze Comment", use_container_width=True):

        if model_error:

            st.error("Model loading error: " + model_error)

        elif not comment.strip():

            st.warning("Please enter a comment before analyzing.")

        else:

            try:

                with st.spinner("Analyzing your comment..."):

                    result = analyze_comment(comment)

                st.markdown("---")

                st.subheader("Analysis Results")

                a, b, c = st.columns(3)

                with a:
                    st.markdown(
                        f'<div class="result-card">'
                        f'<div class="result-label">DETECTED CATEGORY</div>'
                        f'<div class="result-value">{result["category_name"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                with b:
                    st.markdown(
                        f'<div class="result-card">'
                        f'<div class="result-label">CONFIDENCE SCORE</div>'
                        f'<div class="result-value">{result["confidence"]}%</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                with c:
                    st.markdown(
                        f'<div class="result-card">'
                        f'<div class="result-label">SENTIMENT</div>'
                        f'<div class="result-value">{result["sentiment"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                st.write("")

                st.markdown("### Confidence Level")

                st.progress(
                    min(result["confidence"] / 100, 1.0)
                )

                st.markdown(
                    '<div class="info-card">'
                    '<h4>Analysis Explanation</h4>'
                    + result["explanation"] +
                    '<p style="color:#999;font-size:12px;">'
                    'This is a model-generated category explanation, '
                    'not an explanation of individual words.</p>'
                    '</div>',
                    unsafe_allow_html=True
                )

                if result["probabilities"]:

                    st.write("")

                    with st.expander("View all category probabilities"):

                        probability_data = pd.DataFrame({
                            "Category": [
                                get_category_name(k)
                                for k in result["probabilities"].keys()
                            ],
                            "Probability (%)": list(
                                result["probabilities"].values()
                            )
                        })

                        probability_data = probability_data.sort_values(
                            "Probability (%)",
                            ascending=False
                        )

                        st.dataframe(
                            probability_data,
                            use_container_width=True,
                            hide_index=True
                        )

                if result["category"] == "not_cyberbullying":

                    st.success(
                        "The model classified this comment as not cyberbullying."
                    )

                else:

                    st.warning(
                        "Potentially harmful content may be present. "
                        "Review the comment and its context."
                    )

                st.caption(
                    "Predictions are automated estimates and may be incorrect. "
                    "Always consider context before making moderation decisions."
                )

            except Exception as e:

                st.error("Analysis error: " + str(e))


# ==========================================
# 10. BULK ANALYSIS
# ==========================================

elif page == "Bulk Analysis":

    st.markdown('<div class="page-kicker">◈ Batch CSV Pipeline</div>', unsafe_allow_html=True)
    st.title("Bulk Analysis")

    st.write("Upload a CSV file containing comments for batch prediction.")

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file:

        try:

            data = pd.read_csv(uploaded_file)

            st.subheader("Dataset Preview")

            st.dataframe(
                data.head(),
                use_container_width=True
            )

            if st.button("Analyze Dataset", use_container_width=True):

                if model_error:

                    st.error("Model loading error: " + model_error)

                else:

                    if "tweet_text" in data.columns:

                        text_column = "tweet_text"

                    else:

                        text_columns = data.select_dtypes(
                            include=["object", "string"]
                        ).columns.tolist()

                        if not text_columns:

                            st.error("No text column found.")
                            st.stop()

                        text_column = text_columns[0]

                    texts = data[text_column].fillna("").astype(str)

                    cleaned_texts = texts.apply(clean_text)

                    features = vectorizer.transform(cleaned_texts)

                    data["Predicted Category"] = model.predict(features)

                    data["Category Name"] = data[
                        "Predicted Category"
                    ].apply(get_category_name)

                    if hasattr(model, "predict_proba"):

                        probabilities = model.predict_proba(features)

                        data["Confidence (%)"] = (
                            probabilities.max(axis=1) * 100
                        ).round(2)

                    st.success("Analysis completed!")

                    st.subheader("Analysis Results")

                    st.dataframe(
                        data,
                        use_container_width=True
                    )

                    st.subheader("Category Distribution")

                    st.bar_chart(
                        data["Category Name"].value_counts()
                    )

                    csv = data.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Analysis Results",
                        data=csv,
                        file_name="bNicer_results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as e:

            st.error("CSV error: " + str(e))
            
# ==========================================
# SCREENSHOT COMMENT DETECTION
# Add inside the Bulk Analysis page
# ==========================================

st.markdown("---")
st.subheader("Screenshot Comment Detection")

st.write(
    "Upload screenshots containing comments. "
    "bNicer will extract the visible text and analyze each line."
)

uploaded_screenshots = st.file_uploader(
    "Upload screenshot(s)",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
    key="screenshot_comment_upload"
)

if uploaded_screenshots:

    extracted_text_parts = []

    for screenshot in uploaded_screenshots:
        try:
            image = Image.open(screenshot).convert("RGB")
            extracted_text = pytesseract.image_to_string(image)

            st.caption(f"Text extracted from: {screenshot.name}")

            if extracted_text.strip():
                extracted_text_parts.append(extracted_text.strip())
            else:
                st.warning(
                    f"No readable text found in {screenshot.name}."
                )

        except Exception as error:
            st.error(
                f"Could not read {screenshot.name}: {error}"
            )

    if extracted_text_parts:

        combined_text = "\n".join(extracted_text_parts)

        st.write(
            "Review the extracted text below. "
            "Put each comment on a separate line. "
            "Remove usernames or unrelated screenshot text before analyzing."
        )

        edited_text = st.text_area(
            "Extracted text — review or edit before analysis",
            value=combined_text,
            height=220,
            key="screenshot_extracted_text"
        )

        if st.button(
            "Analyze Screenshot Comments",
            key="analyze_screenshot_comments"
        ):

            comments = [
                line.strip()
                for line in edited_text.splitlines()
                if line.strip()
            ]

            if not comments:
                st.warning("No comments found to analyze.")

            else:
                screenshot_results = []

                progress = st.progress(0)
                status = st.empty()
                total_comments = len(comments)

                for index, comment in enumerate(comments):

                    try:
                        analysis = analyze_comment(comment)

                        screenshot_results.append({
                            "Comment": comment,
                            "Category": analysis.get("category", "Unknown"),
                            "Confidence": analysis.get("confidence", None),
                            "Sentiment": analysis.get("sentiment", "Unknown"),
                        })

                    except Exception as error:
                        screenshot_results.append({
                            "Comment": comment,
                            "Category": "Analysis error",
                            "Confidence": None,
                            "Sentiment": str(error),
                        })

                    progress.progress((index + 1) / total_comments)
                    status.write(
                        f"Analyzed {index + 1:,} of "
                        f"{total_comments:,} comments"
                    )

                screenshot_df = pd.DataFrame(screenshot_results)

                st.success(
                    f"Finished analyzing {len(screenshot_results):,} comments."
                )

                st.dataframe(
                    screenshot_df,
                    use_container_width=True
                )

                csv_data = screenshot_df.to_csv(
                    index=False
                ).encode("utf-8-sig")

                st.download_button(
                    "Download Screenshot Analysis CSV",
                    data=csv_data,
                    file_name="bnicer_screenshot_analysis.csv",
                    mime="text/csv",
                    key="download_screenshot_analysis"
                )

# ==========================================
# 11. SMART COMMENT REWRITER
# ==========================================

elif page == "Smart Comment Rewriter":

    st.markdown(
        '<div class="page-kicker">Respectful Tone Rewriter</div>',
        unsafe_allow_html=True
    )
    st.title("Smart Comment Rewriter")
    st.write(
        "Rewrite supported hostile phrases into more respectful wording. "
        "You can rewrite one comment or process a CSV file."
    )

    st.info(
        "This feature uses local rules, not generative AI. "
        "It only changes phrases covered by its rules. "
        "If no rule matches, the comment stays unchanged."
    )

    # ------------------------------------------
    # SINGLE COMMENT REWRITER
    # ------------------------------------------

    st.subheader("Rewrite one comment")

    original_comment = st.text_area(
        "Enter the comment you want to improve",
        placeholder="Example: You are stupid.",
        height=130,
        key="rewriter_input"
    )

    if st.button("Rewrite Comment", key="single_rewrite_button"):

        if not original_comment.strip():
            st.warning("Please enter a comment first.")

        else:
            rewritten_text, rules_used = rewrite_comment(original_comment)

            st.subheader("Rewritten comment")
            st.write(rewritten_text)

        if rules_used:
            st.caption("Rules applied: " + ", ".join(rules_used))
        else:
            st.info("No matching rule found. The comment was left unchanged.")

            st.download_button(
                "Download Rewritten Comment",
                data=rewritten_text,
                file_name="bnicer_rewritten_comment.txt",
                mime="text/plain",
                key="single_rewrite_download"
            )

    # ------------------------------------------
    # BULK CSV REWRITER
    # ------------------------------------------

    st.markdown("---")
    st.subheader("Rewrite comments from a CSV file")

    st.write(
        "Upload a CSV containing your comments. "
        "The app will keep the original data and add rewrite results."
    )

    uploaded_file = st.file_uploader(
        "Upload comments CSV",
        type=["csv"],
        key="bulk_rewriter_csv"
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            if uploaded_df.empty:
                st.warning("The uploaded CSV has no rows.")

            else:
                st.write(f"Rows loaded: {len(uploaded_df):,}")

                comment_column = st.selectbox(
                    "Select the column containing comments",
                    options=uploaded_df.columns.tolist(),
                    key="bulk_rewriter_column"
                )

                if st.button(
                    "Rewrite all comments",
                    key="run_bulk_rewriter"
                ):

                    result_df = uploaded_df.copy()

                    original_values = (
                        result_df[comment_column]
                        .fillna("")
                        .astype(str)
                    )

                    rewritten_values = []
                    rules_values = []
                    changed_values = []

                    progress = st.progress(0)
                    status = st.empty()
                    total_rows = len(original_values)

                    for index, comment in enumerate(original_values):

                        rewritten, rules_used = rewrite_comment(comment)

                        rewritten_values.append(rewritten)
                        rules_values.append(", ".join(rules_used))
                        changed_values.append(rewritten != comment)

                        if (index + 1) % 100 == 0 or index + 1 == total_rows:
                            progress.progress((index + 1) / total_rows)
                            status.write(
                                f"Processed {index + 1:,} of "
                                f"{total_rows:,} comments"
                            )

                    result_df["rewritten_comment"] = rewritten_values
                    result_df["rules_applied"] = rules_values
                    result_df["was_rewritten"] = changed_values

                    changed_count = int(result_df["was_rewritten"].sum())

                    st.success("Bulk rewriting completed.")

                    st.write(
                        f"Changed: {changed_count:,} of {total_rows:,} comments"
                    )

                    st.write(
                        f"Unchanged: {total_rows - changed_count:,} comments"
                    )

                    st.dataframe(
                        result_df.head(100),
                        use_container_width=True
                    )

                    csv_data = result_df.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        "Download rewritten CSV",
                        data=csv_data,
                        file_name="bnicer_rewritten_comments.csv",
                        mime="text/csv",
                        key="bulk_rewriter_download"
                    )

        except Exception as error:
            st.error(f"Could not process the CSV: {error}")

# ==========================================
# 12. DASHBOARD
# ==========================================

elif page == "Dashboard":

    st.markdown('<div class="page-kicker">◎ Model & Dataset Telemetry</div>', unsafe_allow_html=True)
    st.title("Analytics Dashboard")

    st.write("Overview of bNicer and its machine learning model.")

    if model_error:

        st.error("Model loading error: " + model_error)

    else:

        category_count = len(model.classes_)

        col1, col2, col3 = st.columns(3)

        col1.metric("Detection Categories", category_count)

        col2.metric("Model Type", "Logistic Regression")

        col3.metric("Vectorization", "TF-IDF")

        st.markdown("---")

        st.subheader("Detection Categories")

        category_data = pd.DataFrame({
            "Category": [
                get_category_name(category)
                for category in model.classes_
            ]
        })

        st.dataframe(
            category_data,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "The category list above is taken directly from the "
            "loaded model. Training dataset distribution is not "
            "shown here because it may differ from the live dataset."
        )

        if DATASET_PATH.exists():

            try:

                dataset = pd.read_csv(DATASET_PATH)

                if "cyberbullying_type" in dataset.columns:

                    st.subheader("Training Dataset Distribution")

                    distribution = (
                        dataset["cyberbullying_type"]
                        .value_counts()
                        .rename_axis("Category")
                        .reset_index(name="Records")
                    )

                    distribution["Category"] = distribution[
                        "Category"
                    ].apply(get_category_name)

                    st.bar_chart(
                        distribution.set_index("Category")
                    )

                    st.dataframe(
                        distribution,
                        use_container_width=True,
                        hide_index=True
                    )

            except Exception as e:

                st.warning("Could not read dataset: " + str(e))


# ==========================================
# 13. ABOUT
# ==========================================

elif page == "About":

    st.markdown('<div class="page-kicker">🛡 Platform Architecture</div>', unsafe_allow_html=True)
    st.title("About bNicer")

    st.write(
        "bNicer is an AI-powered cyberbullying detection "
        "platform developed using Python and machine learning."
    )

    st.markdown("---")

    st.subheader("Project Objectives")

    st.write("""
    - Identify potentially harmful online comments.
    - Classify comments into different cyberbullying categories.
    - Analyze the sentiment of written content.
    - Support safer online communication.
    - Provide batch analysis through CSV uploads.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - TF-IDF Vectorization
    - Logistic Regression
    - VADER Sentiment Analysis
    - Joblib
    """)

    st.subheader("Machine Learning")

    st.write(
        "The application uses a trained text classification model "
        "to predict categories from written comments. Sentiment "
        "analysis is performed separately using VADER."
    )

    st.subheader("Detection Categories")

    for category in [
        "Age-based Bullying",
        "Gender-based Bullying",
        "Religion-based Bullying",
        "Ethnicity-based Bullying",
        "Other Cyberbullying",
        "Not Cyberbullying"
    ]:

        st.write("- " + category)

    st.subheader("Important Note")

    st.write(
        "This project is an educational prototype. Its predictions "
        "should not be treated as definitive moderation decisions."
    )


# ==========================================
# 14. FOOTER
# ==========================================

st.markdown(
    '<div class="footer">'
    'bNicer | AI Powered Cyberbullying Detection'
    '<br>Building safer digital communities.'
    '</div>',
    unsafe_allow_html=True
)