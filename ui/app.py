import streamlit as st
import requests
from PIL import Image

API_BASE = "http://localhost:8000"

# ---------------------------- Page Style ----------------------------
st.set_page_config(page_title="VLM-Based Medical Image Description", layout="wide")

# Background color and card styling
st.markdown("""
<style>
    .main {
        background-color: #f7f7f7;
    }
    .card {
        padding: 20px;
        margin-bottom: 20px;
        border-radius: 8px;
        background-color: white;
        box-shadow: 0px 2px 6px rgba(0,0,0,0.1);
    }
    .uploadbox {
        padding: 15px;
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        margin-bottom: 15px;
    }
    .stButton>button {
        width: 100%;
        border-radius: 6px;
        padding: 10px 0px;
        border: none;
        background-color: #2a4d69;
        color: white;
        font-weight: 500;
    }
    .stButton>button:hover {
        background-color: #1d364a;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------- Title ----------------------------
st.markdown("""
# Development and Validation of a Visual Language Model Based Description of Medical Images  
### Multi-Agent Pathology Gross Description System
""")

left, right = st.columns([1, 2])

# ---------------- LEFT PANEL ----------------
with left:
    st.markdown("### Upload Medical Specimen Image")

    st.markdown('<div class="uploadbox">', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload PNG or JPG image", type=["png", "jpg", "jpeg"])
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded:
        st.image(Image.open(uploaded), caption="Uploaded Specimen", use_column_width=True)

    st.markdown("### Run System Modules")

    btn1 = st.button("Agent 1 – Preprocess Image")
    btn2 = st.button("Agent 2 – Organ Identification")
    btn3 = st.button("Agent 3 – Generate Pathology Report")
    btn4 = st.button("Run Full Pipeline (Agents 1 → 2 → 3)")

# ---------------- RIGHT PANEL ----------------
with right:
    st.markdown("### Output")

    def call_api(endpoint: str):
        if not uploaded:
            st.error("Please upload an image first.")
            return None

        files = {"image": (uploaded.name, uploaded.getvalue(), uploaded.type)}
        try:
            r = requests.post(API_BASE + endpoint, files=files)
            if r.status_code != 200:
                st.error(f"HTTP {r.status_code}: {r.text}")
                return None
            return r.json()
        except Exception as e:
            st.error(f"Request failed: {e}")
            return None

    # ---------------- Agent 1 ----------------
    if btn1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Agent 1 – Preprocessing Output")
        res = call_api("/preprocess")
        if res:
            st.write("Cleaned Image Path:", res.get("cleaned_image_path"))
        st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- Agent 2 ----------------
    if btn2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Agent 2 – Organ Identification Output")
        res = call_api("/classify")
        if res:
            st.write("Organ Identified:", res.get("organ"))
            st.write("Confidence:", res.get("confidence"))
        st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- Agent 3 ----------------
    if btn3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Agent 3 – Generated Gross Pathology Report")
        res = call_api("/report")
        if res:
            rep = res.get("report", {})
            st.write("**Specimen Type:**", rep.get("specimen_type"))
            st.write("**Dimensions:**", rep.get("dimensions"))
            st.write("**External Surface:**", rep.get("external_surface"))
            st.write("**Cut Section:**", rep.get("cut_section"))
            st.write("**Abnormalities:**", rep.get("abnormalities"))
            st.write("**Impression:**", rep.get("impression"))
        st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- Full Pipeline ----------------
    if btn4:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Full Pipeline Output")
        res = call_api("/pipeline")
        if res:
            st.write("**Cleaned Image Path:**", res.get("cleaned_image_path"))
            st.write("**Classification:**")
            st.json(res.get("classification"))
            st.write("**Generated Report:**")
            rep = res.get("report", {}).get("report", {})
            for k, v in rep.items():
                st.write(f"**{k.replace('_',' ').title()}:** {v}")
        st.markdown('</div>', unsafe_allow_html=True)
