# app.py
import streamlit as st
import matplotlib.pyplot as plt
from model import get_battery_report, chat_about_prediction

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="EV Battery Health Prediction System",
    page_icon="🔋",
    layout="wide"
)

# ==================================================
# STYLING
# ==================================================
st.markdown("""
<style>
.metric-card {
    background-color: #1e1e1e;
    color: white;
    padding: 22px;
    border-radius: 16px;
    text-align: center;
    box-shadow: 0px 4px 16px rgba(0,0,0,0.4);
}
.metric-icon { font-size: 34px; }
.low { color: #2ecc71; }
.medium { color: #f1c40f; }
.high { color: #e74c3c; }
</style>
""", unsafe_allow_html=True)

st.title("🔋 EV Battery Health Prediction System")
st.caption("SoH • RUL • Risk Assessment • Explainable AI Chatbot")

# ==================================================
# SESSION STATE
# ==================================================
if "chat" not in st.session_state:
    st.session_state.chat = []

if "history" not in st.session_state:
    st.session_state.history = []

if "last_report" not in st.session_state:
    st.session_state.last_report = None

# ==================================================
# LAYOUT
# ==================================================
left, right = st.columns([1.2, 2])

# ==================================================
# LEFT — INPUTS
# ==================================================
with left:
    st.subheader("🔧 Battery Parameters")

    cycle = st.slider("Charge–Discharge Cycles", 0, 2000, 900, 10)
    temperature = st.slider("Operating Temperature (°C)", -10, 60, 25)
    detailed = st.checkbox("Detailed Explanation (slower)")

    if st.button("🔍 Predict Battery Health"):
        report = get_battery_report(cycle, temperature, detailed)
        st.session_state.last_report = report
        st.session_state.history.append((cycle, report["soh"]))

        st.session_state.chat.append({
            "role": "assistant",
            "content": f"""
🔋 **Prediction Summary**
- SoH: **{report['soh']} %**
- RUL: **~{report['rul']} cycles**
"""
        })

    if st.session_state.history:
        st.subheader("📊 SoH Trend")
        cycles, sohs = zip(*st.session_state.history)
        fig, ax = plt.subplots()
        ax.plot(cycles, sohs, marker="o")
        ax.set_xlabel("Cycles")
        ax.set_ylabel("SoH (%)")
        st.pyplot(fig)

# ==================================================
# RIGHT — METRICS + CHAT
# ==================================================
with right:
    st.subheader("📌 Prediction Summary")

    if st.session_state.last_report:
        soh = st.session_state.last_report["soh"]
        rul = st.session_state.last_report["rul"]

        if soh >= 85:
            risk, cls = "Low", "low"
        elif soh >= 75:
            risk, cls = "Medium", "medium"
        else:
            risk, cls = "High", "high"

        c1, c2, c3 = st.columns(3)

        c1.markdown(f"""
<div class="metric-card">
<div class="metric-icon">🔋</div>
<h4>SoH</h4><h2>{soh}%</h2>
</div>""", unsafe_allow_html=True)

        c2.markdown(f"""
<div class="metric-card">
<div class="metric-icon">⏳</div>
<h4>RUL</h4><h2>{rul}</h2>
</div>""", unsafe_allow_html=True)

        c3.markdown(f"""
<div class="metric-card">
<div class="metric-icon">⚠️</div>
<h4>Risk</h4><h2 class="{cls}">{risk}</h2>
</div>""", unsafe_allow_html=True)

    st.divider()
    st.subheader("💬 Battery Health Chat")

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about battery condition, safety, or lifespan")

    if user_input:
        st.session_state.chat.append(
            {"role": "user", "content": user_input}
        )

        with st.chat_message("assistant"):
            if st.session_state.last_report is None:
                reply = "Please generate a prediction first."
            else:
                reply = chat_about_prediction(
                    user_input,
                    st.session_state.last_report
                )
            st.markdown(reply)

        st.session_state.chat.append(
            {"role": "assistant", "content": reply}
        )
