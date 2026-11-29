import altair as alt
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Edge Predictive Maintenance", page_icon="⚙️", layout="wide")

STATE_COLOR = {"NORMAL": "#2e9e5b", "WARNING": "#d99a00", "FAULT": "#d64545"}
THRESHOLDS = {"tree": (0.058, 0.385), "forest": (0.042, 0.299)}  # (warning, fault)

st.markdown(
    """<style>
    .badge{padding:1.1rem 1.4rem;border-radius:10px;color:#fff;font-size:2.2rem;font-weight:700;
           letter-spacing:.02em;text-align:center}
    .small{color:#5b6675;font-size:.85rem}
    </style>""",
    unsafe_allow_html=True,
)

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Connection")
    api = st.text_input("Cloud API address", "http://127.0.0.1:8000")
    refresh = st.slider("Refresh every (seconds)", 1, 10, 2)
    if st.button("Clear event history"):
        try:
            requests.delete(f"{api}/events", timeout=2)
        except requests.RequestException:
            st.warning("Could not reach the API.")
    st.caption("Results tabs show the final measured values from the project experiments.")

st.title("Edge-based predictive maintenance")
st.caption("ESP32 (Wokwi simulation) · AI4I 2020 dataset · decisions are made on the device")


def fetch(limit=300):
    try:
        r = requests.get(f"{api}/events", params={"limit": limit}, timeout=2)
        r.raise_for_status()
        return pd.DataFrame(r.json())
    except (requests.RequestException, ValueError):
        return None


def live_panel():
    df = fetch()
    if df is None:
        st.error("Cannot reach the cloud API. Start it with: uvicorn cloud.api:app --host 0.0.0.0 --port 8000")
        return
    if df.empty:
        st.info("No readings yet. Run the firmware in Wokwi and move a knob.")
        return

    df["t"] = pd.to_datetime(df["ts"])
    last = df.iloc[-1]
    warn, fault = THRESHOLDS.get(last["algo"], THRESHOLDS["tree"])

    c0, c1, c2, c3 = st.columns([2, 1, 1, 1])
    c0.markdown(f'<div class="badge" style="background:{STATE_COLOR[last["state"]]}">{last["state"]}</div>',
                unsafe_allow_html=True)
    c1.metric("Failure probability", f'{last["p"]:.3f}')
    c2.metric("On-device inference", f'{int(last["latency_us"])} µs')
    c3.metric("Model on device", "Random forest" if last["algo"] == "forest" else "Decision tree")

    r = st.columns(6)
    for col, (label, key, unit) in zip(r, [
        ("Type", "type", ""), ("Air temp", "air", " K"), ("Speed", "speed", " rpm"),
        ("Torque", "torque", " Nm"), ("Tool wear", "wear", " min"), ("Power", "power", " W")]):
        v = last[key]
        col.metric(label, v if isinstance(v, str) else f"{v:.0f}{unit}" if key != "torque" else f"{v:.1f}{unit}")

    base = alt.Chart(df).encode(x=alt.X("t:T", title=None))
    line = base.mark_line(color="#2a5db0").encode(y=alt.Y("p:Q", title="P(failure)", scale=alt.Scale(domain=[0, 1])))
    rules = alt.Chart(pd.DataFrame({"y": [warn, fault], "c": ["Warning", "Fault"]})).mark_rule(strokeDash=[5, 4]).encode(
        y="y:Q", color=alt.Color("c:N", scale=alt.Scale(domain=["Warning", "Fault"], range=["#d99a00", "#d64545"]),
                                 legend=alt.Legend(title="Alert threshold")))
    st.altair_chart((line + rules).properties(height=260), width="stretch")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Recent alerts")
        alerts = df[df["state"] != "NORMAL"].tail(12).iloc[::-1]
        if alerts.empty:
            st.write("No warnings or faults in the current window.")
        else:
            st.dataframe(alerts[["ts", "state", "p", "speed", "torque", "wear", "tdiff"]].rename(
                columns={"ts": "time", "p": "P(fail)", "tdiff": "temp diff"}), hide_index=True, width="stretch")
    with right:
        st.subheader("State share")
        counts = df["state"].value_counts().reindex(["NORMAL", "WARNING", "FAULT"], fill_value=0).reset_index()
        counts.columns = ["state", "readings"]
        st.altair_chart(alt.Chart(counts).mark_bar().encode(
            x=alt.X("state:N", sort=None, title=None), y=alt.Y("readings:Q", title=None),
            color=alt.Color("state:N", scale=alt.Scale(domain=list(STATE_COLOR), range=list(STATE_COLOR.values())),
                            legend=None)).properties(height=200), width="stretch")


tab_live, tab_ml, tab_edge, tab_mem = st.tabs(["Live monitor", "Model performance", "Edge vs cloud", "Footprint"])

with tab_live:
    st.fragment(run_every=f"{refresh}s")(live_panel)()

with tab_ml:
    st.subheader("Held-out test set (1,500 rows, 51 failures)")
    ml = pd.DataFrame([
        ["Decision tree (depth 6)", "Fault", 1.000, 0.765, 0.867, 39, 0, 12, 0.875, 0.936],
        ["Decision tree (depth 6)", "Warning", 0.383, 0.902, 0.538, 46, 74, 5, 0.875, 0.936],
        ["Random forest (20 trees, depth 6)", "Fault", 0.898, 0.863, 0.880, 44, 5, 7, 0.916, 0.979],
        ["Random forest (20 trees, depth 6)", "Warning", 0.511, 0.922, 0.657, 47, 45, 4, 0.916, 0.979],
    ], columns=["Model", "Alert", "Precision", "Recall", "F1", "Caught", "False alarms", "Missed", "PR-AUC", "ROC-AUC"])
    st.dataframe(ml, hide_index=True, width="stretch")
    st.caption("Thresholds were chosen on training data only. The dataset is synthetic, so scores partly reflect how "
               "learnable its failure rules are. The test set has only 51 failures, so small gaps are not conclusive.")

with tab_edge:
    st.subheader("Time to reach a decision (log scale)")
    lat = pd.DataFrame([
        ["Edge, on ESP32 (simulated)", "Tree", 0.033], ["Edge, on ESP32 (simulated)", "Forest", 0.647],
        ["Cloud API on the PC", "Tree", 26.3], ["Cloud API on the PC", "Forest", 30.4],
        ["Cloud, end to end via Wokwi", "Tree", 193.6], ["Cloud, end to end via Wokwi", "Forest", 190.3],
    ], columns=["Path", "Model", "ms"])
    st.altair_chart(alt.Chart(lat).mark_bar().encode(
        y=alt.Y("Path:N", sort=None, title=None), x=alt.X("ms:Q", scale=alt.Scale(type="log"), title="milliseconds"),
        color=alt.Color("Model:N", scale=alt.Scale(range=["#2a5db0", "#8aa6d6"])),
        yOffset="Model:N").properties(height=260), width="stretch")
    a, b, c = st.columns(3)
    a.metric("Data sent per decision, edge", "0 B")
    b.metric("Data sent per decision, cloud", "≥ 163 B", help="Application payload only: about 111 B request + 52 B response, excluding HTTP headers.")
    c.metric("Edge/cloud disagreements", "0 of 200", help="100 test rows per model.")
    st.markdown("**Offline test:** with the server stopped, the device raised a fault alert on every cycle "
                "(18 of 18) while the cloud path failed on 4 and recovered when the server returned.")
    st.caption("Edge times are simulated chip time. Wokwi's cloud time includes the simulator's network path (about 165 ms "
               "more than the same API on the PC), so treat it as end to end through the simulator, not as real network latency.")

with tab_mem:
    st.subheader("Memory cost on the ESP32")
    mem = pd.DataFrame([["Decision tree (depth 6)", 468, 0], ["Random forest (20 trees, depth 6)", 15828, 0],
                        ["WiFi + HTTP client (for the cloud path)", 742000, 26700]],
                       columns=["Component", "Extra flash (bytes)", "Extra static RAM (bytes)"])
    st.dataframe(mem, hide_index=True, width="stretch")
    st.caption("Measured by building identical firmware with and without each part. Model arrays are constants stored in "
               "flash. The WiFi row is approximate (compared across builds that differ in more than one way).")