from __future__ import annotations

from pathlib import Path

import joblib
from matplotlib import style
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

FEATURES = {
    "Ambient Temperature (°C)": "AT",
    "Exhaust Vacuum (cm Hg)": "V",
    "Ambient Pressure (mbar)": "AP",
    "Relative Humidity (%)": "RH",
}


@st.cache_resource
def load_model() -> object:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "RandomForest_CCPP_model.pkl",
        here.parent / "RandomForest_CCPP_model.pkl",
        Path.cwd() / "RandomForest_CCPP_model.pkl",
        Path.cwd() / "notebooks" / "RandomForest_CCPP_model.pkl",
    ]
    model_path = next((p for p in candidates if p.exists()), None)
    if model_path is None:
        raise FileNotFoundError(
            "Model file not found. Tried: " + ", ".join(str(p) for p in candidates)
        )
    return joblib.load(model_path)

# --
st.set_page_config(page_title="Power Plant Decision Support Dashboard", layout="wide")

st.markdown(
        """
        <style>
            /* App background */
            .stApp {
                background: radial-gradient(1200px circle at 20% 10%, rgba(99,102,241,0.22), transparent 40%),
                                        radial-gradient(900px circle at 80% 35%, rgba(56,189,248,0.14), transparent 45%),
                                        linear-gradient(135deg, #070b16 0%, #0b1220 55%, #070b16 100%);
                color: #eef2ff;
            }

            /* Force default text to white-ish */
            html, body, p, li, label, div, span, small {
                color: #eef2ff;
            }

            /* Titles / headings */
            h1 {
                color: #fbbf24; /* amber/yellow */
                text-shadow: 0 0 16px rgba(251, 191, 36, 0.18);
            }
            h2, h3, h4, h5 {
                color: #f8fafc;
            }

            /* Tighten default layout */
            .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }

            /* Card component */
            .pp-card {
                background: rgba(17, 24, 39, 0.60);
                border: 1px solid rgba(99, 102, 241, 0.55);
                border-radius: 14px;
                padding: 1.0rem 1.1rem;
                box-shadow:
                    0 0 0 1px rgba(56, 189, 248, 0.14),
                    0 12px 34px rgba(0,0,0,0.45),
                    0 0 26px rgba(99, 102, 241, 0.22);
            }
            .pp-card h3, .pp-card h4 { margin: 0 0 .25rem 0; color: #f8fafc; }
            .pp-muted { color: rgba(248, 250, 252, 0.72); font-size: 0.95rem; }

            /* Sidebar */
            section[data-testid="stSidebar"] {
                background: rgba(15, 23, 42, 0.65);
                border-right: 1px solid rgba(99, 102, 241, 0.28);
            }

            /* Buttons */
            .stButton>button,
            button[kind="primary"],
            button[kind="secondary"],
            button[data-testid^="baseButton-"],
            [data-testid="stFormSubmitButton"] button,
            form button {
                border-radius: 10px;
                border: 1px solid rgba(148, 163, 184, 0.55);
                background: linear-gradient(135deg, rgba(107,114,128,0.98), rgba(55,65,81,0.95)) !important;
                color: #ffffff !important;
                font-weight: 700 !important;
                text-shadow: 0 1px 0 rgba(0,0,0,0.35);
            }
            .stButton>button:hover,
            button[kind="primary"]:hover,
            button[kind="secondary"]:hover,
            button[data-testid^="baseButton-"]:hover,
            [data-testid="stFormSubmitButton"] button:hover,
            form button:hover {
                background: linear-gradient(135deg, rgba(156,163,175,0.98), rgba(75,85,99,0.95)) !important;
            }

            /* Ensure button label text is visible */
            .stButton>button *,
            button[kind="primary"] *,
            button[kind="secondary"] *,
            button[data-testid^="baseButton-"] *,
            [data-testid="stFormSubmitButton"] button *,
            form button * {
                color: #ffffff !important;
                opacity: 1 !important;
            }

            /* Some Streamlit buttons render text in spans/divs */
            .stButton>button,
            [data-testid="stFormSubmitButton"] button,
            form button {
                font-size: 0.95rem !important;
                letter-spacing: 0.2px;
            }

            /* Number input +/- buttons */
            [data-testid="stNumberInput"] button {
                background: rgba(107,114,128,0.85) !important;
                border: 1px solid rgba(148, 163, 184, 0.55) !important;
                min-height: 36px;
                min-width: 36px;
            }
            [data-testid="stNumberInput"] button:hover {
                background: rgba(156,163,175,0.85) !important;
            }
            [data-testid="stNumberInput"] button svg {
                fill: #ffffff !important;
                color: #ffffff !important;
                opacity: 1 !important;
            }

            /* Inputs: make text visible (dark input + white text) */
            [data-testid="stNumberInput"] input {
                background: rgba(2, 6, 23, 0.65) !important;
                color: #ffffff !important;
                border: 1px solid rgba(99, 102, 241, 0.40) !important;
            }
            [data-testid="stNumberInput"] input::placeholder {
                color: rgba(255,255,255,0.65) !important;
            }

            /* Selectbox (e.g., "Parameter to vary"): match ash button style */
            div[data-baseweb="select"] > div {
                background: linear-gradient(135deg, rgba(107,114,128,0.98), rgba(55,65,81,0.95)) !important;
                border: 1px solid rgba(148, 163, 184, 0.55) !important;
                border-radius: 10px !important;
            }
            div[data-baseweb="select"] * {
                color: #ffffff !important;
            }
            div[data-baseweb="select"] svg {
                fill: #ffffff !important;
                color: #ffffff !important;
            }
            /* Dropdown menu */
            div[role="listbox"],
            ul[role="listbox"],
            div[data-baseweb="popover"] div[role="listbox"],
            div[data-baseweb="popover"] ul[role="listbox"] {
                background: rgba(107,114,128,0.96) !important;
                border: 1px solid rgba(148, 163, 184, 0.55) !important;
            }
            div[role="option"],
            li[role="option"] {
                background: rgba(107,114,128,0.96) !important;
                color: #ffffff !important;
            }
            div[role="option"]:hover,
            li[role="option"]:hover {
                background: rgba(156,163,175,0.96) !important;
                color: #ffffff !important;
            }
            div[role="option"][aria-selected="true"],
            li[role="option"][aria-selected="true"] {
                background: rgba(75,85,99,0.96) !important;
                color: #ffffff !important;
            }

            /* Sliders */
            [data-testid="stSlider"] {
                color: #ffffff !important;
            }

            /* Inputs borders a bit brighter */
            [data-testid="stNumberInput"] input,
            [data-testid="stSelectbox"] div,
            [data-testid="stSlider"] {
                border-color: rgba(99, 102, 241, 0.35) !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
)

st.title("Power Plant Decision Support Dashboard")
st.caption(
    "Predict power output from ambient conditions, explore what-if scenarios, and find high-output operating settings."
)

model = load_model()

st.sidebar.markdown("### Real Scenario Inputs")
st.sidebar.caption("Adjust plant ambient conditions (typical operating ranges).")

if "applied_inputs" not in st.session_state:
    st.session_state["applied_inputs"] = {
        "ambient_temperature": 25.0,
        "exhaust_vacuum": 70.0,
        "ambient_pressure": 1013.0,
        "relative_humidity": 50.0,
    }

with st.sidebar.form("ambient_inputs", clear_on_submit=False):
    ambient_temperature = st.number_input(
        "Ambient Temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        value=float(st.session_state["applied_inputs"]["ambient_temperature"]),
        step=0.1,
    )
    exhaust_vacuum = st.number_input(
        "Exhaust Vacuum (cm Hg)",
        min_value=50.0,
        max_value=100.0,
        value=float(st.session_state["applied_inputs"]["exhaust_vacuum"]),
        step=0.1,
    )
    ambient_pressure = st.number_input(
        "Ambient Pressure (mbar)",
        min_value=980.0,
        max_value=1050.0,
        value=float(st.session_state["applied_inputs"]["ambient_pressure"]),
        step=0.1,
    )
    relative_humidity = st.number_input(
        "Relative Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=float(st.session_state["applied_inputs"]["relative_humidity"]),
        step=0.1,
    )

    apply_clicked = st.form_submit_button("Enter / Update")

if apply_clicked:
    st.session_state["applied_inputs"] = {
        "ambient_temperature": float(ambient_temperature),
        "exhaust_vacuum": float(exhaust_vacuum),
        "ambient_pressure": float(ambient_pressure),
        "relative_humidity": float(relative_humidity),
    }

applied = st.session_state["applied_inputs"]
ambient_temperature = float(applied["ambient_temperature"])
exhaust_vacuum = float(applied["exhaust_vacuum"])
ambient_pressure = float(applied["ambient_pressure"])
relative_humidity = float(applied["relative_humidity"])

input_df = pd.DataFrame(
    [[ambient_temperature, exhaust_vacuum, ambient_pressure, relative_humidity]],
    columns=["AT", "V", "AP", "RH"],
)


predicted_pe = float(model.predict(input_df)[0])

left, right = st.columns([1, 1])
with left:
        st.markdown(
                f"""
                <div class="pp-card">
                    <h4>Predicted Power Output</h4>
                    <div class="pp-muted">Based on the selected ambient conditions</div>
                    <h3 style="margin-top:.6rem;">{predicted_pe:.2f} MW</h3>
                </div>
                """,
                unsafe_allow_html=True,
        )

with right:
        st.markdown(
                """
                <div class="pp-card">
                    <h4>Current Scenario</h4>
                    <div class="pp-muted">Inputs represent a realistic operating snapshot</div>
                </div>
                """,
                unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        c1.metric("Ambient Temperature (°C)", f"{ambient_temperature:.1f}")
        c2.metric("Exhaust Vacuum (cm Hg)", f"{exhaust_vacuum:.1f}")
        c3, c4 = st.columns(2)
        c3.metric("Ambient Pressure (mbar)", f"{ambient_pressure:.1f}")
        c4.metric("Relative Humidity (%)", f"{relative_humidity:.1f}")


st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)
st.markdown("<div class='pp-card'><h4>Scenario Simulation (What-If)</h4><div class='pp-muted'>Vary one factor while holding the other inputs constant.</div></div>", unsafe_allow_html=True)

simulate_label = st.selectbox("Parameter to vary", list(FEATURES.keys()))
simulate_feature = FEATURES[simulate_label]

ranges = {
    "AT": (0.0, 50.0),
    "V": (50.0, 100.0),
    "AP": (980.0, 1050.0),
    "RH": (0.0, 100.0),
}
min_val, max_val = ranges[simulate_feature]
range_vals = st.slider(
    "Simulation range",
    float(min_val),
    float(max_val),
    (float(min_val), float(max_val)),
    step=0.5,
)
step = st.number_input("Step size", min_value=0.1, max_value=5.0, value=1.0, step=0.1)

param_range = np.arange(range_vals[0], range_vals[1] + step, step)
scenario_results: list[float] = []
for val in param_range:
    temp = input_df.copy()
    temp[simulate_feature] = float(val)
    scenario_results.append(float(model.predict(temp)[0]))

fig, ax = plt.subplots(figsize=(9, 4))
fig.patch.set_facecolor("#0b1220")
ax.set_facecolor("#0a0b0d")
ax.plot(param_range, scenario_results, marker="o", linewidth=2, color="#60a5fa")
ax.set_xlabel(simulate_label)
ax.set_ylabel("Predicted Power Output (MW)")
ax.set_title("What-If Sensitivity")
ax.tick_params(colors="#e5e7eb")
ax.xaxis.label.set_color("#e5e7eb")
ax.yaxis.label.set_color("#e5e7eb")
ax.title.set_color("#f8fafc")
ax.grid(True, alpha=0.25, color="#93c5fd")
st.pyplot(fig)


st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)
st.markdown("<div class='pp-card'><h4>Model Drivers (Feature Importance)</h4><div class='pp-muted'>How much each input contributes in this model.</div></div>", unsafe_allow_html=True)

feature_labels = {
    "AT": "Ambient Temperature (°C)",
    "V": "Exhaust Vacuum (cm Hg)",
    "AP": "Ambient Pressure (mbar)",
    "RH": "Relative Humidity (%)",
}

raw_importances = list(getattr(model, "feature_importances_", [0, 0, 0, 0]))
importance = pd.DataFrame(
    {
        "Feature": [feature_labels[f] for f in ["AT", "V", "AP", "RH"]],
        "Importance": raw_importances,
    }
).sort_values(by="Importance", ascending=False)

if float(np.sum(importance["Importance"])) <= 0:
    st.warning("Feature importances are not available for this model.")
else:
    fig2, ax2 = plt.subplots(figsize=(8.5, 4.5))
    fig2.patch.set_facecolor("#0b1220")
    ax2.set_facecolor("#0b1220")
    # Distinct colors on dark background (purple, cyan, green, orange)
    colors = ["#a78bfa", "#22d3ee", "#34d399", "#fb923c"]
    ax2.pie(
        importance["Importance"],
        labels=None,
        autopct="%1.1f%%",
        startangle=90,
        colors=colors[: len(importance)],
        textprops={"color": "#f8fafc", "fontsize": 10},
        wedgeprops={"edgecolor": "#bbc6dc", "linewidth": 1.0},
    )
    ax2.axis("equal")
    ax2.set_title("Feature Importance Share")
    ax2.title.set_color("#f8fafc")
    leg = ax2.legend(
        importance["Feature"].tolist(),
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        labelcolor="#e5e7eb",
    )
    for t in leg.get_texts():
        t.set_color("#e5e7eb")
    st.pyplot(fig2)


st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)
st.markdown("<div class='pp-card'><h4>Optimization (Find High Output)</h4><div class='pp-muted'>Searches a realistic grid of operating conditions to find a high predicted output.</div></div>", unsafe_allow_html=True)

if st.button("Find High-Output Scenario"):
    at_range = np.arange(20, 40, 1)
    v_range = np.arange(60, 80, 1)
    ap_range = np.arange(1000, 1025, 2)
    rh_range = np.arange(20, 60, 5)

    with st.spinner("Searching scenarios..."):
        grid = np.array(np.meshgrid(at_range, v_range, ap_range, rh_range, indexing="ij"))
        grid = grid.reshape(4, -1).T
        grid_df = pd.DataFrame(grid, columns=["AT", "V", "AP", "RH"])
        preds = model.predict(grid_df)
        preds = np.asarray(preds, dtype=float)
        best_idx = int(np.argmax(preds))
        best_pe = float(preds[best_idx])
        best_row = grid_df.iloc[best_idx]

    st.success(f"Max Predicted Power Output: {best_pe:.2f} MW")
    st.info(
        "Optimal Scenario: "
        f"Ambient Temperature={float(best_row['AT']):.1f} °C, "
        f"Exhaust Vacuum={float(best_row['V']):.1f} cm Hg, "
        f"Ambient Pressure={float(best_row['AP']):.1f} mbar, "
        f"Relative Humidity={float(best_row['RH']):.1f}%"
    )
