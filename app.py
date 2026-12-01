import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Cellphone Price Predictor",
    page_icon="📱",
    layout="wide",
)

PRICE_LABELS = {
    0: "0 — Low Cost",
    1: "1 — Medium Cost",
    2: "2 — High Cost",
    3: "3 — Very High Cost",
}


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    feat_df = data.copy()
    feat_df["total_pixels"] = feat_df["px_height"] * feat_df["px_width"]
    feat_df["screen_area_cm2"] = feat_df["sc_h"] * feat_df["sc_w"]
    feat_df["pixel_density_proxy"] = np.where(
        feat_df["screen_area_cm2"] > 0,
        feat_df["total_pixels"] / feat_df["screen_area_cm2"],
        0.0,
    )
    feat_df["connectivity_score"] = (
        feat_df["blue"]
        + feat_df["dual_sim"]
        + feat_df["four_g"]
        + feat_df["three_g"]
        + feat_df["wifi"]
    )
    feat_df["total_camera_mp"] = feat_df["fc"] + feat_df["pc"]
    return feat_df


@st.cache_resource
def load_cellphone_model():
    possible_model_paths = [
        "model.pkl",
        os.path.join("Cellphone Price", "model.pkl"),
    ]
    model_path = next((p for p in possible_model_paths if os.path.exists(p)), None)
    if model_path is None:
        raise FileNotFoundError(
            "model.pkl not found. Run the model creation cell in your .ipynb notebook first."
        )

    bundle = joblib.load(model_path)
    if isinstance(bundle, dict) and "model" in bundle:
        model = bundle["model"]
        feature_cols = bundle.get("feature_cols")
        project_name = bundle.get("project_name", "Cellphone Price")
    else:
        model = bundle
        feature_cols = None
        project_name = "Cellphone Price"

    return model, feature_cols, project_name


model, feature_cols, project_name = load_cellphone_model()

st.title(f"📱 {project_name} — Price Range Predictor")
st.write(
    "Configure mobile phone hardware specifications to predict the estimated market price tier "
    "(0 = Low Cost to 3 = Very High Cost)."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Performance & Battery")
    ram = st.slider("RAM (MB)", min_value=256, max_value=4096, value=2048, step=64)
    battery_power = st.slider("Battery Power (mAh)", min_value=500, max_value=2000, value=1250, step=25)
    int_memory = st.slider("Internal Memory (GB)", min_value=2, max_value=128, value=32, step=2)
    clock_speed = st.slider("Clock Speed (GHz)", min_value=0.5, max_value=3.0, value=1.5, step=0.1)
    n_cores = st.slider("Processor Cores", min_value=1, max_value=8, value=4, step=1)
    talk_time = st.slider("Talk Time (Hours)", min_value=2, max_value=20, value=11, step=1)

with col2:
    st.subheader("Display & Body")
    px_width = st.slider("Pixel Resolution Width", min_value=500, max_value=2000, value=1280, step=10)
    px_height = st.slider("Pixel Resolution Height", min_value=0, max_value=2000, value=720, step=10)
    sc_h = st.slider("Screen Height (cm)", min_value=5, max_value=20, value=12, step=1)
    sc_w = st.slider("Screen Width (cm)", min_value=0, max_value=18, value=6, step=1)
    mobile_wt = st.slider("Mobile Weight (g)", min_value=80, max_value=210, value=140, step=1)
    m_dep = st.slider("Mobile Depth (cm)", min_value=0.1, max_value=1.0, value=0.5, step=0.1)

with col3:
    st.subheader("Camera & Connectivity")
    pc = st.slider("Primary Camera (MP)", min_value=0, max_value=20, value=12, step=1)
    fc = st.slider("Front Camera (MP)", min_value=0, max_value=20, value=5, step=1)
    four_g = st.selectbox("4G Support", options=[1, 0], index=0, format_func=lambda x: "Yes" if x == 1 else "No")
    three_g = st.selectbox("3G Support", options=[1, 0], index=0, format_func=lambda x: "Yes" if x == 1 else "No")
    wifi = st.selectbox("Wi-Fi", options=[1, 0], index=0, format_func=lambda x: "Yes" if x == 1 else "No")
    blue = st.selectbox("Bluetooth", options=[1, 0], index=0, format_func=lambda x: "Yes" if x == 1 else "No")
    dual_sim = st.selectbox("Dual SIM", options=[1, 0], index=0, format_func=lambda x: "Yes" if x == 1 else "No")
    touch_screen = st.selectbox("Touch Screen", options=[1, 0], index=0, format_func=lambda x: "Yes" if x == 1 else "No")

input_raw = pd.DataFrame([{
    "battery_power": battery_power,
    "blue": blue,
    "clock_speed": clock_speed,
    "dual_sim": dual_sim,
    "fc": fc,
    "four_g": four_g,
    "int_memory": int_memory,
    "m_dep": m_dep,
    "mobile_wt": mobile_wt,
    "n_cores": n_cores,
    "pc": pc,
    "px_height": px_height,
    "px_width": px_width,
    "ram": ram,
    "sc_h": sc_h,
    "sc_w": sc_w,
    "talk_time": talk_time,
    "three_g": three_g,
    "touch_screen": touch_screen,
    "wifi": wifi,
}])

input_fe = engineer_features(input_raw)
if feature_cols is not None:
    input_fe = input_fe[feature_cols]

pred_class = int(model.predict(input_fe)[0])
pred_probs = model.predict_proba(input_fe)[0]

st.divider()
st.subheader(f"Predicted Price Range: {PRICE_LABELS.get(pred_class, pred_class)}")

prob_df = pd.DataFrame({
    "Price Range": [PRICE_LABELS[i] for i in range(len(pred_probs))],
    "Probability (%)": np.round(pred_probs * 100, 2),
})
st.bar_chart(prob_df.set_index("Price Range"))