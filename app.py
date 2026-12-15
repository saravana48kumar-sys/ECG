import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="ECG Waveform Workbench", layout="wide")
st.title("Cardiovascular Arrhythmia & ECG Waveform Workbench")
st.caption("Research prototype — not for diagnosis or treatment.")

st.sidebar.header("Input")
mode = st.sidebar.selectbox(
    "Choose input",
    ["ECG interval CSV", "12-lead ECG image", "Live sensor stream"],
)

# Clinical predictions require models trained and validated on labeled data.
st.warning(
    "Predictions are for demonstration only. This app is not a medical device "
    "and must not be used for clinical decisions."
)

if mode == "ECG interval CSV":
    uploaded = st.file_uploader("Upload interval CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.subheader("Data preview")
        st.dataframe(df.head(20), use_container_width=True)

        st.write("Columns:", ", ".join(df.columns.astype(str)))

        rr_col = st.selectbox("RR interval column (ms)", df.columns)
        rr = pd.to_numeric(df[rr_col], errors="coerce").dropna()

        if len(rr) >= 2:
            # RMSSD is a common time-domain HRV measure, expressed in ms.
            hrv = np.sqrt(np.mean(np.diff(rr) ** 2))
            heart_rate = 60000 / rr.mean()

            c1, c2 = st.columns(2)
            c1.metric("Estimated HRV (RMSSD)", f"{hrv:.1f} ms")
            c2.metric("Mean heart rate", f"{heart_rate:.1f} bpm")

            fig, ax = plt.subplots()
            ax.plot(rr.values)
            ax.set(title="RR intervals", xlabel="Beat", ylabel="Interval (ms)")
            st.pyplot(fig)
        else:
            st.info("At least two valid RR intervals are needed to calculate RMSSD.")

        st.caption(
            "The app calculates RMSSD from RR intervals. It does not infer rhythm "
            "status without a validated, labeled classifier."
        )

elif mode == "12-lead ECG image":
    image = st.file_uploader(
        "Upload ECG plot image", type=["png", "jpg", "jpeg"]
    )
    if image:
        st.image(image, caption="Uploaded ECG plot", use_container_width=True)
        st.info(
            "Image-based waveform extraction and rhythm classification are not "
            "implemented. Use a validated ECG signal-processing model for this task."
        )

else:
    st.subheader("Live sensor stream")
    st.info(
        "Connect a device integration that supplies timestamped ECG or pulse-oximeter "
        "samples. This demo does not connect to hardware or process a live stream."
    )

st.divider()
st.subheader("Model training (optional)")
st.markdown(
    "To train the requested outputs, provide a labeled CSV with feature columns, "
    "`hrv_ms` as the regression target, and `rhythm_status` as the classification target."
)

training_file = st.file_uploader(
    "Upload labeled training CSV", type=["csv"], key="training"
)
if training_file:
    data = pd.read_csv(training_file)
    required = {"hrv_ms", "rhythm_status"}
    if not required.issubset(data.columns):
        st.error("Training CSV must contain `hrv_ms` and `rhythm_status` columns.")
    else:
        feature_cols = st.multiselect(
            "Select numeric feature columns",
            [
                col for col in data.select_dtypes(include="number").columns
                if col != "hrv_ms"
            ],
        )

        if st.button("Train demo models", disabled=not feature_cols):
            clean = data.dropna(subset=["hrv_ms", "rhythm_status"])
            X = clean[feature_cols]
            y_hrv = clean["hrv_ms"]
            y_rhythm = clean["rhythm_status"].astype(str)

            if len(clean) < 10:
                st.error("Provide at least 10 labeled rows for this demo.")
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y_hrv, test_size=0.2, random_state=42
                )
                reg = make_pipeline(
                    SimpleImputer(strategy="median"),
                    RandomForestRegressor(n_estimators=100, random_state=42),
                )
                reg.fit(X_train, y_train)
                st.metric(
                    "HRV test MAE",
                    f"{mean_absolute_error(y_test, reg.predict(X_test)):.2f} ms",
                )

                X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
                    X, y_rhythm, test_size=0.2, random_state=42,
                    stratify=y_rhythm if y_rhythm.nunique() > 1 else None,
                )
                clf = make_pipeline(
                    SimpleImputer(strategy="median"),
                    RandomForestClassifier(n_estimators=100, random_state=42),
                )
                clf.fit(X_train_c, y_train_c)
                st.metric(
                    "Rhythm test accuracy",
                    f"{accuracy_score(y_test_c, clf.predict(X_test_c)):.1%}",
                )
