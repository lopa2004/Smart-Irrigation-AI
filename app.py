
import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

# =========================================================
# Smart Irrigation AI
# Machine Learning Prediction and Agricultural Analytics
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "irrigation_model.joblib"

DATA_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "irrigation_dataset.xlsx",
    BASE_DIR / "data" / "raw" / "irrigation_dataset.csv",
    BASE_DIR / "data" / "irrigation_dataset.xlsx",
    BASE_DIR / "data" / "irrigation_dataset.csv",
]

TEST_PREDICTIONS_PATH = BASE_DIR / "outputs" / "test_predictions.csv"

DEFAULT_FEATURES = [
    "CropType",
    "CropDays",
    "Soil Moisture",
    "Soil Temperature",
    "Temperature",
    "Humidity",
]

TARGET_COLUMN = "Irrigation(Y/N)"

# ----------------------- Page Configuration -----------------------

st.set_page_config(
    page_title="Smart Irrigation AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------- Styling -----------------------

st.markdown(
    """
    <style>
    .stApp {
        background: #f6f9f6;
        color: #193527;
    }

    [data-testid="stHeader"] {
        background: rgba(246,249,246,.95);
    }

    [data-testid="stSidebar"] {
        background: #eaf3ec;
    }

    [data-testid="stSidebar"] * {
        color: #183b27;
    }

    h1, h2, h3 {
        color: #174d30;
    }

    .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        background: linear-gradient(115deg, #14532d, #27834d);
        color: white;
        margin-bottom: 1.2rem;
    }

    .hero h1 {
        color: white !important;
        margin: 0 0 .35rem 0;
    }

    .hero p {
        color: #e7f5e9 !important;
        margin: 0;
        font-size: 1rem;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #dce9de;
        padding: 14px;
        border-radius: 13px;
    }

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #193527 !important;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background: #198047;
        color: white;
        border: 0;
        border-radius: 9px;
        min-height: 44px;
        font-weight: 650;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #14532d;
        color: white;
        border: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------- Load Trained Model -----------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Could not find the trained model at: {MODEL_PATH}"
        )

    saved = joblib.load(MODEL_PATH)

    if isinstance(saved, dict):
        model = saved.get("model", saved.get("pipeline"))
        features = saved.get("features") or DEFAULT_FEATURES

        if model is None:
            raise ValueError(
                "The saved model dictionary does not contain "
                "'model' or 'pipeline'."
            )
    else:
        model = saved
        features = DEFAULT_FEATURES

    return model, list(features)


# ----------------------- Load Dataset -----------------------

@st.cache_data
def load_dataset():
    for path in DATA_CANDIDATES:
        if path.exists():
            if path.suffix.lower() == ".xlsx":
                df = pd.read_excel(path)
            else:
                df = pd.read_csv(path)

            # Remove unnecessary Excel columns.
            df = df.loc[
                :,
                ~df.columns.astype(str).str.match(r"^Unnamed")
            ]

            return df, str(path.relative_to(BASE_DIR))

    return None, None


# ----------------------- Prediction Helpers -----------------------

def prediction_label(value):
    """Convert the dataset's 0/1 label into readable text."""

    try:
        numeric = int(value)

        if numeric == 1:
            return "Irrigation Required"

        if numeric == 0:
            return "Irrigation Not Required"

    except (TypeError, ValueError):
        pass

    return str(value)


def make_model_input(input_values, features):
    missing = [
        name for name in features
        if name not in input_values
    ]

    if missing:
        raise ValueError(
            "The saved model expects these feature(s) that are not "
            "configured in the app: "
            + ", ".join(missing)
        )

    return pd.DataFrame([
        {name: input_values[name] for name in features}
    ])


def make_prediction(model, model_input):
    prediction = model.predict(model_input)[0]
    probability = None

    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(model_input)[0]
            classes = list(model.classes_)

            if 1 in classes:
                probability = (
                    float(probabilities[classes.index(1)]) * 100
                )

        except (AttributeError, ValueError, IndexError):
            probability = None

    return prediction, probability


def show_prediction_result(prediction, probability=None):
    if str(prediction) == "1":
        st.success("### Irrigation Required")
        st.write(
            "The trained model predicts that irrigation is "
            "required for these inputs."
        )

    elif str(prediction) == "0":
        st.info("### Irrigation Not Required")
        st.write(
            "The trained model predicts that irrigation is "
            "not required for these inputs."
        )

    else:
        st.success(f"### Predicted class: {prediction}")

    if probability is not None:
        st.metric(
            "Model probability for class 1",
            f"{probability:.1f}%"
        )

        st.caption(
            "This is the model's estimated probability for class 1, "
            "not a guarantee that irrigation is necessary in real "
            "field conditions."
        )


# ----------------------- Left Label, Right Input -----------------------

def input_row(label, description, input_function):
    """Display the label and explanation on the left, input on the right."""

    left, right = st.columns(
        [1, 1.5],
        vertical_alignment="center"
    )

    with left:
        st.markdown(f"**{label}**")
        st.caption(description)

    with right:
        return input_function()


# ----------------------- Header -----------------------

st.markdown(
    """
    <div class="hero">
        <h1>Smart Irrigation AI</h1>
        <p>
            Machine Learning-Based Irrigation Prediction
            and Agricultural Analytics
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------- Sidebar Navigation -----------------------

with st.sidebar:
    st.markdown("## Smart Irrigation AI")
    st.caption("Agricultural decision-support dashboard")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Irrigation Prediction",
            "Batch Prediction",
            "Data Analytics",
            "Model Insights",
        ],
    )

    st.divider()

    st.markdown("**Technology**")
    st.write("Python · Pandas · Scikit-learn")
    st.write("Random Forest · Streamlit")

    st.divider()
    st.caption("B.Tech CSE Project | 2027")


# ----------------------- Load Model and Dataset -----------------------

try:
    model, features = load_model()

except Exception as error:
    st.error(f"Unable to load the trained ML model. {error}")
    st.info(
        "Check that models/irrigation_model.joblib exists "
        "and matches the saved model format."
    )
    st.stop()


try:
    dataset, dataset_source = load_dataset()

except Exception as error:
    dataset, dataset_source = None, None
    st.warning(
        f"The model loaded, but the dataset could not be read: {error}"
    )


# =========================================================
# PAGE 1: DASHBOARD
# =========================================================

if page == "Dashboard":

    st.subheader("Dashboard Overview")

    st.write(
        "Analyze agricultural records and use the trained "
        "machine learning model to estimate whether irrigation "
        "is required. This application does not simulate a "
        "greenhouse or control physical equipment."
    )

    total_records = (
        len(dataset) if dataset is not None else 0
    )

    target_count = (
        dataset[TARGET_COLUMN].nunique()
        if dataset is not None
        and TARGET_COLUMN in dataset.columns
        else 0
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Dataset Records",
        f"{total_records:,}"
        if dataset is not None
        else "Not loaded"
    )

    c2.metric("Model", type(model).__name__)

    c3.metric(
        "Target Classes",
        str(target_count) if target_count else "Model-based"
    )

    st.markdown("### How It Works")

    a, b, c = st.columns(3)

    with a:
        st.markdown("#### 1. Enter Data")
        st.write(
            "Provide crop, soil and environmental measurements."
        )

    with b:
        st.markdown("#### 2. Predict")
        st.write(
            "The trained model analyzes the input features."
        )

    with c:
        st.markdown("#### 3. Review")
        st.write(
            "View the prediction and explore dataset patterns."
        )

    # Dataset preview belongs inside the Dashboard page.
    if dataset is not None:

        st.markdown("### Dataset Preview")
        st.caption(f"Loaded from `{dataset_source}`")

        st.dataframe(
            dataset.head(8),
            use_container_width=True,
            hide_index=True
        )

        if TARGET_COLUMN in dataset.columns:

            st.markdown("### Irrigation Label Distribution")

            counts = (
                dataset[TARGET_COLUMN]
                .astype(str)
                .value_counts()
                .sort_index()
            )

            chart_data = pd.DataFrame({
                "Irrigation Label": counts.index,
                "Records": counts.values,
            }).set_index("Irrigation Label")

            st.bar_chart(chart_data)

    else:
        st.info(
            "Dataset file not found in data/raw/. "
            "The trained model can still be used on the Prediction page."
        )


# =========================================================
# PAGE 2: IRRIGATION PREDICTION
# =========================================================

elif page == "Irrigation Prediction":

    st.subheader("Irrigation Prediction")

    st.write(
        "Enter values in the same units and coding scheme "
        "used by the training dataset."
    )

    with st.form("prediction_form"):

        crop_type = input_row(
            "Crop Type",
            "Enter the crop code used in the dataset.",
            lambda: st.number_input(
                "Crop Type",
                min_value=0,
                value=1,
                step=1,
                label_visibility="collapsed"
            )
        )

        crop_days = input_row(
            "Crop Days",
            "Number of days since planting.",
            lambda: st.number_input(
                "Crop Days",
                min_value=0,
                value=4,
                step=1,
                label_visibility="collapsed"
            )
        )

        soil_moisture = input_row(
            "Soil Moisture",
            "Enter the value in the dataset's units.",
            lambda: st.number_input(
                "Soil Moisture",
                min_value=0.0,
                value=140.0,
                step=10.0,
                label_visibility="collapsed"
            )
        )

        soil_temperature = input_row(
            "Soil Temperature",
            "Soil temperature in degrees Celsius.",
            lambda: st.number_input(
                "Soil Temperature",
                value=24.0,
                step=1.0,
                label_visibility="collapsed"
            )
        )

        air_temperature = input_row(
            "Air Temperature",
            "Surrounding air temperature in degrees Celsius.",
            lambda: st.number_input(
                "Air Temperature",
                value=28.0,
                step=1.0,
                label_visibility="collapsed"
            )
        )

        humidity = input_row(
            "Humidity",
            "Humidity value from 0 to 100%.",
            lambda: st.number_input(
                "Humidity",
                min_value=0.0,
                max_value=100.0,
                value=62.0,
                step=1.0,
                label_visibility="collapsed"
            )
        )

        submitted = st.form_submit_button(
            "Predict Irrigation Requirement",
            use_container_width=True
        )

    if submitted:

        input_values = {
            "CropType": crop_type,
            "CropDays": crop_days,
            "Soil Moisture": soil_moisture,
            "Soil Temperature": soil_temperature,
            "Temperature": air_temperature,
            "Humidity": humidity,
        }

        try:
            model_input = make_model_input(
                input_values,
                features
            )

            prediction, probability = make_prediction(
                model,
                model_input
            )

            st.markdown("### Prediction Result")

            show_prediction_result(
                prediction,
                probability
            )

            with st.expander("View submitted input values"):
                st.dataframe(
                    model_input,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# =========================================================
# PAGE 3: BATCH PREDICTION
# =========================================================

elif page == "Batch Prediction":

    st.subheader("Batch Prediction")

    st.write(
        "Upload a CSV file containing the same feature columns "
        "used during model training. The app will add predictions "
        "and let you download the results."
    )

    st.caption(
        "Required feature columns: " + ", ".join(features)
    )

    uploaded = st.file_uploader(
        "Upload input CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:
            batch_df = pd.read_csv(uploaded)

            missing = [
                name for name in features
                if name not in batch_df.columns
            ]

            if missing:
                st.error(
                    "Missing required column(s): "
                    + ", ".join(missing)
                )

                st.write(
                    "Columns found in your file:",
                    ", ".join(map(str, batch_df.columns))
                )

            elif batch_df.empty:
                st.warning(
                    "The uploaded CSV contains no rows."
                )

            else:
                model_features = batch_df[features].copy()

                predictions = model.predict(model_features)

                result_df = batch_df.copy()

                result_df["Irrigation Prediction"] = [
                    prediction_label(value)
                    for value in predictions
                ]

                if hasattr(model, "predict_proba"):

                    try:
                        probabilities = model.predict_proba(
                            model_features
                        )

                        classes = list(model.classes_)

                        if 1 in classes:
                            result_df[
                                "Class 1 Probability (%)"
                            ] = np.round(
                                probabilities[:, classes.index(1)] * 100,
                                2
                            )

                    except (
                        ValueError,
                        AttributeError,
                        IndexError
                    ):
                        pass

                st.success(
                    f"Generated predictions for {len(result_df)} record(s)."
                )

                st.dataframe(
                    result_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "Download Prediction Results (CSV)",
                    data=result_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    file_name="smart_irrigation_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as error:
            st.error(
                f"Could not process the uploaded CSV: {error}"
            )


# =========================================================
# PAGE 4: DATA ANALYTICS
# =========================================================

elif page == "Data Analytics":

    st.subheader("Agricultural Data Analytics")

    if dataset is None:

        st.warning(
            "Dataset not found. Place the Excel or CSV file "
            "inside data/raw/."
        )

    else:
        st.caption(f"Source: `{dataset_source}`")
        st.write("Use the filters to explore the dataset.")

        filtered = dataset.copy()

        if TARGET_COLUMN in filtered.columns:

            labels = sorted(
                filtered[TARGET_COLUMN]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_labels = st.multiselect(
                "Filter by irrigation label",
                options=labels,
                default=labels
            )

            filtered = filtered[
                filtered[TARGET_COLUMN]
                .astype(str)
                .isin(selected_labels)
            ]

        numeric_cols = filtered.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_cols:

            chosen_column = st.selectbox(
                "Choose a numeric field to summarize",
                numeric_cols
            )

            values = pd.to_numeric(
                filtered[chosen_column],
                errors="coerce"
            ).dropna()

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Rows after filtering",
                f"{len(filtered):,}"
            )

            m2.metric(
                "Average",
                f"{values.mean():.2f}"
                if not values.empty
                else "N/A"
            )

            m3.metric(
                "Median",
                f"{values.median():.2f}"
                if not values.empty
                else "N/A"
            )

            if not values.empty:

                st.markdown(
                    f"### Distribution of {chosen_column}"
                )

                st.bar_chart(
                    values.value_counts().sort_index().head(30)
                )

        if TARGET_COLUMN in filtered.columns:

            st.markdown("### Irrigation Label Counts")

            label_counts = (
                filtered[TARGET_COLUMN]
                .astype(str)
                .value_counts()
            )

            st.bar_chart(label_counts)

        st.markdown("### Filtered Records")

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Filtered Dataset (CSV)",
            data=filtered.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="filtered_irrigation_dataset.csv",
            mime="text/csv"
        )


# =========================================================
# PAGE 5: MODEL INSIGHTS
# =========================================================

elif page == "Model Insights":

    st.subheader("Model Insights")

    st.write(
        "Review the saved model's available metadata "
        "and feature importance."
    )

    st.metric(
        "Model Type",
        type(model).__name__
    )

    st.write("Features expected by the saved model:")

    st.code("\n".join(features))

    estimator = model

    if hasattr(model, "named_steps") and model.named_steps:
        estimator = list(model.named_steps.values())[-1]

    if hasattr(estimator, "feature_importances_"):

        importance = pd.DataFrame({
            "Feature": features,
            "Importance": estimator.feature_importances_,
        }).sort_values(
            "Importance",
            ascending=False
        )

        st.markdown("### Feature Importance")

        st.bar_chart(
            importance.set_index("Feature")
        )

        st.dataframe(
            importance,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "Feature importance is not available "
            "for this saved model type."
        )

    if TEST_PREDICTIONS_PATH.exists():

        st.markdown("### Saved Test Predictions")

        try:
            test_df = pd.read_csv(
                TEST_PREDICTIONS_PATH
            )

            st.dataframe(
                test_df.head(20),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "This shows the saved test prediction file. "
                "Metrics are not calculated unless the file contains "
                "identifiable actual and predicted label columns."
            )

        except Exception as error:
            st.warning(
                f"Could not read the test prediction file: {error}"
            )

    else:
        st.caption(
            "No saved test prediction file was found in outputs/."
        )


# ----------------------- Footer -----------------------

st.divider()

st.caption(
    "Smart Irrigation AI | Machine Learning-Based Decision Support. "
    "Predictions depend on the training data and should be validated "
    "before real-world use."
)
