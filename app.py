import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Boston House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #666666;
        margin-bottom: 25px;
    }

    .prediction-box {
        padding: 25px;
        border-radius: 12px;
        border: 1px solid #dddddd;
        text-align: center;
        margin-top: 20px;
        margin-bottom: 20px;
    }

    .prediction-value {
        font-size: 38px;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD TRAINED MODEL AND SCALER
# ============================================================

@st.cache_resource
def load_model():

    model = joblib.load("model.joblib")
    scaler = joblib.load("scaler.joblib")

    return model, scaler


try:

    model, scaler = load_model()

except Exception as e:

    st.error("❌ Unable to load the trained model.")

    st.info(
        "Make sure model.joblib and scaler.joblib "
        "are in the same folder as app.py."
    )

    st.stop()


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🏠 Boston House Price Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Multiple Linear Regression • Machine Learning • Streamlit'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# ABOUT PROJECT
# ============================================================

with st.expander("ℹ️ About this project"):

    st.write(
        """
        This application predicts Boston house prices using a
        trained Multiple Linear Regression model.

        The model uses 13 input features:

        CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS,
        RAD, TAX, PTRATIO, B and LSTAT.

        The input data is standardized using the saved
        StandardScaler before making the prediction.
        """
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🏡 House Information")

st.sidebar.write(
    "Enter the property details below."
)

st.sidebar.divider()


# ============================================================
# INPUT FEATURES
# ============================================================

CRIM = st.sidebar.number_input(
    "CRIM — Crime Rate",
    min_value=0.0,
    value=0.01,
    step=0.01,
    format="%.2f"
)

ZN = st.sidebar.number_input(
    "ZN — Residential Land %",
    min_value=0.0,
    value=18.0,
    step=1.0
)

INDUS = st.sidebar.number_input(
    "INDUS — Non-Retail Business %",
    min_value=0.0,
    value=2.31,
    step=0.1
)

CHAS = st.sidebar.selectbox(
    "CHAS — Charles River",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

NOX = st.sidebar.number_input(
    "NOX — Nitric Oxide",
    min_value=0.0,
    value=0.538,
    step=0.001,
    format="%.3f"
)

RM = st.sidebar.number_input(
    "RM — Average Number of Rooms",
    min_value=0.0,
    value=6.575,
    step=0.01,
    format="%.3f"
)

AGE = st.sidebar.number_input(
    "AGE — Old Buildings %",
    min_value=0.0,
    value=65.2,
    step=1.0
)

DIS = st.sidebar.number_input(
    "DIS — Distance to Employment Centres",
    min_value=0.0,
    value=4.09,
    step=0.01
)

RAD = st.sidebar.number_input(
    "RAD — Highway Accessibility",
    min_value=0.0,
    value=1.0,
    step=1.0
)

TAX = st.sidebar.number_input(
    "TAX — Property Tax",
    min_value=0.0,
    value=296.0,
    step=1.0
)

PTRATIO = st.sidebar.number_input(
    "PTRATIO — Pupil Teacher Ratio",
    min_value=0.0,
    value=15.3,
    step=0.1
)

B = st.sidebar.number_input(
    "B — Population Statistic",
    min_value=0.0,
    value=396.90,
    step=0.1
)

LSTAT = st.sidebar.number_input(
    "LSTAT — Lower Status Population %",
    min_value=0.0,
    value=4.98,
    step=0.1
)


# ============================================================
# CREATE INPUT DATAFRAME
# ============================================================

input_data = pd.DataFrame({

    "CRIM": [CRIM],
    "ZN": [ZN],
    "INDUS": [INDUS],
    "CHAS": [CHAS],
    "NOX": [NOX],
    "RM": [RM],
    "AGE": [AGE],
    "DIS": [DIS],
    "RAD": [RAD],
    "TAX": [TAX],
    "PTRATIO": [PTRATIO],
    "B": [B],
    "LSTAT": [LSTAT]

})


# ============================================================
# INPUT DATA
# ============================================================

st.subheader("📋 Property Information")

st.dataframe(
    input_data,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# PREDICTION BUTTON
# ============================================================

predict_button = st.button(
    "🔮 Predict House Price",
    type="primary",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    try:

        # Scale input using saved scaler
        input_scaled = scaler.transform(input_data)

        # Make prediction
        prediction = model.predict(input_scaled)

        predicted_price = float(prediction[0])


        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        st.divider()

        st.subheader("🎯 Prediction Result")

        st.markdown(
            f"""
            <div class="prediction-box">

                <div>
                    Estimated House Price
                </div>

                <div class="prediction-value">
                    ${predicted_price:.2f}K
                </div>

                <div>
                    Predicted MEDV value
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )


        # ----------------------------------------------------
        # INFORMATION CARDS
        # ----------------------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Model",
                "Multiple Linear Regression"
            )

        with col2:

            st.metric(
                "Features",
                "13"
            )

        with col3:

            st.metric(
                "Target",
                "MEDV"
            )


    except Exception as e:

        st.error(
            f"❌ Prediction failed: {e}"
        )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.divider()

st.subheader("📊 Model Performance")

st.write(
    "The following results are calculated on the test set "
    "using the same 70/30 split and random state used during "
    "model training."
)


try:

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    df = pd.read_csv(
        "bostonhousePrice - bostonhousePrice.csv"
    )


    # --------------------------------------------------------
    # FEATURES AND TARGET
    # --------------------------------------------------------

    X = df.drop(
        "MEDV",
        axis=1
    )

    y = df["MEDV"]


    # --------------------------------------------------------
    # TRAIN / TEST SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=20
    )


    # --------------------------------------------------------
    # SCALE TEST DATA
    # --------------------------------------------------------

    X_test_scaled = scaler.transform(X_test)


    # --------------------------------------------------------
    # PREDICT TEST DATA
    # --------------------------------------------------------

    y_pred = model.predict(
        X_test_scaled
    )


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    r2 = r2_score(
        y_test,
        y_pred
    )

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    rmse = mean_squared_error(
        y_test,
        y_pred
    ) ** 0.5


    # --------------------------------------------------------
    # METRIC CARDS
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "R² Score",
            f"{r2:.3f}"
        )

    with col2:

        st.metric(
            "MAE",
            f"{mae:.2f}"
        )

    with col3:

        st.metric(
            "RMSE",
            f"{rmse:.2f}"
        )


    # ========================================================
    # CLEAN ACTUAL VS PREDICTED GRAPH
    # ========================================================

    st.subheader(
        "Actual vs Predicted House Prices"
    )

    st.write(
        "Each point represents a house from the unseen test set. "
        "Points closer to the red dashed line indicate more accurate predictions."
    )


    # Create figure
    fig, ax = plt.subplots(
        figsize=(9, 6)
    )


    # Scatter plot
    ax.scatter(
        y_test,
        y_pred,
        alpha=0.55,
        s=45
    )


    # --------------------------------------------------------
    # PERFECT PREDICTION LINE
    # --------------------------------------------------------

    minimum = min(
        y_test.min(),
        y_pred.min()
    )

    maximum = max(
        y_test.max(),
        y_pred.max()
    )


    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        color="red",
        linestyle="--",
        linewidth=2,
        label="Perfect Prediction"
    )


    # --------------------------------------------------------
    # GRAPH LABELS
    # --------------------------------------------------------

    ax.set_xlabel(
        "Actual House Price (MEDV)"
    )

    ax.set_ylabel(
        "Predicted House Price (MEDV)"
    )

    ax.set_title(
        "Actual vs Predicted House Prices"
    )


    # --------------------------------------------------------
    # GRAPH CLEANUP
    # --------------------------------------------------------

    ax.legend()

    ax.grid(
        alpha=0.2
    )

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)


    # Display graph
    st.pyplot(
        fig,
        use_container_width=True
    )


    st.caption(
        "Red dashed line = perfect prediction."
    )


except Exception as e:

    st.error(
        f"❌ Unable to generate model performance graph: {e}"
    )


# ============================================================
# REGRESSION COEFFICIENTS
# ============================================================

st.divider()

st.subheader("📈 Regression Coefficients")

st.write(
    "The coefficients show how each standardized feature "
    "influences the model prediction."
)


try:

    coefficients = pd.DataFrame({

        "Feature": X.columns,

        "Coefficient": model.coef_

    })


    coefficients = coefficients.sort_values(
        by="Coefficient",
        ascending=False
    )


    # --------------------------------------------------------
    # TABLE
    # --------------------------------------------------------

    st.dataframe(
        coefficients,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------------
    # COEFFICIENT GRAPH
    # --------------------------------------------------------

    fig2, ax2 = plt.subplots(
        figsize=(9, 6)
    )


    ax2.barh(
        coefficients["Feature"],
        coefficients["Coefficient"]
    )


    ax2.set_xlabel(
        "Regression Coefficient"
    )

    ax2.set_ylabel(
        "Feature"
    )

    ax2.set_title(
        "Feature Coefficients"
    )

    ax2.grid(
        axis="x",
        alpha=0.2
    )

    ax2.spines["top"].set_visible(False)

    ax2.spines["right"].set_visible(False)


    st.pyplot(
        fig2,
        use_container_width=True
    )


except Exception as e:

    st.warning(
        f"Coefficient analysis unavailable: {e}"
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align: center;">

    <b>Boston House Price Prediction</b><br>

    Multiple Linear Regression • Scikit-learn • Streamlit

    </div>
    """,
    unsafe_allow_html=True
)