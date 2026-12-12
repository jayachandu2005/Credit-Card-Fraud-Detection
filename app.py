
import os
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from google import genai
from src.pipeline.predict_pipeline import PredictionPipeline


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="CreditGuard AI",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"

GEMINI_MODEL = "gemini-3.5-flash-lite"

CV_RESULTS = {
    "Logistic Regression": 0.9825,
    "Random Forest": 0.9525,
    "XGBoost": 0.9797
}

FINAL_METRICS = {
    "ROC-AUC": 0.9721,
    "PR-AUC": 0.7190,
    "Precision": 0.0610,
    "Recall": 0.9184,
    "F1-score": 0.1144
}

CONFUSION_MATRIX = [
    [55478, 1386],
    [8, 90]
]


# ==========================================================
# 2. CUSTOM DARK NAVY + CYAN DESIGN
# ==========================================================

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp {
    background:
      radial-gradient(circle at 8% 3%, rgba(34,211,238,.13), transparent 27%),
      radial-gradient(circle at 92% 10%, rgba(168,85,247,.15), transparent 25%),
      linear-gradient(135deg, #070D1B 0%, #0B1730 48%, #10152D 100%);
    color: #ECF4FF;
}
[data-testid="stHeader"] { background: rgba(7,13,27,.35); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101A35 0%, #11152B 100%);
    border-right: 1px solid rgba(99,130,190,.24);
}
[data-testid="stSidebar"] .stRadio label { color:#DCE8FF !important; font-weight:600; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 { letter-spacing:.4px; }
h1,h2,h3 { color:#F3F7FF !important; letter-spacing:-.35px; }
p,label { color:#C6D4EA; }
.dashboard-subtitle { color:#9FB2D2; font-size:15px; margin-top:-8px; }
.hero {
    position:relative; overflow:hidden;
    background:linear-gradient(112deg, rgba(17,49,91,.98), rgba(35,35,91,.96) 58%, rgba(19,83,111,.96));
    border:1px solid rgba(75,215,255,.48); border-radius:22px;
    padding:30px 32px; margin:14px 0 26px 0;
    box-shadow:0 14px 45px rgba(0,0,0,.26), inset 0 1px 0 rgba(255,255,255,.09);
}
.hero:after { content:""; position:absolute; width:260px; height:260px; right:-70px; top:-130px; border-radius:50%; background:rgba(34,211,238,.16); filter:blur(4px); }
.hero-title { font-size:30px; font-weight:800; color:#75F0FF; margin-bottom:9px; text-shadow:0 0 24px rgba(34,211,238,.2); }
.hero-text { color:#E0EAFE; font-size:15px; max-width:850px; line-height:1.7; }
.hero-tags { color:#9FEAFF; font-size:12px; font-weight:800; letter-spacing:1.25px; margin-top:17px; }
div[data-testid="stMetric"] {
    background:linear-gradient(145deg, rgba(24,45,82,.96), rgba(18,29,57,.98));
    border:1px solid rgba(105,145,210,.34); border-radius:17px;
    padding:19px 20px; min-height:112px;
    box-shadow:0 9px 26px rgba(0,0,0,.2), inset 0 1px 0 rgba(255,255,255,.05);
    transition:transform .2s ease, box-shadow .2s ease;
}
div[data-testid="stMetric"]:hover { transform:translateY(-3px); box-shadow:0 14px 32px rgba(0,0,0,.3), 0 0 20px rgba(34,211,238,.10); }
div[data-testid="stHorizontalBlock"] div[data-testid="stMetric"]:nth-child(1) { border-top:3px solid #22D3EE; }
div[data-testid="stHorizontalBlock"] div[data-testid="stMetric"]:nth-child(2) { border-top:3px solid #8B7CFF; }
div[data-testid="stHorizontalBlock"] div[data-testid="stMetric"]:nth-child(3) { border-top:3px solid #FB7185; }
div[data-testid="stHorizontalBlock"] div[data-testid="stMetric"]:nth-child(4) { border-top:3px solid #FBBF24; }
div[data-testid="stMetricLabel"] { color:#AFC3E3 !important; font-weight:600; }
div[data-testid="stMetricValue"] { color:#F3F8FF !important; font-size:29px !important; font-weight:800 !important; }
.panel,.ai-panel {
    background:linear-gradient(145deg, rgba(22,42,77,.96), rgba(20,26,55,.98));
    border:1px solid rgba(111,139,220,.36); border-radius:18px; padding:22px;
    box-shadow:0 10px 28px rgba(0,0,0,.20);
}
.ai-panel { background:linear-gradient(115deg,rgba(18,54,88,.98),rgba(54,34,92,.96)); border:1px solid rgba(74,220,255,.48); box-shadow:0 10px 30px rgba(24,108,174,.13); }
.small-muted { color:#9FB2D2; font-size:13px; }
div.stButton > button, div.stFormSubmitButton > button {
    background:linear-gradient(105deg,#0891B2,#6366F1 72%,#8B5CF6); color:#fff;
    border:1px solid rgba(144,220,255,.55); border-radius:11px;
    font-weight:700; min-height:42px; box-shadow:0 6px 18px rgba(35,125,220,.2);
    transition:all .2s ease;
}
div.stButton > button:hover, div.stFormSubmitButton > button:hover {
    background:linear-gradient(105deg,#06B6D4,#6366F1 72%,#A855F7); color:#fff;
    border-color:#9CEEFF; transform:translateY(-2px); box-shadow:0 9px 23px rgba(57,190,255,.25);
}
div[data-testid="stForm"] { background:rgba(17,31,59,.86); border:1px solid rgba(108,143,207,.32); border-radius:18px; padding:22px; }
[data-testid="stChatMessage"] { background:linear-gradient(145deg,rgba(24,43,78,.95),rgba(26,29,61,.95)); border:1px solid rgba(104,139,205,.3); border-radius:14px; }
[data-testid="stDataFrame"] { border:1px solid rgba(108,143,207,.35); border-radius:13px; overflow:hidden; }
[data-testid="stSelectbox"], [data-testid="stNumberInput"], [data-testid="stSlider"] { color:#EAF2FF; }
.stProgress > div > div > div > div { background:linear-gradient(90deg,#22D3EE,#6366F1,#F472B6); }
hr { border-color:rgba(116,147,198,.25); }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. SESSION STATE
# ==========================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "ai_messages" not in st.session_state:
    st.session_state.ai_messages = []

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None


# ==========================================================
# 4. DATA LOADING
# ==========================================================

@st.cache_data
def load_dataset():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


df = load_dataset()


# ==========================================================
# 5. HELPER FUNCTIONS
# ==========================================================

def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("GEMINI_API_KEY", "")


def get_dataset_stats():
    if df is None or "Class" not in df.columns:
        return None

    total = len(df)
    fraud = int(df["Class"].sum())
    genuine = total - fraud

    return {
        "total": total,
        "genuine": genuine,
        "fraud": fraud,
        "fraud_rate": (fraud / total * 100) if total else 0
    }


def page_heading(title, subtitle):
    st.title(title)
    st.markdown(
        f'<p class="dashboard-subtitle">{subtitle}</p>',
        unsafe_allow_html=True
    )


def chart_theme():
    plt.rcParams.update({
        "figure.facecolor": "#10243B",
        "axes.facecolor": "#10243B",
        "axes.edgecolor": "#52718B",
        "axes.labelcolor": "#D4E2F0",
        "xtick.color": "#D4E2F0",
        "ytick.color": "#D4E2F0",
        "text.color": "#E5EDF7",
        "grid.color": "#30465E"
    })


def create_ai_prompt():
    stats = get_dataset_stats()

    dataset_context = (
        f"Dataset statistics: {stats}"
        if stats else "Dataset statistics are unavailable."
    )

    recent_prediction = st.session_state.last_prediction

    prediction_context = (
        f"Last prediction: {recent_prediction}"
        if recent_prediction else "No prediction has been made in this session."
    )

    return f"""
You are CreditGuard AI, an assistant inside a Credit Card Fraud
Detection academic machine learning project.

Explain answers in clear, beginner-friendly English.

PROJECT INFORMATION:
- Dataset: Credit Card Fraud Detection.
- Features: Time, V1 to V28, Amount.
- Target: Class.
- V1 to V28 are PCA-transformed features.
- Unit 5 selected model: Tuned Logistic Regression.
- Best parameter: C = 1.
- Best CV ROC-AUC: 0.9825.
- Final test ROC-AUC: 0.9721.
- Final test PR-AUC: 0.7190.
- Precision: 0.0610.
- Recall: 0.9184.
- F1-score: 0.1144.
- Confusion matrix:
  TN = 55478
  FP = 1386
  FN = 8
  TP = 90.

{dataset_context}

{prediction_context}

RULES:
1. Answer questions about the project, machine learning and fraud detection.
2. Explain metrics with simple examples when useful.
3. Never invent model results or transaction data.
4. Do not claim access to real bank transactions.
5. Never claim an estimated fraud probability proves fraud.
6. The trained ML model makes predictions. You only explain them.
7. Keep answers clear and useful for a student presentation.
"""


# ==========================================================
# 6. SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#38DDF4;'>💳 CreditGuard AI</h2>",
        unsafe_allow_html=True
    )

    st.caption("Credit Card Fraud Detection")
    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Overview",
            "Fraud Prediction",
            "Model Performance",
            "Data Insights"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### ✨ Project Technology")
    st.caption("Python · Streamlit · Scikit-learn")
    st.caption("Pandas · Matplotlib · Gemini AI")

    st.divider()

    st.caption("Machine Learning Project")
    st.caption("Unit 1 – Unit 5")


# ==========================================================
# 7. OVERVIEW DASHBOARD
# ==========================================================

if page == "Overview":

    page_heading(
        "CreditGuard AI",
        "Intelligent Credit Card Fraud Detection System"
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-title">Welcome to CreditGuard AI</div>
        <div class="hero-text">
            An intelligent machine learning platform to detect
            fraudulent transactions, analyze transaction patterns
            and get AI-powered insights.
        </div>
        <div class="hero-tags">
            MACHINE LEARNING &nbsp; | &nbsp;
            FRAUD ANALYTICS &nbsp; | &nbsp;
            GEMINI AI ASSISTANT
        </div>
    </div>
    """, unsafe_allow_html=True)

    stats = get_dataset_stats()

    st.subheader("Dashboard Overview")

    if stats:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Total Transactions",
            f"{stats['total']:,}"
        )

        c2.metric(
            "Genuine Transactions",
            f"{stats['genuine']:,}"
        )

        c3.metric(
            "Fraud Transactions",
            f"{stats['fraud']:,}"
        )

        c4.metric(
            "Fraud Rate",
            f"{stats['fraud_rate']:.3f}%"
        )

    else:
        st.warning(
            "Dataset not found. Please check data/creditcard.csv."
        )

    st.divider()

    left, right = st.columns([1, 1.5])

    with left:

        st.subheader("Transaction Distribution")

        if stats:

            fig, ax = plt.subplots(figsize=(5, 4))
            chart_theme()

            ax.pie(
                [stats["genuine"], stats["fraud"]],
                labels=["Genuine", "Fraud"],
                colors=["#22D3EE", "#FB7185"],
                startangle=90,
                autopct="%1.2f%%",
                pctdistance=0.78,
                wedgeprops={"width": 0.38, "edgecolor": "#101A35", "linewidth": 2},
                textprops={"color": "#EAF4FF", "weight": "bold"}
            )
            ax.text(0, 0, f"{stats['total']:,}\nTOTAL", ha="center", va="center", color="#F3F7FF", fontsize=12, fontweight="bold")

            ax.set_title(
                "Genuine vs Fraud",
                color="#EAF4FF"
            )

            st.pyplot(fig)
            plt.close(fig)

    with right:

        st.subheader("Model Performance (Unit 5)")

        fig, ax = plt.subplots(figsize=(7, 4))
        chart_theme()

        names = list(CV_RESULTS.keys())
        values = list(CV_RESULTS.values())

        bars = ax.bar(
            names,
            values,
            color=["#22D3EE", "#A78BFA", "#F472B6"]
        )

        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Mean ROC-AUC")
        ax.grid(axis="y", alpha=0.2)

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.025,
                f"{value:.4f}",
                ha="center"
            )

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("""
        <div class="panel">
            <span style="color:#F9C74F;">🏆 BEST MODEL</span>
            <h3>Logistic Regression</h3>
            <span class="small-muted">Final Test ROC-AUC</span>
            <h2 style="color:#22D3EE;">0.9721</h2>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # AI ASSISTANT ON THE MAIN DASHBOARD

    st.markdown("""
    <div class="ai-panel">
        <h2 style="color:#39DDF3;">✨ Ask CreditGuard AI</h2>
        <p>
            Get instant answers about fraud detection,
            predictions and model performance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    api_key = get_api_key()

    if not api_key:

        st.warning(
            "Gemini API key is not configured. "
            "Add GEMINI_API_KEY to .streamlit/secrets.toml."
        )

    # Display previous conversation

    for message in st.session_state.ai_messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Suggested questions

    st.caption("TRY ASKING")

    suggestions = [
        "Why is precision low?",
        "Explain ROC-AUC",
        "How does this model work?"
    ]

    suggestion_cols = st.columns(3)

    selected_question = None

    for col, suggestion in zip(suggestion_cols, suggestions):

        with col:
            if st.button(suggestion, use_container_width=True):
                selected_question = suggestion

    user_question = st.chat_input(
        "Ask CreditGuard AI about your project..."
    )

    question = selected_question or user_question

    if question:

        if not api_key:
            st.error(
                "Configure your Gemini API key before using AI."
            )

        else:

            st.session_state.ai_messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            conversation = create_ai_prompt()

            for message in st.session_state.ai_messages[-10:]:
                conversation += (
                    f"\n{message['role'].upper()}: "
                    f"{message['content']}"
                )

            try:

                with st.chat_message("assistant"):

                    with st.spinner("CreditGuard AI is thinking..."):

                        client = genai.Client(api_key=api_key)

                        interaction = client.interactions.create(
                            model=GEMINI_MODEL,
                            input=conversation
                        )

                        answer = interaction.output_text

                        if not answer:
                            answer = "I couldn't generate a response. Please try again."

                        st.markdown(answer)

                st.session_state.ai_messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:

                st.error(
                    f"Gemini request failed: {e}"
                )

    if st.session_state.ai_messages:

        if st.button("🗑 Clear AI Conversation"):
            st.session_state.ai_messages = []
            st.rerun()

    st.divider()

    # RECENT ACTIVITY

    st.subheader("Recent Prediction Activity")

    if st.session_state.prediction_history:

        for item in reversed(
            st.session_state.prediction_history[-5:]
        ):

            col1, col2 = st.columns([3, 1])

            with col1:

                if item["prediction"] == 1:
                    st.error(
                        f"⚠️ Fraud prediction | "
                        f"Amount: {item['amount']:.2f}"
                    )
                else:
                    st.success(
                        f"✅ Genuine prediction | "
                        f"Amount: {item['amount']:.2f}"
                    )

            with col2:
                st.caption(item["time"])

    else:

        st.info(
            "No predictions yet. Visit Fraud Prediction "
            "to analyze your first transaction."
        )



# ==========================================================
# 8. FRAUD PREDICTION - THREE MODES
# ==========================================================

elif page == "Fraud Prediction":

    page_heading(
        "Fraud Prediction",
        "Analyze individual or multiple transactions using your trained ML model."
    )

    st.markdown("""
    <div class="panel">
        <h3 style="color:#38DDF4;">Choose Prediction Mode</h3>
        <p class="small-muted">
            Enter transaction details, upload a CSV file, or try a real
            transaction from the dataset.
        </p>
    </div>
    """, unsafe_allow_html=True)

    mode = st.radio(
        "Prediction Mode",
        [
            "Manual Prediction",
            "Upload CSV",
            "Try Sample Transaction"
        ],
        horizontal=True
    )

    required_features = [
        "Time",
        *[f"V{i}" for i in range(1, 29)],
        "Amount"
    ]

    def run_prediction(input_df):
        """Run the trained model on transaction features."""
        prediction_pipeline = PredictionPipeline()
        return prediction_pipeline.predict(input_df[required_features])

    def save_prediction(prediction, probability, amount):
        st.session_state.last_prediction = {
            "prediction": int(prediction),
            "probability": float(probability),
            "amount": float(amount)
        }

        st.session_state.prediction_history.append({
            "prediction": int(prediction),
            "probability": float(probability),
            "amount": float(amount),
            "time": datetime.now().strftime("%d %b %Y, %I:%M %p")
        })

    def show_prediction(prediction, probability):
        if int(prediction) == 1:
            st.error("⚠️ Fraudulent Transaction Detected")
        else:
            st.success("✅ Genuine Transaction")

        st.metric(
            "Fraud Probability",
            f"{float(probability) * 100:.2f}%"
        )

        st.progress(
            max(0.0, min(1.0, float(probability)))
        )

        st.caption(
            "This is a model-estimated probability, not proof that a "
            "transaction is actually fraudulent."
        )

    # ------------------------------------------------------
    # MODE 1: MANUAL PREDICTION
    # ------------------------------------------------------

    if mode == "Manual Prediction":

        st.info(
            "Enter Time, Amount and the 28 PCA features manually. "
            "This mode is mainly for testing."
        )

        with st.form("transaction_form"):

            st.subheader("Basic Transaction Information")

            col1, col2 = st.columns(2)

            with col1:
                time_value = st.number_input(
                    "Transaction Time",
                    min_value=0.0,
                    value=0.0
                )

            with col2:
                amount = st.number_input(
                    "Transaction Amount",
                    min_value=0.0,
                    value=0.0
                )

            st.divider()
            st.subheader("PCA Features")

            st.caption(
                "V1 to V28 are transformed features. "
                "Their values are normally obtained from transaction data."
            )

            features = {}

            for start in range(1, 29, 4):
                columns = st.columns(4)

                for index, col in enumerate(columns):
                    feature_number = start + index

                    with col:
                        features[f"V{feature_number}"] = st.number_input(
                            f"V{feature_number}",
                            value=0.0,
                            format="%.6f",
                            key=f"feature_{feature_number}"
                        )

            submitted = st.form_submit_button(
                "🔍 Analyze Transaction",
                use_container_width=True
            )

        if submitted:

            input_data = {
                "Time": time_value,
                **features,
                "Amount": amount
            }

            input_df = pd.DataFrame([input_data])

            try:
                result = run_prediction(input_df)

                prediction = int(result["Prediction"].iloc[0])
                probability = float(
                    result["Fraud_Probability"].iloc[0]
                )

                save_prediction(prediction, probability, amount)

                st.divider()
                st.subheader("Prediction Result")
                show_prediction(prediction, probability)

            except Exception as e:
                st.error(f"Prediction failed: {e}")

    # ------------------------------------------------------
    # MODE 2: CSV UPLOAD
    # ------------------------------------------------------

    elif mode == "Upload CSV":

        st.subheader("Upload Transaction Dataset")

        st.markdown("""
        Upload a CSV containing these 30 input columns:

        `Time`, `V1` to `V28`, `Amount`.

        An optional `Class` column can be included to compare
        predictions with known actual labels.
        """)

        uploaded_file = st.file_uploader(
            "Choose transaction CSV",
            type=["csv"],
            key="fraud_csv_upload"
        )

        if uploaded_file is not None:

            try:
                uploaded_df = pd.read_csv(uploaded_file)

                st.write("Uploaded data preview")
                st.dataframe(
                    uploaded_df.head(5),
                    use_container_width=True
                )

                missing_columns = [
                    col for col in required_features
                    if col not in uploaded_df.columns
                ]

                if missing_columns:
                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing_columns)
                    )

                elif uploaded_df.empty:
                    st.warning("The uploaded CSV contains no transactions.")

                elif st.button(
                    "🔍 Predict All Transactions",
                    use_container_width=True
                ):

                    model_input = uploaded_df[required_features].copy()

                    for column in required_features:
                        model_input[column] = pd.to_numeric(
                            model_input[column],
                            errors="coerce"
                        )

                    if model_input.isnull().any().any():
                        st.error(
                            "CSV contains missing or non-numeric feature values. "
                            "Please clean the file and upload it again."
                        )

                    else:
                        result = run_prediction(model_input)

                        output_df = uploaded_df.copy()

                        output_df["Predicted_Class"] = (
                            result["Prediction"].values
                        )

                        output_df["Fraud_Probability"] = (
                            result["Fraud_Probability"].values
                        )

                        st.session_state.csv_prediction_result = output_df

                        for _, row in output_df.iterrows():
                            save_prediction(
                                int(row["Predicted_Class"]),
                                float(row["Fraud_Probability"]),
                                float(row["Amount"])
                            )

                if "csv_prediction_result" in st.session_state:

                    output_df = st.session_state.csv_prediction_result

                    st.divider()
                    st.subheader("CSV Prediction Results")

                    fraud_count = int(
                        (output_df["Predicted_Class"] == 1).sum()
                    )

                    genuine_count = int(
                        (output_df["Predicted_Class"] == 0).sum()
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Total Analyzed", len(output_df))
                    c2.metric("Predicted Fraud", fraud_count)
                    c3.metric("Predicted Genuine", genuine_count)

                    st.dataframe(
                        output_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_data = output_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Prediction Results",
                        data=csv_data,
                        file_name="creditguard_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                    if "Class" in output_df.columns:

                        st.caption(
                            "Actual Class: 0 = Genuine, 1 = Fraud. "
                            "This comparison uses the labels supplied in the CSV."
                        )

                        correct = (
                            output_df["Predicted_Class"] ==
                            output_df["Class"]
                        ).sum()

                        st.metric(
                            "Predictions Matching Actual Labels",
                            f"{correct} / {len(output_df)}"
                        )

            except Exception as e:
                st.error(f"Could not process CSV: {e}")

    # ------------------------------------------------------
    # MODE 3: SAMPLE TRANSACTION FROM DATASET
    # ------------------------------------------------------

    elif mode == "Try Sample Transaction":

        st.subheader("Try a Real Dataset Transaction")

        st.info(
            "We will select a transaction from your original dataset. "
            "The model receives only its 30 input features. "
            "The actual Class label is kept separate for comparison."
        )

        if df is None:
            st.error(
                "Dataset not found. Please check data/creditcard.csv."
            )

        else:

            if "sample_transaction" not in st.session_state:
                st.session_state.sample_transaction = None

            col1, col2 = st.columns(2)

            with col1:
                if st.button(
                    "🎲 Load Sample Transaction",
                    use_container_width=True
                ):
                    sample = df.sample(
                        n=1,
                        random_state=None
                    ).iloc[0]

                    st.session_state.sample_transaction = sample.to_dict()

            with col2:
                if st.button(
                    "🔄 Load Another Sample",
                    use_container_width=True
                ):
                    sample = df.sample(
                        n=1,
                        random_state=None
                    ).iloc[0]

                    st.session_state.sample_transaction = sample.to_dict()

            sample_data = st.session_state.sample_transaction

            if sample_data is not None:

                sample_input = pd.DataFrame([
                    {
                        feature: sample_data[feature]
                        for feature in required_features
                    }
                ])

                actual_class = int(sample_data["Class"])

                st.markdown("### Selected Transaction")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Transaction Amount",
                    f"{float(sample_data['Amount']):.2f}"
                )

                c2.metric(
                    "Transaction Time",
                    f"{float(sample_data['Time']):.0f}"
                )

                c3.metric(
                    "PCA Features",
                    "28"
                )

                with st.expander("View all 28 PCA feature values"):
                    st.dataframe(
                        sample_input,
                        use_container_width=True,
                        hide_index=True
                    )

                if st.button(
                    "🔍 Predict This Sample",
                    use_container_width=True
                ):

                    try:
                        result = run_prediction(sample_input)

                        prediction = int(
                            result["Prediction"].iloc[0]
                        )

                        probability = float(
                            result["Fraud_Probability"].iloc[0]
                        )

                        save_prediction(
                            prediction,
                            probability,
                            float(sample_data["Amount"])
                        )

                        st.session_state.sample_result = {
                            "prediction": prediction,
                            "probability": probability,
                            "actual_class": actual_class
                        }

                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

                if "sample_result" in st.session_state:

                    sample_result = st.session_state.sample_result

                    st.divider()
                    st.subheader("Model Prediction")

                    show_prediction(
                        sample_result["prediction"],
                        sample_result["probability"]
                    )

                    st.subheader("Actual Dataset Result")

                    if sample_result["actual_class"] == 1:
                        st.error(
                            "Actual Class: FRAUD (1)"
                        )
                    else:
                        st.success(
                            "Actual Class: GENUINE (0)"
                        )

                    if (
                        sample_result["prediction"] ==
                        sample_result["actual_class"]
                    ):
                        st.success(
                            "✅ Model prediction matches the actual dataset label."
                        )
                    else:
                        st.warning(
                            "⚠️ Model prediction does not match the actual dataset label."
                        )

                    st.caption(
                        "The actual Class is used only for comparison after "
                        "prediction. It is never given to the model as input."
                    )

    st.divider()

    st.caption(
        "Note: This is an academic demonstration using the trained model "
        "and the available dataset. It is not connected to a live bank."
    )


# ==========================================================
# 9. MODEL PERFORMANCE
# ==========================================================

elif page == "Model Performance":

    page_heading(
        "Model Performance",
        "Evaluate model quality using Unit 5 training and test results."
    )

    st.subheader("Final Test Metrics")

    metric_cols = st.columns(5)

    for col, (name, value) in zip(
        metric_cols,
        FINAL_METRICS.items()
    ):

        col.metric(
            name,
            f"{value:.4f}"
        )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Cross-Validation Comparison")

        fig, ax = plt.subplots(figsize=(6, 4))
        chart_theme()

        ax.bar(
            list(CV_RESULTS.keys()),
            list(CV_RESULTS.values()),
            color=["#22D3EE", "#A78BFA", "#F472B6"]
        )

        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Mean ROC-AUC")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.2)

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.subheader("Confusion Matrix")

        fig, ax = plt.subplots(figsize=(6, 4))
        chart_theme()

        sns.heatmap(
            CONFUSION_MATRIX,
            annot=True,
            fmt=",",
            cmap="magma",
            xticklabels=["Genuine", "Fraud"],
            yticklabels=["Genuine", "Fraud"],
            ax=ax
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    st.subheader("GridSearchCV Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Selected Model", "Logistic Regression")
    col2.metric("Best Parameter", "C = 1")
    col3.metric("Best CV ROC-AUC", "0.9825")

    st.warning(
        "The final model has high recall but low precision. "
        "It detects most fraud cases, but also flags many "
        "genuine transactions as fraud."
    )

    st.caption(
        "Unit 5 final results belong to the tuned Logistic Regression "
        "experiment. The earlier Random Forest experiment was separate."
    )


# ==========================================================
# 10. DATA INSIGHTS
# ==========================================================

elif page == "Data Insights":

    page_heading(
        "Data Insights",
        "Explore the dataset and understand transaction patterns."
    )

    if df is None:

        st.error(
            "Dataset not found. Expected file: data/creditcard.csv"
        )

    else:

        st.subheader("Dataset Summary")

        stats = get_dataset_stats()

        c1, c2, c3 = st.columns(3)

        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Features", str(len(df.columns) - 1))
        c3.metric("Fraud Cases", f"{stats['fraud']:,}")

        st.divider()

        st.subheader("Filter Transactions")

        class_filter = st.selectbox(
            "Transaction Type",
            ["All", "Genuine", "Fraud"]
        )

        filtered_df = df.copy()

        if class_filter == "Genuine":
            filtered_df = filtered_df[
                filtered_df["Class"] == 0
            ]

        elif class_filter == "Fraud":
            filtered_df = filtered_df[
                filtered_df["Class"] == 1
            ]

        amount_limit = float(df["Amount"].max())

        amount_range = st.slider(
            "Transaction Amount Range",
            min_value=0.0,
            max_value=max(amount_limit, 1.0),
            value=(0.0, max(amount_limit, 1.0))
        )

        filtered_df = filtered_df[
            filtered_df["Amount"].between(
                amount_range[0],
                amount_range[1]
            )
        ]

        st.caption(
            f"Showing {len(filtered_df):,} matching transactions."
        )

        left, right = st.columns(2)

        with left:

            st.subheader("Transaction Distribution")

            counts = filtered_df["Class"].value_counts()

            fig, ax = plt.subplots(figsize=(6, 4))
            chart_theme()

            ax.bar(
                ["Genuine", "Fraud"],
                [
                    counts.get(0, 0),
                    counts.get(1, 0)
                ],
                color=["#22D3EE", "#FB7185"]
            )

            ax.set_ylabel("Transaction Count")
            ax.grid(axis="y", alpha=0.2)

            st.pyplot(fig)
            plt.close(fig)

        with right:

            st.subheader("Amount Distribution")

            sample = filtered_df.sample(
                min(10000, len(filtered_df)),
                random_state=42
            )

            fig, ax = plt.subplots(figsize=(6, 4))
            chart_theme()

            sns.histplot(
                data=sample,
                x="Amount",
                bins=35,
                color="#22D3EE",
                ax=ax
            )

            ax.set_xlabel("Transaction Amount")
            ax.set_ylabel("Frequency")

            st.pyplot(fig)
            plt.close(fig)

        st.divider()

        st.subheader("Transaction Records")

        st.dataframe(
            filtered_df.head(100),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Showing up to 100 matching records."
        )


# ==========================================================
# 11. FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#829CB5; padding:10px;">
        CreditGuard AI &nbsp; | &nbsp;
        Credit Card Fraud Detection Project &nbsp; | &nbsp;
        Powered by Machine Learning and Gemini AI
    </div>
    """,
    unsafe_allow_html=True
)
