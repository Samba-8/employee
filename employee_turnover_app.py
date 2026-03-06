# ============================================================
#  EMPLOYEE TURNOVER PREDICTION — Full Streamlit Application
#  IdeaSpice Dataset | Final Year Project
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)
from scipy import stats

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Employee Turnover Prediction",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.4rem;
            font-weight: 700;
            color: #1a237e;
            text-align: center;
            margin-bottom: 0.2rem;
        }
        .sub-title {
            font-size: 1rem;
            color: #5c6bc0;
            text-align: center;
            margin-bottom: 2rem;
        }
        .metric-card {
            background: linear-gradient(135deg, #e8eaf6, #c5cae9);
            border-radius: 12px;
            padding: 1rem 1.5rem;
            text-align: center;
            border-left: 5px solid #3949ab;
        }
        .metric-value {
            font-size: 2rem;
            font-weight: 800;
            color: #1a237e;
        }
        .metric-label {
            font-size: 0.85rem;
            color: #3949ab;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .section-header {
            font-size: 1.4rem;
            font-weight: 600;
            color: #283593;
            border-bottom: 2px solid #3949ab;
            padding-bottom: 0.3rem;
            margin-top: 1.5rem;
            margin-bottom: 1rem;
        }
        .predict-box-yes {
            background: #ffebee;
            border: 2px solid #e53935;
            border-radius: 10px;
            padding: 1.2rem;
            text-align: center;
        }
        .predict-box-no {
            background: #e8f5e9;
            border: 2px solid #43a047;
            border-radius: 10px;
            padding: 1.2rem;
            text-align: center;
        }
        .stAlert { border-radius: 10px; }
        div[data-testid="stSidebar"] { background-color: #e8eaf6; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">👥 Employee Turnover Prediction System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">IdeaSpice HR Analytics · Final Year Project · Powered by Ensemble ML</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SIDEBAR — Navigation
# ─────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/group.png", width=60)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "📁 Data Overview",
        "📊 Exploratory Analysis",
        "🔧 Preprocessing & Outliers",
        "🤖 Model Training & Evaluation",
        "🔮 Live Prediction",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** IdeaSpice Employee Turnover")
st.sidebar.markdown("**Models:** Random Forest · Extra Trees · Gradient Boosting")

# ─────────────────────────────────────────────
#  LOAD & CACHE DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_data(uploaded_file):
    """Load CSV from uploaded file or default path."""
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv("ideaspiceemployeeturnoverdatset.csv")
    return df


@st.cache_data
def preprocess(df: pd.DataFrame):
    """
    Full preprocessing pipeline:
      1. Label-encode categorical columns
      2. Drop zero-variance features (Hours, Gender)
      3. Remove outliers via IQR for 5 numeric columns
      4. Reset index
    Returns cleaned DataFrame ready for modelling.
    """
    data = df.copy()

    # --- encode categoricals ---
    le = LabelEncoder()
    cat_cols = ["Gender", "MaritalStatus", "Turnover", "Travelling", "OverTime"]
    for col in cat_cols:
        if col in data.columns:
            data[col] = le.fit_transform(data[col].astype(str))

    # --- drop zero-variance / irrelevant columns ---
    drop_cols = [c for c in ["Hours", "Gender"] if c in data.columns]
    data.drop(columns=drop_cols, inplace=True)

    # keep only numeric columns for modelling
    data = data.select_dtypes(include=[np.number])

    # --- remove outliers from 5 columns ---
    outlier_cols = [
        "MonthlyBilling",
        "TrainingTimesLastYear",
        "YearsAtCompany",
        "YearsSinceLastPromotion",
        "YearsWithCurrentManager",
    ]
    for col in outlier_cols:
        if col not in data.columns:
            continue
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        low = Q1 - 1.5 * IQR
        high = Q3 + 1.5 * IQR
        data = data[(data[col] >= low) & (data[col] <= high)]

    data = data.reset_index(drop=True)
    return data


@st.cache_resource
def train_models(X_train, y_train):
    rf  = RandomForestClassifier(n_estimators=50, random_state=42)
    etc = ExtraTreesClassifier(n_estimators=50, random_state=42)
    gbc = GradientBoostingClassifier(random_state=42)
    rf.fit(X_train, y_train)
    etc.fit(X_train, y_train)
    gbc.fit(X_train, y_train)
    return {"Random Forest": rf, "Extra Trees": etc, "Gradient Boosting": gbc}


# ─────────────────────────────────────────────
#  FILE UPLOAD (sidebar)
# ─────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader("📂 Upload Dataset")
uploaded = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

# ─────────────────────────────────────────────
#  LOAD DATA
# ─────────────────────────────────────────────
try:
    raw_df = load_data(uploaded)
except FileNotFoundError:
    st.error(
        "⚠️ Dataset not found. Please upload **ideaspiceemployeeturnoverdatset.csv** using the sidebar uploader."
    )
    st.stop()

clean_df = preprocess(raw_df)

# Split
if "Turnover" not in clean_df.columns:
    st.error("'Turnover' column missing after preprocessing.")
    st.stop()

X = clean_df.drop(columns=["Turnover"])
y = clean_df["Turnover"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
models = train_models(X_train, y_train)


# ══════════════════════════════════════════════
#  PAGE 1 — DATA OVERVIEW
# ══════════════════════════════════════════════
if page == "📁 Data Overview":
    st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)
    turnover_pct = (raw_df["Turnover"].str.strip().str.lower() == "yes").mean() * 100

    with col1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{raw_df.shape[0]}</div>'
            f'<div class="metric-label">Total Employees</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{raw_df.shape[1]}</div>'
            f'<div class="metric-label">Features</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{raw_df.isnull().sum().sum()}</div>'
            f'<div class="metric-label">Missing Values</div></div>',
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{turnover_pct:.1f}%</div>'
            f'<div class="metric-label">Turnover Rate</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")

    # Raw data table
    st.markdown('<div class="section-header">Raw Data Sample</div>', unsafe_allow_html=True)
    n_rows = st.slider("Rows to display", 5, 50, 10)
    st.dataframe(raw_df.head(n_rows), use_container_width=True)

    # Column info
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header">Data Types</div>', unsafe_allow_html=True)
        dtype_df = pd.DataFrame(
            {"Column": raw_df.dtypes.index, "Dtype": raw_df.dtypes.values}
        ).reset_index(drop=True)
        st.dataframe(dtype_df, use_container_width=True)

    with col_b:
        st.markdown('<div class="section-header">Null Value Count</div>', unsafe_allow_html=True)
        null_df = pd.DataFrame(
            {"Column": raw_df.isnull().sum().index, "Null Count": raw_df.isnull().sum().values}
        ).reset_index(drop=True)
        st.dataframe(null_df, use_container_width=True)

    st.markdown('<div class="section-header">Statistical Summary (Numeric)</div>', unsafe_allow_html=True)
    st.dataframe(raw_df.describe().T.style.background_gradient(cmap="Blues"), use_container_width=True)

    # Target distribution
    st.markdown('<div class="section-header">Target Variable Distribution</div>', unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    turnover_counts = raw_df["Turnover"].value_counts()
    axes[0].pie(
        turnover_counts,
        labels=turnover_counts.index,
        autopct="%1.1f%%",
        colors=["#5c6bc0", "#ef5350"],
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    axes[0].set_title("Turnover Distribution", fontweight="bold")
    sns.countplot(data=raw_df, x="Turnover", palette={"No": "#5c6bc0", "Yes": "#ef5350"}, ax=axes[1])
    axes[1].set_title("Count by Turnover", fontweight="bold")
    axes[1].set_xlabel("")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════
#  PAGE 2 — EXPLORATORY ANALYSIS
# ══════════════════════════════════════════════
elif page == "📊 Exploratory Analysis":
    st.markdown('<div class="section-header">Exploratory Data Analysis</div>', unsafe_allow_html=True)

    # Encode for EDA
    eda_df = raw_df.copy()
    le = LabelEncoder()
    for col in ["Gender", "MaritalStatus", "Turnover", "Travelling", "OverTime"]:
        if col in eda_df.columns:
            eda_df[col] = le.fit_transform(eda_df[col].astype(str))

    # ── Insight 1: Age vs Turnover ──
    st.markdown("#### 1️⃣ Age vs Turnover Rate")
    st.info("💡 Employees in the **40–50 age group** are most likely to opt for turnover.")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    sns.lineplot(data=eda_df, x="Age", y="Turnover", color="#3949ab", linewidth=2, ax=ax)
    ax.set_title("Age vs Turnover", fontweight="bold")
    ax.set_xlabel("Age")
    ax.set_ylabel("Turnover Rate")
    ax.fill_between(eda_df.sort_values("Age")["Age"], 0, eda_df.sort_values("Age")["Turnover"], alpha=0.15, color="#3949ab")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Insight 2: OverTime vs Turnover ──
    st.markdown("#### 2️⃣ OverTime vs Turnover Rate")
    st.info("💡 Turnover rate **increases as overtime increases**.")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.barplot(data=eda_df, x="OverTime", y="Turnover", palette="rocket", ax=ax)
    ax.set_title("OverTime vs Turnover", fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Overtime", "Overtime"])
    ax.set_ylabel("Avg Turnover Rate")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Insight 3: Salary Hike vs Turnover ──
    st.markdown("#### 3️⃣ Percent Salary Hike vs Turnover Rate")
    st.info("💡 Max turnover at **16–18% hike**; minimum turnover at **24% hike**.")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    sns.lineplot(data=eda_df, x="PercentSalaryHike", y="Turnover", color="#e53935", linewidth=2, ax=ax)
    ax.set_title("Percent Salary Hike vs Turnover", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Insight 4: YearsAtCompany vs Turnover ──
    st.markdown("#### 4️⃣ Years at Company vs Turnover Rate")
    st.info("💡 Employees with **30–33 years** are most likely to leave; those at **24–30 years** are not.")
    le2 = LabelEncoder()
    eda_df["YearsAtCompany_enc"] = le2.fit_transform(eda_df["YearsAtCompany"].astype(str))
    fig, ax = plt.subplots(figsize=(10, 3.5))
    sns.lineplot(data=eda_df, x="YearsAtCompany", y="Turnover", color="#43a047", linewidth=2, ax=ax)
    ax.set_title("Years at Company vs Turnover", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Interactive feature selector ──
    st.markdown("#### 🔍 Interactive Feature Explorer")
    col1, col2 = st.columns(2)
    numeric_cols = eda_df.select_dtypes(include=np.number).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != "Turnover"]
    with col1:
        feat = st.selectbox("Select feature to plot against Turnover", numeric_cols)
    with col2:
        chart_type = st.selectbox("Chart type", ["Line Plot", "Bar Plot", "Box Plot", "Scatter Plot"])

    fig, ax = plt.subplots(figsize=(10, 4))
    if chart_type == "Line Plot":
        sns.lineplot(data=eda_df, x=feat, y="Turnover", color="#5c6bc0", ax=ax)
    elif chart_type == "Bar Plot":
        sns.barplot(data=eda_df, x=feat, y="Turnover", color="#5c6bc0", ax=ax)
    elif chart_type == "Box Plot":
        sns.boxplot(data=eda_df, x="Turnover", y=feat, palette="Set2", ax=ax)
    else:
        sns.scatterplot(data=eda_df, x=feat, y="Turnover", alpha=0.4, color="#ef5350", ax=ax)
    ax.set_title(f"{feat} vs Turnover", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Correlation heatmap ──
    st.markdown("#### 🌡️ Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(14, 8))
    numeric_only = eda_df.select_dtypes(include=np.number)
    mask = np.triu(np.ones_like(numeric_only.corr(), dtype=bool))
    sns.heatmap(
        numeric_only.corr(),
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 7},
    )
    ax.set_title("Feature Correlation Matrix", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════
#  PAGE 3 — PREPROCESSING & OUTLIERS
# ══════════════════════════════════════════════
elif page == "🔧 Preprocessing & Outliers":
    st.markdown('<div class="section-header">Data Preprocessing Pipeline</div>', unsafe_allow_html=True)

    # Step summary
    steps = {
        "Step 1": "Label Encoding — Gender, MaritalStatus, Turnover, Travelling, OverTime",
        "Step 2": "Drop Zero-Variance Features — 'Hours' (constant=80), 'Gender' (post-encode)",
        "Step 3": "IQR Outlier Removal — MonthlyBilling, TrainingTimesLastYear, YearsAtCompany, YearsSinceLastPromotion, YearsWithCurrentManager",
        "Step 4": "Index Reset & Final Shape Check",
    }
    for step, desc in steps.items():
        st.markdown(f"**{step}:** {desc}")

    st.markdown("---")

    # Before / After shapes
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Raw Rows", raw_df.shape[0])
    with col2:
        st.metric("Cleaned Rows", clean_df.shape[0])
    with col3:
        removed = raw_df.shape[0] - clean_df.shape[0]
        st.metric("Outlier Rows Removed", removed)

    # IQR detail table
    st.markdown('<div class="section-header">Outlier Boundaries (IQR Method)</div>', unsafe_allow_html=True)
    numeric_raw = raw_df.copy()
    le = LabelEncoder()
    for col in ["Gender", "MaritalStatus", "Turnover", "Travelling", "OverTime"]:
        if col in numeric_raw.columns:
            numeric_raw[col] = le.fit_transform(numeric_raw[col].astype(str))
    numeric_raw = numeric_raw.select_dtypes(include=np.number)

    outlier_targets = [
        "MonthlyBilling",
        "TrainingTimesLastYear",
        "YearsAtCompany",
        "YearsSinceLastPromotion",
        "YearsWithCurrentManager",
    ]
    iqr_rows = []
    for col in outlier_targets:
        if col not in numeric_raw.columns:
            continue
        Q1 = numeric_raw[col].quantile(0.25)
        Q3 = numeric_raw[col].quantile(0.75)
        IQR = Q3 - Q1
        iqr_rows.append(
            {
                "Feature": col,
                "Q1": round(Q1, 2),
                "Q3": round(Q3, 2),
                "IQR": round(IQR, 2),
                "Lower Limit": round(Q1 - 1.5 * IQR, 2),
                "Upper Limit": round(Q3 + 1.5 * IQR, 2),
            }
        )
    st.dataframe(pd.DataFrame(iqr_rows), use_container_width=True)

    # Boxplots before vs after
    st.markdown('<div class="section-header">Boxplots — Before & After Outlier Removal</div>', unsafe_allow_html=True)
    sel_col = st.selectbox("Choose column to visualise", outlier_targets)

    if sel_col in numeric_raw.columns and sel_col in clean_df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.boxplot(data=numeric_raw, y=sel_col, color="#90caf9", ax=axes[0])
        axes[0].set_title(f"{sel_col} — Before", fontweight="bold")
        sns.boxplot(data=clean_df, y=sel_col, color="#a5d6a7", ax=axes[1])
        axes[1].set_title(f"{sel_col} — After", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # Cleaned data preview
    st.markdown('<div class="section-header">Cleaned Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(clean_df.head(10), use_container_width=True)
    st.caption(f"Shape after preprocessing: {clean_df.shape[0]} rows × {clean_df.shape[1]} columns")


# ══════════════════════════════════════════════
#  PAGE 4 — MODEL TRAINING & EVALUATION
# ══════════════════════════════════════════════
elif page == "🤖 Model Training & Evaluation":
    st.markdown('<div class="section-header">Ensemble Model Training & Evaluation</div>', unsafe_allow_html=True)

    st.info(
        f"**Train set:** {X_train.shape[0]} rows &nbsp;|&nbsp; "
        f"**Test set:** {X_test.shape[0]} rows &nbsp;|&nbsp; "
        f"**Features:** {X_train.shape[1]}"
    )

    # ── Accuracy comparison ──
    results = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        results[name] = {"pred": pred, "accuracy": acc}

    st.markdown('<div class="section-header">Model Accuracy Comparison</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    colours = {"Random Forest": "#3949ab", "Extra Trees": "#00897b", "Gradient Boosting": "#e53935"}
    for i, (name, res) in enumerate(results.items()):
        with cols[i]:
            st.markdown(
                f'<div class="metric-card" style="border-left-color:{colours[name]}">'
                f'<div class="metric-value">{res["accuracy"]*100:.2f}%</div>'
                f'<div class="metric-label">{name}</div></div>',
                unsafe_allow_html=True,
            )

    # Bar chart
    st.markdown("")
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(results.keys())
    accs  = [results[n]["accuracy"] * 100 for n in names]
    bars  = ax.bar(names, accs, color=list(colours.values()), edgecolor="white", linewidth=1.5, width=0.5)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{acc:.2f}%", ha="center", fontweight="bold")
    ax.set_ylim(80, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Accuracy Comparison", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Detailed evaluation per model ──
    st.markdown('<div class="section-header">Detailed Evaluation</div>', unsafe_allow_html=True)
    selected_model = st.selectbox("Select model to inspect", list(models.keys()))
    pred = results[selected_model]["pred"]

    # Classification report
    report_dict = classification_report(y_test, pred, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose().round(3)
    st.markdown("**Classification Report**")
    st.dataframe(
        report_df.style.background_gradient(cmap="Blues", subset=["precision", "recall", "f1-score"]),
        use_container_width=True,
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Turnover (0)", "Turnover (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {selected_model}", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Feature importance ──
    st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)
    fi_model_name = st.selectbox(
        "Select model for feature importance",
        ["Random Forest", "Extra Trees", "Gradient Boosting"],
        key="fi_select",
    )
    fi_model = models[fi_model_name]
    importance = fi_model.feature_importances_
    fi_df = (
        pd.DataFrame({"Feature": X.columns, "Importance": importance})
        .sort_values("Importance", ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=fi_df, x="Importance", y="Feature", palette="viridis", ax=ax)
    ax.set_title(f"Top 15 Feature Importances — {fi_model_name}", fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.success("✅ **Best model: Random Forest Classifier** — highest accuracy among the three ensemble methods.")


# ══════════════════════════════════════════════
#  PAGE 5 — LIVE PREDICTION
# ══════════════════════════════════════════════
elif page == "🔮 Live Prediction":
    st.markdown('<div class="section-header">Live Employee Turnover Prediction</div>', unsafe_allow_html=True)
    st.markdown("Fill in the employee details below and click **Predict** to get an instant turnover prediction.")

    # Use RF (best model)
    best_model = models["Random Forest"]
    feature_cols = X.columns.tolist()

    # ── Input form ──
    with st.form("prediction_form"):
        st.markdown("#### 👤 Personal Information")
        c1, c2, c3 = st.columns(3)
        with c1:
            age                 = st.number_input("Age", 18, 65, 30)
            marital_status      = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
            travelling          = st.selectbox("Business Travel", ["Rarely", "Sometimes", "Mostly"])
        with c2:
            distance_from_home  = st.slider("Distance From Home (km)", 1, 29, 5)
            qualifications      = st.slider("Education Level (1–5)", 1, 5, 3)
            work_life           = st.slider("Work-Life Balance (1–4)", 1, 4, 3)
        with c3:
            overtime            = st.selectbox("OverTime", ["No", "Yes"])
            years_at_company    = st.slider("Years at Company", 0, 40, 5)
            work_experience     = st.slider("Total Work Experience (yrs)", 0, 40, 5)

        st.markdown("#### 💼 Job Information")
        c4, c5, c6 = st.columns(3)
        with c4:
            job_level           = st.slider("Job Level (1–5)", 1, 5, 2)
            job_satisfaction    = st.slider("Job Satisfaction (1–4)", 1, 4, 3)
            job_engagement      = st.slider("Job Engagement (1–4)", 1, 4, 3)
        with c5:
            employee_satisfaction = st.slider("Employee Satisfaction (1–4)", 1, 4, 3)
            relationship_sat    = st.slider("Relationship Satisfaction (1–4)", 1, 4, 3)
            stock_option        = st.slider("Stock Option Level (0–3)", 0, 3, 1)
        with c6:
            training_times      = st.slider("Training Times Last Year (0–6)", 0, 6, 3)
            last_rating         = st.slider("Last Performance Rating (1–4)", 1, 4, 3)
            percent_hike        = st.slider("Percent Salary Hike (11–25)", 11, 25, 15)

        st.markdown("#### 💰 Billing & Timeline")
        c7, c8, c9 = st.columns(3)
        with c7:
            daily_billing       = st.number_input("Daily Billing", 100, 1500, 500)
            hour_billing        = st.number_input("Hour Billing", 20, 100, 65)
            monthly_billing     = st.number_input("Monthly Billing", 1000, 20000, 6000)
        with c8:
            monthly_rate        = st.number_input("Monthly Rate", 2000, 27000, 14000)
            years_in_role       = st.slider("Years In Current Role", 0, 18, 3)
            yrs_since_promo     = st.slider("Years Since Last Promotion", 0, 15, 2)
        with c9:
            yrs_with_mgr        = st.slider("Years With Current Manager", 0, 17, 3)
            employee_id         = st.number_input("Employee ID", 1, 9999, 100)

        submitted = st.form_submit_button("🔮 Predict Turnover", use_container_width=True)

    if submitted:
        # Build input dict matching the feature set
        input_dict = {
            "EmployeId":                employee_id,
            "Age":                      age,
            "MaritalStatus":            {"Single": 2, "Married": 1, "Divorced": 0}[marital_status],
            "Turnover":                 0,   # placeholder, will be dropped
            "Travelling":               {"Rarely": 0, "Sometimes": 2, "Mostly": 1}[travelling],
            "Qualifications":           qualifications,
            "EmployeSatisfaction":      employee_satisfaction,
            "JobEngagement":            job_engagement,
            "JobLevel":                 job_level,
            "JobSatisfaction":          job_satisfaction,
            "DailyBilling":             daily_billing,
            "HourBilling":              hour_billing,
            "MonthlyBilling":           monthly_billing,
            "MonthlyRate":              monthly_rate,
            "Work Experience":          work_experience,
            "OverTime":                 1 if overtime == "Yes" else 0,
            "PercentSalaryHike":        percent_hike,
            "Last Rating":              last_rating,
            "RelationshipSatisfaction": relationship_sat,
            "StockOptionLevel":         stock_option,
            "TrainingTimesLastYear":    training_times,
            "Work&Life":                work_life,
            "YearsAtCompany":           years_at_company,
            "YearsInCurrentRole":       years_in_role,
            "YearsSinceLastPromotion":  yrs_since_promo,
            "YearsWithCurrentManager":  yrs_with_mgr,
            "DistanceFromHome":         distance_from_home,
        }

        # Align to training feature columns
        input_df = pd.DataFrame([input_dict])
        # Drop target col from input
        input_df = input_df.drop(columns=["Turnover"], errors="ignore")
        # Keep only features present in trained model
        for col in feature_cols:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[feature_cols]

        prediction = best_model.predict(input_df)[0]
        proba      = best_model.predict_proba(input_df)[0]

        st.markdown("---")
        st.markdown("### 🎯 Prediction Result")
        col_r1, col_r2 = st.columns(2)

        with col_r1:
            if prediction == 1:
                st.markdown(
                    '<div class="predict-box-yes">'
                    '<h2 style="color:#e53935">⚠️ LIKELY TO LEAVE</h2>'
                    '<p style="color:#b71c1c;font-size:1.1rem">This employee is predicted to <strong>resign</strong>.</p>'
                    "</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="predict-box-no">'
                    '<h2 style="color:#2e7d32">✅ LIKELY TO STAY</h2>'
                    '<p style="color:#1b5e20;font-size:1.1rem">This employee is predicted to <strong>remain</strong> at the company.</p>'
                    "</div>",
                    unsafe_allow_html=True,
                )

        with col_r2:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            labels = ["Stay (0)", "Leave (1)"]
            colours_pred = ["#43a047", "#e53935"]
            bars = ax.bar(labels, proba * 100, color=colours_pred, edgecolor="white", linewidth=1.5, width=0.4)
            for bar, p in zip(bars, proba):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{p*100:.1f}%", ha="center", fontweight="bold")
            ax.set_ylim(0, 115)
            ax.set_ylabel("Probability (%)")
            ax.set_title("Prediction Confidence", fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Risk factors
        st.markdown("#### 📋 Key Risk Factors for This Profile")
        fi = best_model.feature_importances_
        fi_series = pd.Series(fi, index=feature_cols).sort_values(ascending=False)
        top5 = fi_series.head(5)
        risk_df = pd.DataFrame({
            "Feature": top5.index,
            "Importance": top5.values.round(4),
            "Employee Value": [input_df[f].values[0] for f in top5.index],
        })
        st.dataframe(risk_df, use_container_width=True)

        if prediction == 1:
            st.warning(
                "**HR Recommendation:** Consider reviewing this employee's workload, compensation, "
                "and growth opportunities. An early retention conversation is advised."
            )
        else:
            st.success(
                "**HR Recommendation:** Employee profile appears stable. Continue regular check-ins "
                "and maintain current engagement practices."
            )


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>Employee Turnover Prediction · Final Year Project · "
    "Built with Streamlit, scikit-learn & Python</small></center>",
    unsafe_allow_html=True,
)
