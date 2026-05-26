# =========================================================
# CUSTOMER SEGMENTATION DASHBOARD

# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import io
import os
import warnings

warnings.filterwarnings("ignore")

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

plt.style.use("dark_background")
sns.set_style("darkgrid")

# =========================================================
# MODERN CSS UI
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

html, body, [data-testid="stAppViewContainer"]{
    background: #0b1020;
    color: #f8fafc;
    font-family: 'Inter', sans-serif;
}

[data-testid="stAppViewContainer"]{
    background:
        radial-gradient(circle at top left, rgba(79,70,229,0.15), transparent 30%),
        radial-gradient(circle at bottom right, rgba(14,165,233,0.12), transparent 30%),
        #0b1020;
}

[data-testid="stSidebar"]{
    background: rgba(15,23,42,0.95);
    border-right: 1px solid rgba(255,255,255,0.08);
}

[data-testid="stSidebar"] *{
    color: #e2e8f0 !important;
}

.block-container{
    padding-top: 2rem !important;
    max-width: 1450px !important;
}

h1{
    font-size: 3rem !important;
    font-weight: 800 !important;
}

h2,h3,h4{
    color: white !important;
}

[data-testid="metric-container"]{
    background: rgba(15,23,42,0.8);
    border-radius: 22px;
    padding: 22px;
    border: 1px solid rgba(255,255,255,0.06);
}

.stButton > button{
    width: 100%;
    border-radius: 14px;
    border: none;
    padding: 0.75rem;
    background: linear-gradient(135deg,#6366f1,#3b82f6);
    color: white;
    font-weight: 700;
}

.stDownloadButton > button{
    width: 100%;
    border-radius: 14px;
    border: none;
    padding: 0.75rem;
    background: linear-gradient(135deg,#10b981,#059669);
    color: white;
    font-weight: 700;
}

.stTabs [data-baseweb="tab"]{
    background: rgba(255,255,255,0.05);
    border-radius: 12px;
    margin-right: 8px;
    color: white;
}

.stTabs [aria-selected="true"]{
    background: linear-gradient(135deg,#6366f1,#3b82f6) !important;
}

table{
    border-collapse: collapse !important;
}

thead tr{
    background: #1e293b !important;
}

tbody tr{
    background: rgba(15,23,42,0.75);
}

tbody tr:nth-child(even){
    background: rgba(30,41,59,0.75);
}

thead th{
    color: #60a5fa !important;
}

tbody td{
    color: #e2e8f0 !important;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# COLORS
# =========================================================

PALETTE = [
    "#6366f1",
    "#3b82f6",
    "#10b981",
    "#f59e0b",
    "#ef4444",
    "#8b5cf6",
    "#06b6d4",
    "#ec4899"
]

# =========================================================
# HEADER
# =========================================================

def page_header(title, subtitle=""):
    st.markdown(f"""
    <div style="
        background: linear-gradient(135deg, rgba(99,102,241,0.18), rgba(14,165,233,0.15));
        padding: 40px;
        border-radius: 28px;
        margin-bottom: 28px;
        border: 1px solid rgba(255,255,255,0.08);
    ">
        <h1 style="margin:0;color:white;">
            {title}
        </h1>

        <p style="
            margin-top:10px;
            color:#cbd5e1;
            font-size:1.05rem;
        ">
            {subtitle}
        </p>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data
def load_data(uploaded=None):

    if uploaded is not None:
        return pd.read_csv(uploaded)

    if os.path.exists("Mall_Customers.csv"):
        return pd.read_csv("Mall_Customers.csv")

    st.error("Mall_Customers.csv file not found")
    st.stop()

# =========================================================
# PREPROCESS
# =========================================================

def preprocess(df, features):

    X = df[features].values

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler

# =========================================================
# TRAIN MODEL
# =========================================================

def train_model(X_scaled, n_clusters):

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    return model, labels

# =========================================================
# PLOTS
# =========================================================

def plot_clusters(df, labels, n_clusters):

    fig, ax = plt.subplots(figsize=(10,6))

    fig.patch.set_facecolor("#0b1020")
    ax.set_facecolor("#0b1020")

    for i in range(n_clusters):

        mask = labels == i

        ax.scatter(
            df.loc[mask, "Annual Income (k$)"],
            df.loc[mask, "Spending Score (1-100)"],
            s=80,
            color=PALETTE[i],
            label=f"Cluster {i+1}",
            alpha=0.8
        )

    ax.set_xlabel("Annual Income")
    ax.set_ylabel("Spending Score")

    ax.legend()

    return fig

def plot_elbow(X_scaled):

    inertias = []
    k_range = range(2,11)

    for k in k_range:

        km = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        km.fit(X_scaled)

        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(8,5))

    fig.patch.set_facecolor("#0b1020")
    ax.set_facecolor("#0b1020")

    ax.plot(
        list(k_range),
        inertias,
        marker="o",
        linewidth=3
    )

    ax.set_xlabel("Number of Clusters")
    ax.set_ylabel("WCSS")
    ax.set_title("Elbow Method")

    return fig

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("# 🛍️ Customer Segmentation")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Dataset",
            "Elbow Method",
            "Train Model",
            "Cluster Analysis",
            "Insights"
        ]
    )

    st.markdown("---")

    n_clusters = st.slider(
        "Number of Clusters",
        2,
        8,
        5
    )

    features = st.multiselect(
        "Features",
        [
            "Annual Income (k$)",
            "Spending Score (1-100)",
            "Age"
        ],
        default=[
            "Annual Income (k$)",
            "Spending Score (1-100)",
            "Age"
        ]
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

# =========================================================
# LOAD DATA
# =========================================================

df = load_data(uploaded_file)

# =========================================================
# OVERVIEW PAGE
# =========================================================

if page == "Overview":

    page_header(
        "Customer Segmentation Dashboard",
        "K-Means Clustering using Machine Learning"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Customers",
        len(df)
    )

    c2.metric(
        "Features",
        df.shape[1]
    )

    c3.metric(
        "Avg Income",
        f"${df['Annual Income (k$)'].mean():.0f}k"
    )

    c4.metric(
        "Avg Spend Score",
        f"{df['Spending Score (1-100)'].mean():.0f}"
    )

    st.markdown("## 📊 Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots(figsize=(5,4))

        fig.patch.set_facecolor("#0b1020")
        ax.set_facecolor("#0b1020")

        df["Gender"].value_counts().plot(
            kind="pie",
            autopct="%1.1f%%",
            ax=ax
        )

        st.pyplot(fig)

    with col2:

        fig, ax = plt.subplots(figsize=(5,4))

        fig.patch.set_facecolor("#0b1020")
        ax.set_facecolor("#0b1020")

        ax.hist(
            df["Age"],
            bins=20
        )

        st.pyplot(fig)

# =========================================================
# DATASET PAGE
# =========================================================

elif page == "Dataset":

    page_header(
        "Dataset",
        "Mall Customer Dataset"
    )

    st.dataframe(
        df,
        use_container_width=True
    )

    st.markdown("## 📈 Statistics")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

# =========================================================
# ELBOW PAGE
# =========================================================

elif page == "Elbow Method":

    page_header(
        "Elbow Method",
        "Find Optimal Number of Clusters"
    )

    X_scaled, scaler = preprocess(df, features)

    fig = plot_elbow(X_scaled)

    st.pyplot(fig)

# =========================================================
# TRAIN MODEL
# =========================================================

elif page == "Train Model":

    page_header(
        "Train K-Means Model",
        f"Training with {n_clusters} clusters"
    )

    if st.button("🚀 Train Model"):

        X_scaled, scaler = preprocess(df, features)

        model, labels = train_model(
            X_scaled,
            n_clusters
        )

        silhouette = silhouette_score(
            X_scaled,
            labels
        )

        df_clustered = df.copy()

        df_clustered["Cluster"] = labels + 1

        st.session_state["model"] = model
        st.session_state["labels"] = labels
        st.session_state["df_clustered"] = df_clustered
        st.session_state["n_clusters"] = n_clusters

        st.success("Model Trained Successfully")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Clusters",
            n_clusters
        )

        c2.metric(
            "Silhouette Score",
            f"{silhouette:.3f}"
        )

        c3.metric(
            "Inertia",
            f"{model.inertia_:.0f}"
        )

        model_bytes = pickle.dumps(model)

        st.download_button(
            "⬇️ Download Model",
            model_bytes,
            "kmeans_model.pkl"
        )

# =========================================================
# CLUSTER ANALYSIS
# =========================================================

elif page == "Cluster Analysis":

    page_header(
        "Cluster Analysis",
        "Customer Segments Visualization"
    )

    if "df_clustered" not in st.session_state:

        st.warning("Train model first")

    else:

        df_clustered = st.session_state["df_clustered"]

        labels = st.session_state["labels"]

        n = st.session_state["n_clusters"]

        fig = plot_clusters(
            df_clustered,
            labels,
            n
        )

        st.pyplot(fig)

        st.dataframe(
            df_clustered,
            use_container_width=True
        )

# =========================================================
# INSIGHTS PAGE
# =========================================================

elif page == "Insights":

    page_header(
        "Business Insights",
        "Customer Behaviour Analysis"
    )

    if "df_clustered" not in st.session_state:

        st.warning("Train model first")

    else:

        df_clustered = st.session_state["df_clustered"]

        cluster_stats = df_clustered.groupby("Cluster")[
            [
                "Age",
                "Annual Income (k$)",
                "Spending Score (1-100)"
            ]
        ].mean()

        st.dataframe(
            cluster_stats,
            use_container_width=True
        )

        st.markdown("## 💡 Recommendations")

        st.info("🎯 Target high-income high-spending customers with premium products.")
        st.info("📧 Use discounts for low-spending customers.")
        st.info("💰 Create loyalty programs for medium spenders.")
        st.info("🛍️ Personalized marketing improves customer retention.")