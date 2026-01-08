import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Credit Card Customer Segmentation",
                   layout="wide")

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("data/clustered_data.csv")

# -------------------------------
# CLUSTER NAME MAPPING (HUMAN)
# -------------------------------
cluster_labels = {
    0: "Low Activity Customers",
    1: "Balanced Customers",
    2: "Heavy Spenders",
    3: "Cash Advance Users"
}

# -------------------------------
# SIDEBAR CONTROLS
# -------------------------------
st.sidebar.title("🔍 Clustering Controls")

cluster_type = st.sidebar.selectbox(
    "Select Clustering Algorithm",
    ["KMeans", "Hierarchical", "DBSCAN"]
)

# Map cluster column
cluster_col_map = {
    "KMeans": "KMeans_Cluster",
    "Hierarchical": "Hierarchical_Cluster",
    "DBSCAN": "DBSCAN_Cluster"
}

cluster_col = cluster_col_map[cluster_type]

# Filter DBSCAN noise if selected
if cluster_type == "DBSCAN":
    df_plot = df[df[cluster_col] != -1]
else:
    df_plot = df.copy()

# Replace numeric cluster labels with names
df_plot["Cluster_Name"] = df_plot[cluster_col].map(cluster_labels)

# -------------------------------
# MAIN TITLE
# -------------------------------
st.title("💳 Credit Card Customer Segmentation")
st.markdown("Unsupervised Learning Project using **KMeans, Hierarchical & DBSCAN**")

# -------------------------------
# METRICS
# -------------------------------
st.subheader("📊 Cluster Summary")

col1, col2 = st.columns(2)

with col1:
    st.write("### Cluster Counts")
    st.dataframe(df_plot["Cluster_Name"].value_counts())

with col2:
    if cluster_type == "KMeans":
        sil = silhouette_score(
            df.drop(columns=["KMeans_Cluster", "Hierarchical_Cluster",
                             "DBSCAN_Cluster", "PCA1", "PCA2"]),
            df["KMeans_Cluster"]
        )
        st.metric("Silhouette Score (KMeans)", round(sil, 3))
    else:
        st.info("Silhouette Score not reliable for this algorithm")

# -------------------------------
# PCA SCATTER PLOT
# -------------------------------
st.subheader("📈 PCA Cluster Visualization")

fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(
    data=df_plot,
    x="PCA1",
    y="PCA2",
    hue="Cluster_Name",
    palette="Set2",
    ax=ax
)

ax.set_title(f"{cluster_type} Clustering (PCA)")
st.pyplot(fig)

# -------------------------------
# FEATURE DISTRIBUTION
# -------------------------------
st.subheader("📌 Feature Comparison by Cluster")

feature = st.selectbox(
    "Select Feature",
    ["BALANCE", "PURCHASES", "CASH_ADVANCE", "CREDIT_LIMIT", "PAYMENTS"]
)

fig2, ax2 = plt.subplots(figsize=(8, 5))
sns.boxplot(
    data=df_plot,
    x="Cluster_Name",
    y=feature,
    palette="Set2",
    ax=ax2
)
ax2.set_title(f"{feature} Distribution by Cluster")
plt.xticks(rotation=15)
st.pyplot(fig2)

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.markdown("✅ **End-to-End Unsupervised Learning Project** | PCA • Clustering • Interpretation")
