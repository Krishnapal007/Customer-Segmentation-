import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Customer Segmentation Dashboard")
st.write("Analyze customer behavior using Machine Learning.")



# --------------------------------
# 2. DATASET UPLOAD
# --------------------------------

st.sidebar.header("Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload your customer dataset to continue.")

    st.write("Required columns:")
    st.code(
        "CustomerID\n"
        "Gender\n"
        "Age\n"
        "Annual Income (k$)\n"
        "Spending Score (1-100)"
    )

    st.stop()

df = pd.read_csv("Dataset/Mall_Customers.csv")

# --------------------------------
# 3. DATA VALIDATION
# --------------------------------

required_columns = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(
        "Missing required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

if len(df) < 3:
    st.error("Dataset must contain at least 3 rows.")
    st.stop()

# --------------------------------
# 4. DATA CLEANING
# --------------------------------

df = df.copy()

df[required_columns] = df[required_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

df = df.dropna(subset=required_columns)

if len(df) < 3:
    st.error("Not enough valid customer records after cleaning.")
    st.stop()

if len(df) > 10000:
    st.warning("Large dataset detected. Analysis may take longer.")

# --------------------------------
# 5. DATASET OVERVIEW
# --------------------------------

st.header("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Customers", len(df))

with col2:
    st.metric("Average Age", f"{df['Age'].mean():.1f}")

with col3:
    st.metric(
        "Average Income",
        f"${df['Annual Income (k$)'].mean():.1f}k"
    )

with col4:
    st.metric(
        "Average Spending Score",
        f"{df['Spending Score (1-100)'].mean():.1f}/100"
    )

# --------------------------------
# 6. DATASET PREVIEW
# --------------------------------

st.subheader("Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

# --------------------------------
# 7. DATA INFORMATION
# --------------------------------

with st.expander("View Dataset Information"):
    st.write("Dataset Shape:", df.shape)
    st.write("Missing Values:")
    st.dataframe(df.isnull().sum())
    st.write("Statistical Summary:")
    st.dataframe(df.describe())

# --------------------------------
# 8. EXPLORATORY DATA ANALYSIS
# --------------------------------

st.header("🔍 Exploratory Data Analysis")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    ax.hist(df["Age"], bins=10)
    ax.set_title("Age Distribution")
    ax.set_xlabel("Age")
    ax.set_ylabel("Customers")
    st.pyplot(fig)
    plt.close(fig)

with col2:
    fig, ax = plt.subplots()
    ax.hist(df["Annual Income (k$)"], bins=10)
    ax.set_title("Annual Income Distribution")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Customers")
    st.pyplot(fig)
    plt.close(fig)

# --------------------------------
# 9. GENDER DISTRIBUTION
# --------------------------------

if "Gender" in df.columns:

    st.subheader("Gender Distribution")

    gender_counts = df["Gender"].value_counts()

    fig, ax = plt.subplots()
    ax.bar(gender_counts.index.astype(str), gender_counts.values)
    ax.set_xlabel("Gender")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Gender Distribution")

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------
# 10. FEATURE SELECTION
# --------------------------------

st.header("⚙️ Feature Selection")

features = df[
    [
        "Annual Income (k$)",
        "Spending Score (1-100)"
    ]
]

# --------------------------------
# 11. FEATURE SCALING
# --------------------------------

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)

# --------------------------------
# 12. ELBOW METHOD
# --------------------------------

st.header("📈 Elbow Method")

max_k = min(10, len(df) - 1)

k_values = list(range(2, max_k + 1))

inertia_values = []
silhouette_values = []

for k in k_values:

    temp_model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    temp_labels = temp_model.fit_predict(scaled_features)

    inertia_values.append(temp_model.inertia_)

    if len(set(temp_labels)) > 1:
        silhouette_values.append(
            silhouette_score(scaled_features, temp_labels)
        )
    else:
        silhouette_values.append(-1)

evaluation_df = pd.DataFrame({
    "K": k_values,
    "Inertia": inertia_values,
    "Silhouette Score": silhouette_values
})

st.subheader("Cluster Evaluation Table")
st.dataframe(evaluation_df, use_container_width=True)

# --------------------------------
# 13. ELBOW GRAPH
# --------------------------------

fig, ax = plt.subplots()

ax.plot(
    k_values,
    inertia_values,
    marker="o"
)

ax.set_title("Elbow Method")
ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("Inertia")
ax.set_xticks(k_values)
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# --------------------------------
# 14. BEST K SUGGESTION
# --------------------------------

valid_scores = evaluation_df[
    evaluation_df["Silhouette Score"] >= 0
]

if valid_scores.empty:
    st.error("Unable to calculate a valid cluster suggestion.")
    st.stop()

best_k = int(
    valid_scores.loc[
        valid_scores["Silhouette Score"].idxmax(),
        "K"
    ]
)

st.success(f"Suggested Best K: {best_k}")

st.caption(
    "This suggestion uses the highest Silhouette Score. "
    "Also inspect the Elbow Graph before choosing K."
)

# --------------------------------
# 15. SELECT CLUSTERS
# --------------------------------

st.sidebar.header("Cluster Settings")

selected_k = st.sidebar.slider(
    "Select Number of Clusters (K)",
    min_value=2,
    max_value=max_k,
    value=best_k
)

# --------------------------------
# 16. K-MEANS CLUSTERING
# --------------------------------

model = KMeans(
    n_clusters=selected_k,
    random_state=42,
    n_init=10
)

df["Cluster"] = model.fit_predict(scaled_features)

# --------------------------------
# 17. CUSTOMER SEGMENT NAMES
# --------------------------------

income_median = df["Annual Income (k$)"].median()
spending_median = df["Spending Score (1-100)"].median()

cluster_means = df.groupby("Cluster")[
    ["Annual Income (k$)", "Spending Score (1-100)"]
].mean()

def get_segment_name(cluster):

    income = cluster_means.loc[cluster, "Annual Income (k$)"]
    spending = cluster_means.loc[cluster, "Spending Score (1-100)"]

    if income >= income_median and spending >= spending_median:
        return "High Income - High Spending"

    elif income >= income_median and spending < spending_median:
        return "High Income - Low Spending"

    elif income < income_median and spending >= spending_median:
        return "Low Income - High Spending"

    else:
        return "Low Income - Low Spending"

df["Segment Name"] = df["Cluster"].apply(get_segment_name)

# --------------------------------
# 18. CLUSTER VISUALIZATION
# --------------------------------

st.header("🎯 Customer Clusters")

fig, ax = plt.subplots()

for cluster in sorted(df["Cluster"].unique()):

    cluster_data = df[df["Cluster"] == cluster]

    ax.scatter(
        cluster_data["Annual Income (k$)"],
        cluster_data["Spending Score (1-100)"],
        label=f"Cluster {cluster}",
        alpha=0.7
    )

centers = scaler.inverse_transform(model.cluster_centers_)

ax.scatter(
    centers[:, 0],
    centers[:, 1],
    marker="X",
    s=200,
    label="Centroids"
)

ax.set_title("Customer Segmentation using K-Means")
ax.set_xlabel("Annual Income (k$)")
ax.set_ylabel("Spending Score (1-100)")
ax.legend()
ax.grid(True)

st.pyplot(fig)
plt.close(fig)

# --------------------------------
# 19. SEGMENT SUMMARY
# --------------------------------

st.header("📋 Customer Segment Summary")

summary = df.groupby(
    ["Cluster", "Segment Name"]
).agg(
    Total_Customers=("Age", "count"),
    Average_Age=("Age", "mean"),
    Average_Income=("Annual Income (k$)", "mean"),
    Average_Spending=("Spending Score (1-100)", "mean")
).reset_index()

summary["Average_Age"] = summary["Average_Age"].round(1)
summary["Average_Income"] = summary["Average_Income"].round(1)
summary["Average_Spending"] = summary["Average_Spending"].round(1)

st.dataframe(summary, use_container_width=True)

# --------------------------------
# BUSINESS INSIGHTS & RECOMMENDATIONS
# --------------------------------

st.header("💡 Business Insights & Recommendations")

for _, row in summary.iterrows():

    segment = row["Segment Name"]

    with st.expander(f"📌 {segment}"):

        st.write(
            f"Total Customers: {int(row['Total_Customers'])}"
        )

        st.write(
            f"Average Income: ${row['Average_Income']}k"
        )

        st.write(
            f"Average Spending Score: {row['Average_Spending']}"
        )

        if segment == "High Income - High Spending":

            st.success("⭐ Premium Customers")

            st.write("Business Recommendations:")
            st.write("- Offer premium products.")
            st.write("- Provide VIP membership.")
            st.write("- Give exclusive rewards.")
            st.write("- Focus on customer loyalty.")

        elif segment == "High Income - Low Spending":

            st.info("💼 Potential Premium Customers")

            st.write("Business Recommendations:")
            st.write("- Provide personalized offers.")
            st.write("- Understand why spending is low.")
            st.write("- Offer premium product demonstrations.")
            st.write("- Send targeted promotions.")

        elif segment == "Low Income - High Spending":

            st.info("🛍️ Active Spending Customers")

            st.write("Business Recommendations:")
            st.write("- Offer affordable product bundles.")
            st.write("- Provide loyalty discounts.")
            st.write("- Give special shopping offers.")

        else:

            st.warning("📉 Low Activity Customers")

            st.write("Business Recommendations:")
            st.write("- Provide budget-friendly offers.")
            st.write("- Use targeted marketing.")
            st.write("- Try limited-time discounts.")
            st.write("- Avoid expensive promotions.")
            
# --------------------------------
# CUSTOMER SEGMENT DISTRIBUTION
# --------------------------------

st.header("📊 Customer Segment Distribution")

segment_counts = df["Segment Name"].value_counts()

segment_percentages = (
    segment_counts / len(df) * 100
).round(2)

distribution_df = pd.DataFrame({
    "Segment": segment_counts.index,
    "Customers": segment_counts.values,
    "Percentage (%)": segment_percentages.values
})

col1, col2 = st.columns(2)

with col1:
    st.subheader("Segment Distribution")

    fig, ax = plt.subplots()

    ax.pie(
        segment_counts.values,
        labels=segment_counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Customer Segment Percentage")

    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.subheader("Segment Details")

    st.dataframe(
        distribution_df,
        use_container_width=True
    )
    
# --------------------------------
# CUSTOMER AGE ANALYSIS
# --------------------------------

st.header("👨‍👩‍👧 Customer Age Analysis")

df["Age Group"] = pd.cut(
    df["Age"],
    bins=[0, 20, 30, 40, 50, 60, 100],
    labels=[
        "Below 20",
        "20-30",
        "30-40",
        "40-50",
        "50-60",
        "Above 60"
    ],
    include_lowest=True
)

age_distribution = df["Age Group"].value_counts().sort_index()

col1, col2 = st.columns(2)

with col1:

    st.subheader("Age Group Distribution")

    fig, ax = plt.subplots()

    ax.bar(
        age_distribution.index.astype(str),
        age_distribution.values
    )

    ax.set_xlabel("Age Group")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Customers by Age Group")

    plt.xticks(rotation=30)

    st.pyplot(fig)
    plt.close(fig)

with col2:

    st.subheader("Age Group Details")

    age_table = pd.DataFrame({
        "Age Group": age_distribution.index.astype(str),
        "Customers": age_distribution.values
    })

    st.dataframe(
        age_table,
        use_container_width=True
    )

    largest_group = age_distribution.idxmax()

    st.success(
        f"Largest Customer Age Group: {largest_group}"
    )
    
# --------------------------------
# CUSTOMER INCOME ANALYSIS
# --------------------------------

st.header("💰 Customer Income Analysis")

df["Income Group"] = pd.cut(
    df["Annual Income (k$)"],
    bins=[0, 20, 40, 60, 80, 100, float("inf")],
    labels=[
        "0-20k",
        "20-40k",
        "40-60k",
        "60-80k",
        "80-100k",
        "100k+"
    ],
    include_lowest=True
)

income_distribution = (
    df["Income Group"].value_counts().sort_index()
)

col1, col2 = st.columns(2)

with col1:

    st.subheader("Income Group Distribution")

    fig, ax = plt.subplots()

    ax.bar(
        income_distribution.index.astype(str),
        income_distribution.values
    )

    ax.set_xlabel("Annual Income")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Customers by Income Group")

    plt.xticks(rotation=30)

    st.pyplot(fig)
    plt.close(fig)

with col2:

    st.subheader("Income Group Details")

    income_table = pd.DataFrame({
        "Income Group": income_distribution.index.astype(str),
        "Customers": income_distribution.values
    })

    st.dataframe(
        income_table,
        use_container_width=True
    )

    largest_income_group = income_distribution.idxmax()

    st.success(
        f"Largest Income Group: {largest_income_group}"
    )
    
# --------------------------------
# CUSTOMER SPENDING ANALYSIS
# --------------------------------

st.header("🛒 Customer Spending Analysis")

df["Spending Category"] = pd.cut(
    df["Spending Score (1-100)"],
    bins=[0, 40, 70, 100],
    labels=[
        "Low Spending",
        "Medium Spending",
        "High Spending"
    ],
    include_lowest=True
)

spending_distribution = (
    df["Spending Category"].value_counts().sort_index()
)

col1, col2 = st.columns(2)

with col1:

    st.subheader("Spending Category Distribution")

    fig, ax = plt.subplots()

    ax.bar(
        spending_distribution.index.astype(str),
        spending_distribution.values
    )

    ax.set_xlabel("Spending Category")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Spending Analysis")

    plt.xticks(rotation=20)

    st.pyplot(fig)
    plt.close(fig)

with col2:

    st.subheader("Spending Details")

    spending_table = pd.DataFrame({
        "Category": spending_distribution.index.astype(str),
        "Customers": spending_distribution.values
    })

    st.dataframe(
        spending_table,
        use_container_width=True
    )

    highest_spending = spending_distribution.idxmax()

    st.success(
        f"Largest Spending Category: {highest_spending}"
    )

# --------------------------------
# AVERAGE SPENDING SCORE
# --------------------------------

average_spending = df["Spending Score (1-100)"].mean()

st.metric(
    "Average Customer Spending Score",
    f"{average_spending:.2f}/100"
)

# --------------------------------
# CUSTOMER SEGMENTATION FINAL REPORT
# --------------------------------

st.header("📑 Customer Segmentation Final Report")

# Total customers
total_customers = len(df)

# Number of segments
total_segments = df["Cluster"].nunique()

# Average income
average_income = df["Annual Income (k$)"].mean()

# Average spending
average_spending = df["Spending Score (1-100)"].mean()

# Largest customer segment
largest_segment = summary.loc[
    summary["Total_Customers"].idxmax()
]

# Selected K silhouette score
selected_score = evaluation_df.loc[
    evaluation_df["K"] == selected_k,
    "Silhouette Score"
].iloc[0]

# Display report metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", total_customers)
col2.metric("Total Segments", total_segments)
col3.metric("Average Income", f"${average_income:.1f}k")
col4.metric("Average Spending", f"{average_spending:.1f}")

st.subheader("🏆 Largest Customer Segment")

st.success(
    f"{largest_segment['Segment Name']} "
    f"({int(largest_segment['Total_Customers'])} customers)"
)

st.subheader("📊 Model Performance")

st.write(f"Selected Clusters (K): {selected_k}")
st.write(f"Silhouette Score: {selected_score:.3f}")

st.caption(
    "Silhouette Score closer to 1 generally indicates "
    "better-separated clusters. Interpret it with the graph "
    "and business requirements."
)

st.subheader("📋 Final Segment Report")

st.dataframe(
    summary,
    use_container_width=True
)

# Download final report
report_text = f"""
CUSTOMER SEGMENTATION FINAL REPORT

Total Customers: {total_customers}
Total Segments: {total_segments}
Average Income: ${average_income:.2f}k
Average Spending Score: {average_spending:.2f}

Selected K: {selected_k}
Silhouette Score: {selected_score:.3f}

Largest Segment: {largest_segment['Segment Name']}
Customers in Largest Segment: {int(largest_segment['Total_Customers'])}
"""

st.download_button(
    label="📥 Download Final Report",
    data=report_text,
    file_name="Customer_Segmentation_Report.txt",
    mime="text/plain"
)

# --------------------------------
# 20. SEGMENT FILTER
# --------------------------------

st.header("👥 Explore Customer Segments")

segment_options = ["All Segments"] + sorted(
    df["Segment Name"].unique().tolist()
)

selected_segment = st.selectbox(
    "Select Customer Segment",
    segment_options
)

if selected_segment == "All Segments":
    filtered_df = df
else:
    filtered_df = df[
        df["Segment Name"] == selected_segment
    ]

st.write("Customers Found:", len(filtered_df))

st.dataframe(
    filtered_df,
    use_container_width=True
)

# --------------------------------
# 21. DOWNLOAD DATA
# --------------------------------

st.header("⬇️ Download Results")

csv_data = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Segmented Customer Data",
    data=csv_data,
    file_name="customer_segmentation_results.csv",
    mime="text/csv"
)

# --------------------------------
# 22. FOOTER
# --------------------------------

st.divider()

st.write(
    "Customer Segmentation Dashboard | "
    "Python • Pandas • Scikit-learn • Streamlit"
)