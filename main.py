import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("../Dataset/Mall_Customers.csv")
print(df.head())
print(df.tail())
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())
df.dropna(inplace = True)
print(df.duplicated().sum())
print(df.columns)
df.columns = df.columns.str.strip()
print(df["Age"].mean())
print("Average Income:", df["Annual Income (k$)"].mean())
print("Average Income:", df["Annual Income (k$)"].min())
print("Average Spending Score:", df["Spending Score (1-100)"].mean())
print(df["Gender"].value_counts())
print(df["Age"].value_counts().head(10))
print(df[["Annual Income (k$)","Spending Score (1-100)"]].corr())


plt.hist(df["Age"], bins = 10)

plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.title("Age Distribution")

plt.show()


plt.hist(df["Annual Income (k$)"], bins = 10)
plt.xlabel("Annual Income")
plt.ylabel("Number of Customers")
plt.ylabel("Number of Customers")
plt.title("Annual Income Distribution")
plt.show()

plt.hist(df["Spending Score (1-100)"], bins = 10)
plt.xlabel("Spending Score")
plt.ylabel("Number of Customers")
plt.title("Spending Score Distribution")
plt.show()

plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"]
)
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Income vs Spending Socre by Gender")
plt.show()


X = df [[
    "Annual Income (k$)",
    "Spending Score (1-100)"
]]

plt.figure(figsize = (8,5))
plt.scatter(
    X["Annual Income (k$)"],
    X["Spending Score (1-100)"]
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Selected Features")
plt.show()


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(X_scaled[:5])

kmeans = KMeans(
    n_clusters = 5, 
    random_state = 42,
    n_init = 10
    )
kmeans.fit(X_scaled)
df["Cluster"] = kmeans.labels_
print(df.head())

print(kmeans.cluster_centers_)

wcss = []

for i in range(1, 11):
    kmeans = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), 
         wcss, 
         marker='o'
         )

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()

plt.figure(figsize=(10, 6))

sns.scatterplot(
    x=X["Annual Income (k$)"],
    y=X["Spending Score (1-100)"],
    hue=df["Cluster"],
    palette="viridis",
    s=80
)

plt.title("Customer Segmentation")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.legend(title="Customer Groups")

plt.show()
centroids = scaler.inverse_transform(
    kmeans.cluster_centers_
)

plt.figure(figsize=(10, 6))

sns.scatterplot(
    x=X["Annual Income (k$)"],
    y=X["Spending Score (1-100)"],
    hue=df["Cluster"],
    palette="viridis",
    s=80
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=250,
    color="red",
    label="Centroids"
)

plt.title("Customer Segmentation with Centroids")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score")
plt.legend()

plt.show()
print(df["Cluster"].value_counts().sort_index())
print(
    df.groupby("Cluster")[
        ["Annual Income (k$)", "Spending Score (1-100)"]
    ].mean()
)
cluster_analysis = df.groupby("Cluster").agg({
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "CustomerID": "count"
})

cluster_analysis.rename(
    columns={"CustomerID": "Total Customers"},
    inplace=True
)

print(cluster_analysis)

high_value = df[
    (df["Annual Income (k$)"] > df["Annual Income (k$)"].mean()) &
    (df["Spending Score (1-100)"] > df["Spending Score (1-100)"].mean())
]

print(high_value)