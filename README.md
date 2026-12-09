# 🛍️ Customer Segmentation 

## 📌 Project Overview

Customer Segmentation is a Machine Learning and Data Analytics project that analyzes shopping mall customer behavior and identifies different customer groups based on their annual income and spending scores.

The main objective of this project is to understand customer purchasing patterns, identify valuable customer segments, and help businesses make better marketing and business decisions.

This project uses the **K-Means Clustering Algorithm** to group customers into meaningful segments and provides an interactive dashboard built using Streamlit.

## 🎯 Project Objectives

- Analyze shopping mall customer data.
- Understand customer demographics and shopping behavior.
- Identify customer groups using Machine Learning.
- Analyze relationships between annual income and spending scores.
- Visualize customer segments through interactive charts.
- Generate useful business insights and recommendations.

## 🛠️ Technologies Used

| Technology   | Purpose                   |
| ------------ | ------------------------- |
| Python       | Programming Language      |
| Pandas       | Data Manipulation         |
| NumPy        | Numerical Operations      |
| Matplotlib   | Data Visualization        |
| Seaborn      | Statistical Visualization |
| Scikit-learn | Machine Learning          |
| Streamlit    | Interactive Dashboard     |
| K-Means      | Customer Clustering       |

## 📂 Project Structure

```text
Customer-Segmentation/
│
├── Dataset/
│   └── Mall_Customers.csv
│
├── app.py
├── main.py
├── README.md
└── requirements.txt
```

## 📊 Dataset Description

The project uses the Mall Customers dataset.

**Dataset Features:**

- CustomerID – Unique customer identification number.
- Gender – Customer gender.
- Age – Customer age.
- Annual Income (k$) – Annual income of the customer.
- Spending Score (1-100) – Spending behavior score assigned to the customer.

The dataset contains 200 customer records.

## ⚙️ Machine Learning Algorithm

### K-Means Clustering

K-Means is an unsupervised Machine Learning algorithm that groups similar data points into clusters.

In this project, K-Means is applied using two important features:

1. Annual Income (k$)
2. Spending Score (1-100)

### Steps Performed

1. Dataset loading.
2. Data cleaning and preprocessing.
3. Feature selection.
4. Feature scaling using StandardScaler.
5. Finding suitable clusters using the Elbow Method.
6. Evaluating clusters using Silhouette Score.
7. Applying K-Means Clustering.
8. Visualizing customer groups.
9. Generating customer insights.

## 📈 Dashboard Features

The Streamlit dashboard provides the following features:

- Dataset Overview
- Customer Statistics
- Dataset Preview
- Exploratory Data Analysis (EDA)
- Gender Distribution
- Age Distribution
- Annual Income Analysis
- Spending Score Analysis
- Elbow Method Visualization
- Silhouette Score Evaluation
- K-Means Customer Clustering
- Cluster Visualization with Centroids
- Customer Segment Summary
- Business Insights and Recommendations
- Customer Segment Distribution
- Customer Filtering
- Download Segmented Customer Data
- Download Final Analysis Report

## 💡 Business Insights

The project analyzes customer groups using income and spending patterns.

Some useful customer categories include:

- **High Income - High Spending:** Customers with higher income and higher spending scores.
- **High Income - Low Spending:** Customers with higher income but lower spending scores.
- **Low Income - High Spending:** Customers with lower income but higher spending scores.
- **Low Income - Low Spending:** Customers with lower income and lower spending scores.

## 🚀 Installation and Setup

### 1. Open Project Folder

```bash
cd Customer-Segmentation-
```

### 2. Install Required Libraries

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
```

### 3. Run the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

### 4. Open in Browser

```text
http://localhost:8501
```

## 📌 Project Outcome

This project demonstrates how Machine Learning and Data Analytics can be used to understand shopping mall customer behavior.

It provides customer segmentation, interactive visualizations, statistical analysis, and business recommendations through a Streamlit dashboard.

## 🔮 Future Improvements

- Add more customer behavior features.
- Implement additional clustering algorithms.
- Improve customer segmentation accuracy.
- Add interactive customer prediction.
- Deploy the dashboard on Streamlit Community Cloud.

