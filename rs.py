# ============================================================
# Project Title : Restaurant Order Data Analysis and
#                 Customer Preference Insights
# ============================================================

# -----------------------------
# STEP 1: Import Libraries
# -----------------------------
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report

import plotly.express as px

# -----------------------------
# STEP 2: Load Dataset
# -----------------------------
df = pd.read_csv("restaurant_orders.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nDataset Shape:", df.shape)

# -----------------------------
# STEP 3: Export Backup
# -----------------------------
df.to_csv("restaurant_orders_backup.csv", index=False)

# -----------------------------
# STEP 4: Data Cleaning
# -----------------------------

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

df.fillna(df.mean(numeric_only=True), inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Outlier detection
plt.figure(figsize=(6,4))
sns.boxplot(data=df.select_dtypes(include=np.number))
plt.title("Outlier Detection")
plt.show()

# -----------------------------
# STEP 5: Data Transformation
# -----------------------------
scaler = StandardScaler()
numeric_cols = df.select_dtypes(include=np.number).columns
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# -----------------------------
# STEP 6: Descriptive Statistics
# -----------------------------
print("\nDescriptive Statistics:")
print(df.describe())

# -----------------------------
# STEP 7: Basic Visualization
# -----------------------------

# Bar chart
df[numeric_cols].mean().plot(kind="bar", figsize=(7,4))
plt.title("Average Values of Numeric Features")
plt.show()

# Histogram
df[numeric_cols[0]].hist(bins=20)
plt.title("Histogram of Orders")
plt.xlabel(numeric_cols[0])
plt.ylabel("Frequency")
plt.show()

# -----------------------------
# STEP 8: Advanced Visualization
# -----------------------------

# Heatmap
plt.figure(figsize=(8,5))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Pair plot
sns.pairplot(df[numeric_cols])
plt.show()

# -----------------------------
# STEP 9: Interactive Visualization
# -----------------------------
fig = px.bar(
    df,
    x=df.index,
    y=numeric_cols[0],
    title="Interactive Restaurant Orders Analysis"
)
fig.show()

# -----------------------------
# STEP 10: Probability Analysis
# -----------------------------
sns.histplot(df[numeric_cols[0]], kde=True)
plt.title("Probability Distribution")
plt.show()

# -----------------------------
# STEP 11: Classification – KNN
# -----------------------------

# Creating target variable
y = pd.qcut(df[numeric_cols[-1]], q=2, labels=[0,1])
X = df[numeric_cols[:-1]]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

print("\nKNN Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# STEP 12: Clustering – KMeans
# -----------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
df["Cluster"] = kmeans.fit_predict(X)

plt.scatter(
    X.iloc[:,0],
    X.iloc[:,1],
    c=df["Cluster"]
)
plt.xlabel(X.columns[0])
plt.ylabel(X.columns[1])
plt.title("Customer Segmentation using K-Means")
plt.show()

# -----------------------------
# STEP 13: Summary
# -----------------------------
print("\nSummary & Insights:")
print("• Customer order patterns identified")
print("• Popular order trends analyzed")
print("• Customers classified using KNN")
print("• Customer groups created using K-Means")

print("\nProject Completed Successfully")