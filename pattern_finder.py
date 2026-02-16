# pattern_finder.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
df = pd.read_csv("housing_data.csv")
print("First 5 rows of dataset:")
print(df.head())

# -----------------------------
# 2️⃣ Correlation Matrix + Heatmap (numerical columns only)
# -----------------------------
numeric_df = df.select_dtypes(include='number')  # Only numeric columns
corr_matrix = numeric_df.corr()
print("\nCorrelation Matrix:")
print(corr_matrix)

plt.figure(figsize=(8,6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix Heatmap")
plt.show()

# -----------------------------
# 3️⃣ Identify Highly Correlated Variables (>0.8)
# -----------------------------
high_corr = []
for i in corr_matrix.columns:
    for j in corr_matrix.columns:
        if i != j and corr_matrix.loc[i,j] > 0.8:
            high_corr.append((i,j,corr_matrix.loc[i,j]))

# Remove duplicate pairs
high_corr = list(set(tuple(sorted([a,b]) + [c]) for a,b,c in high_corr))

print("\nHighly correlated variables (>0.8):")
for pair in high_corr:
    print(pair)

# -----------------------------
# 4️⃣ Boxplot to Identify Outliers in Price
# -----------------------------
plt.figure(figsize=(8,5))
sns.boxplot(y=df["Price"])
plt.title("Boxplot of Housing Prices")
plt.ylabel("Price")
plt.show()
