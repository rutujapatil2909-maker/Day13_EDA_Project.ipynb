# eda.py

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis
import numpy as np

# -----------------------------
# Load the Dataset
# -----------------------------
file_name = "housing_data.csv"
df = pd.read_csv(file_name)

print("Dataset Loaded Successfully!\n")
print(df.head())

# -----------------------------
# 1️⃣ Histogram with KDE (Price)
# -----------------------------
plt.figure(figsize=(8, 5))
sns.histplot(df["Price"], kde=True, bins=10)
plt.title("Distribution of Housing Prices")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.show()

# -----------------------------
# 2️⃣ Calculate Skewness & Kurtosis
# -----------------------------
price_skew = skew(df["Price"])
price_kurt = kurtosis(df["Price"])

print("\nStatistical Analysis of Price:")
print("Skewness:", round(price_skew, 3))
print("Kurtosis:", round(price_kurt, 3))

# -----------------------------
# 3️⃣ Count Plot for City
# -----------------------------
plt.figure(figsize=(8, 5))
sns.countplot(x="City", data=df)
plt.title("Count of Houses by City")
plt.xticks(rotation=45)
plt.show()

# -----------------------------
# 4️⃣ Log Transformation (Optional)
# -----------------------------
if price_skew > 1:
    print("\nData is highly skewed. Applying Log Transformation...")
    
    df["Log_Price"] = np.log(df["Price"])
    
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Log_Price"], kde=True, bins=10)
    plt.title("Log-Transformed Price Distribution")
    plt.xlabel("Log Price")
    plt.ylabel("Frequency")
    plt.show()
