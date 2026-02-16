# eda_housing.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
import numpy as np


file_name = "housing_data.csv"
df = pd.read_csv(file_name)
print("First 5 rows of dataset:")
print(df.head())


plt.figure(figsize=(8,5))
sns.histplot(df["Price"], kde=True, bins=10)
plt.title("Distribution of Housing Prices")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.show()

# Skewness and Kurtosis
price_skew = skew(df["Price"])
price_kurt = kurtosis(df["Price"])
print("\nPrice Statistics:")
print("Skewness:", round(price_skew, 3))
print("Kurtosis:", round(price_kurt, 3))

# Optional: Log Transformation if skewed
if price_skew > 1:
    print("\nPrice is highly skewed. Applying log transformation...")
    df["Log_Price"] = np.log(df["Price"])
    
    plt.figure(figsize=(8,5))
    sns.histplot(df["Log_Price"], kde=True, bins=10)
    plt.title("Log-Transformed Price Distribution")
    plt.xlabel("Log Price")
    plt.ylabel("Frequency")
    plt.show()


plt.figure(figsize=(8,5))
sns.countplot(x="City", data=df)
plt.title("Count of Houses by City")
plt.xticks(rotation=45)
plt.show()


# 4a. Scatter plot: Area_sqft vs Price
plt.figure(figsize=(8,5))
sns.scatterplot(x="Area_sqft", y="Price", data=df)
plt.title("Price vs. House Size (Area_sqft)")
plt.xlabel("House Size (sqft)")
plt.ylabel("Price")
plt.show()
print("\nObservation: As house size increases, price seems to increase.")

# 4b. Boxplot: Price by City
plt.figure(figsize=(8,5))
sns.boxplot(x="City", y="Price", data=df)
plt.title("House Price Distribution by City")
plt.xlabel("City")
plt.ylabel("Price")
plt.show()
print("Observation: Houses in New York are generally more expensive than other cities.")
