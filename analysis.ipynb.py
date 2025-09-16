import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# -------------------------
# Task 1: Load and Explore Dataset
# -------------------------

try:
    # Load Iris dataset from sklearn
    iris_data = load_iris(as_frame=True)
    df = iris_data.frame
    df.rename(columns={"target": "species"}, inplace=True)
    df["species"] = df["species"].map(dict(enumerate(iris_data.target_names)))
    
    print("Dataset loaded successfully!\n")
except Exception as e:
    print("Error loading dataset:", e)

# Display first rows
print("First 5 rows of dataset:")
print(df.head())

# Dataset info
print("\nDataset Info:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# No missing values in Iris, but if there were:
# df = df.dropna() or df.fillna(df.mean())

# -------------------------
# Task 2: Basic Data Analysis
# -------------------------

# Descriptive statistics
print("\nDescriptive Statistics:")
print(df.describe())

# Group by species and compute mean of numerical features
print("\nMean values grouped by species:")
print(df.groupby("species").mean())

# Observations:
# - Setosa flowers tend to have the smallest petal length/width.
# - Virginica flowers generally have the largest dimensions.

# -------------------------
# Task 3: Data Visualization
# -------------------------

sns.set(style="whitegrid")

# 1. Line chart (example: cumulative sum of petal length)
df_sorted = df.sort_values(by="petal length (cm)")
plt.figure(figsize=(8,5))
plt.plot(df_sorted.index, df_sorted["petal length (cm)"].cumsum(), label="Cumulative Petal Length")
plt.title("Line Chart: Cumulative Petal Length")
plt.xlabel("Index")
plt.ylabel("Cumulative Petal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart (average petal length per species)
plt.figure(figsize=(8,5))
df.groupby("species")["petal length (cm)"].mean().plot(kind="bar", color=["skyblue","lightgreen","salmon"])
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# 3. Histogram (distribution of sepal length)
plt.figure(figsize=(8,5))
plt.hist(df["sepal length (cm)"], bins=15, color="lightblue", edgecolor="black")
plt.title("Histogram of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot (sepal length vs petal length)
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

# -------------------------
# Findings/Observations
# -------------------------
# 1. Setosa species generally have the smallest petals.
# 2. Virginica has the largest petal and sepal dimensions.
# 3. Versicolor species fall in between Setosa and Virginica in size.
# 4. There is a positive correlation between sepal length and petal length.
