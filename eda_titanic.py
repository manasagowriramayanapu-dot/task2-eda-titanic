"""
Task 2: Exploratory Data Analysis (EDA) on the Titanic Dataset
Author: Manasa Gowri Ramayanapu
Internship: ElevateLabs AI/ML Internship

This script performs:
1. Summary statistics
2. Histograms and boxplots for numeric features
3. Correlation matrix and pairplot
4. Pattern/anomaly identification
5. Feature-level inferences (printed as comments/markdown in README)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------
sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
OUT_DIR = "plots"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv("titanic.csv")
print("Dataset shape:", df.shape)
print(df.head(), "\n")

numeric_cols = ["Age", "Fare", "SibSp", "Parch", "Pclass"]

# ---------------------------------------------------------
# 1. Summary statistics
# ---------------------------------------------------------
print("=" * 60)
print("SUMMARY STATISTICS (numeric columns)")
print("=" * 60)
summary = df[numeric_cols].describe().T
summary["median"] = df[numeric_cols].median()
summary["skew"] = df[numeric_cols].skew()
summary["missing"] = df[numeric_cols].isnull().sum()
print(summary, "\n")
summary.to_csv("summary_statistics.csv")

print("=" * 60)
print("CATEGORICAL VALUE COUNTS")
print("=" * 60)
for col in ["Survived", "Pclass", "Sex", "Embarked"]:
    print(f"\n{col}:\n{df[col].value_counts(dropna=False)}")

print("\nMissing values per column:\n", df.isnull().sum())

# ---------------------------------------------------------
# 2. Histograms for numeric features
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()
for i, col in enumerate(numeric_cols):
    sns.histplot(df[col].dropna(), kde=True, ax=axes[i], color="steelblue")
    axes[i].set_title(f"Distribution of {col}")
axes[-1].axis("off")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/histograms.png")
plt.close()

# ---------------------------------------------------------
# 3. Boxplots for numeric features (outlier detection)
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()
for i, col in enumerate(numeric_cols):
    sns.boxplot(y=df[col], ax=axes[i], color="salmon")
    axes[i].set_title(f"Boxplot of {col}")
axes[-1].axis("off")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/boxplots.png")
plt.close()

# Boxplot: Age vs Survived, Fare vs Pclass (bivariate)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.boxplot(x="Survived", y="Age", data=df, ax=axes[0], palette="Set2")
axes[0].set_title("Age vs Survived")
sns.boxplot(x="Pclass", y="Fare", data=df, ax=axes[1], palette="Set2")
axes[1].set_title("Fare vs Pclass")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/boxplots_bivariate.png")
plt.close()

# ---------------------------------------------------------
# 4. Correlation matrix (heatmap)
# ---------------------------------------------------------
corr_cols = numeric_cols + ["Survived"]
corr = df[corr_cols].corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/correlation_heatmap.png")
plt.close()

# ---------------------------------------------------------
# 5. Pairplot
# ---------------------------------------------------------
pair_df = df[corr_cols].dropna()
pp = sns.pairplot(pair_df, hue="Survived", palette="husl", diag_kind="kde")
pp.fig.suptitle("Pairplot of Numeric Features by Survival", y=1.02)
pp.savefig(f"{OUT_DIR}/pairplot.png")
plt.close()

# ---------------------------------------------------------
# 6. Extra pattern plots (categorical relationships)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
sns.countplot(x="Survived", hue="Sex", data=df, ax=axes[0])
axes[0].set_title("Survival Count by Sex")
sns.countplot(x="Survived", hue="Pclass", data=df, ax=axes[1])
axes[1].set_title("Survival Count by Pclass")
sns.countplot(x="Embarked", hue="Survived", data=df, ax=axes[2])
axes[2].set_title("Survival Count by Embarked")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/categorical_patterns.png")
plt.close()

# ---------------------------------------------------------
# 7. Skewness report
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("SKEWNESS REPORT")
print("=" * 60)
for col in numeric_cols:
    sk = df[col].skew()
    direction = "right-skewed" if sk > 0.5 else ("left-skewed" if sk < -0.5 else "approximately symmetric")
    print(f"{col}: skew={sk:.2f} -> {direction}")

print("\nAll plots saved in the 'plots/' folder.")
print("Summary statistics saved as 'summary_statistics.csv'.")
