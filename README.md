# Task 2: Exploratory Data Analysis (EDA) — Titanic Dataset

**Internship:** ElevateLabs AI/ML Internship
**Name:** Manasa Gowri Ramayanapu
**Roll No:** 24261A05R5

## 📌 Objective
Understand the Titanic dataset using descriptive statistics and visualizations, and draw feature-level inferences about survival patterns.

## 🛠 Tools Used
- Python 3
- Pandas (data handling, summary statistics)
- Matplotlib & Seaborn (visualizations)
- NumPy

## 📁 Files in this Repository
| File | Description |
|---|---|
| `eda_titanic.py` | Main EDA script — runs all analysis end-to-end |
| `titanic.csv` | Raw dataset |
| `summary_statistics.csv` | Generated summary stats (mean, median, std, skew, missing values) |
| `plots/histograms.png` | Distribution plots for Age, Fare, SibSp, Parch, Pclass |
| `plots/boxplots.png` | Boxplots for numeric features (outlier detection) |
| `plots/boxplots_bivariate.png` | Age vs Survived, Fare vs Pclass |
| `plots/correlation_heatmap.png` | Correlation matrix of numeric features |
| `plots/pairplot.png` | Pairwise relationships colored by survival |
| `plots/categorical_patterns.png` | Survival counts by Sex, Pclass, Embarked |

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn
python eda_titanic.py
```
All plots will be saved automatically inside the `plots/` folder, and summary statistics will be written to `summary_statistics.csv`.

## 📊 What I Did
1. **Summary statistics** — Computed mean, median, std, min/max, skewness, and missing-value counts for Age, Fare, SibSp, Parch, and Pclass.
2. **Histograms** — Plotted distributions for all numeric features to see shape and spread.
3. **Boxplots** — Univariate boxplots to detect outliers, plus bivariate boxplots (Age vs Survived, Fare vs Pclass).
4. **Correlation matrix & pairplot** — Examined relationships between numeric features and the Survived target.
5. **Categorical pattern plots** — Compared survival counts across Sex, Pclass, and Embarked.

## 🔍 Key Findings / Inferences
- **Missing data:** `Age` has 177 missing values (~20%), `Cabin` has 687 missing (~77%), and `Embarked` has 2 missing — these need imputation or dropping before modeling.
- **Fare is heavily right-skewed** (skew ≈ 4.79) — a small number of passengers paid very high fares, pulling the mean (≈32) well above the median (≈14.5). A handful of extreme outliers (fares > 500) are visible in the boxplot.
- **SibSp and Parch are also right-skewed**, meaning most passengers traveled alone or with very few family members.
- **Age is roughly symmetric** (skew ≈ 0.39), centered around a median of 28.
- **Pclass is slightly left-skewed**, with most passengers in 3rd class (491 of 891).
- **Survival correlates with Pclass and Fare**: higher-fare, 1st-class passengers had noticeably better survival rates than 3rd-class passengers.
- **Sex is a strong survival factor**: the female survival rate is far higher than the male survival rate (visible clearly in the categorical countplot), consistent with the "women and children first" historical accounts.
- **Younger passengers (children) show a somewhat better survival rate**, though Age alone has a fairly weak correlation with Survived compared to Pclass/Fare.
- **No strong multicollinearity** was found among the numeric features (no correlation pair exceeded ~0.55 in magnitude), so all numeric features can reasonably be kept for modeling without major redundancy concerns.

## ❓ Interview Questions & Answers

**1. What is the purpose of EDA?**
EDA (Exploratory Data Analysis) is the process of summarizing and visualizing a dataset before modeling, to understand its structure, spot patterns, detect anomalies/outliers, check assumptions, and decide on data cleaning or feature engineering steps. It helps form hypotheses and avoid mistakes later in the ML pipeline.

**2. How do boxplots help in understanding a dataset?**
Boxplots show the median, interquartile range (IQR), and whiskers of a feature in one view, making it easy to spot outliers (points beyond 1.5×IQR), understand spread/skew, and compare distributions across categories (e.g., Fare across Pclass).

**3. What is correlation and why is it useful?**
Correlation measures the strength and direction of the linear relationship between two numeric variables, ranging from -1 to +1. It's useful for identifying which features move together, spotting redundant (highly correlated) features, and understanding which features might be predictive of the target variable.

**4. How do you detect skewness in data?**
Skewness can be detected numerically using `.skew()` in Pandas (values near 0 = symmetric, positive = right-skewed, negative = left-skewed) or visually using histograms/density plots, where the tail of the distribution leans to one side.

**5. What is multicollinearity?**
Multicollinearity occurs when two or more independent (predictor) features are highly correlated with each other. This can make model coefficients unstable and hard to interpret in linear models, since it becomes difficult to isolate the individual effect of each correlated feature. It's typically checked using a correlation matrix or VIF (Variance Inflation Factor).

**6. What tools do you use for EDA?**
Pandas (data wrangling and statistics), Matplotlib and Seaborn (visualizations: histograms, boxplots, heatmaps, pairplots), and sometimes Plotly for interactive visuals. NumPy supports numerical operations underneath.

**7. Can you explain a time when EDA helped you find a problem?**
While exploring this Titanic dataset, EDA revealed that `Age` had ~20% missing values and `Fare` was heavily right-skewed with extreme outliers (fares above 500). Without checking this through summary statistics and boxplots first, a model trained directly on raw Fare values could have been distorted by these outliers, and the missing Age values could have caused errors or biased imputation if not handled carefully.

**8. What is the role of visualization in ML?**
Visualization makes patterns, trends, and anomalies in data immediately interpretable — something that's much harder to catch from raw numbers alone. It supports better feature selection, helps detect data quality issues (outliers, skew, missing values), and aids in communicating findings and model behavior to others.
