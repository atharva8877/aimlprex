import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ----------------- Step 1: Load dataset -----------------

file_path = r'C:\Users\DELL\OneDrive\Desktop\aiml practical exam\aiml data set\uber_9 _ 10.csv'

if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found at {file_path}")

data = pd.read_csv(file_path)
print("Dataset loaded successfully!\n")

print("Dataset Info:")
print(data.info(), "\n")

# Handling missing values
if data.isnull().sum().any():
    print("Missing values found — filling with mean")
    data.fillna(data.mean(), inplace=True)

# Removing duplicates
before = len(data)
data.drop_duplicates(inplace=True)
after = len(data)
if before != after:
    print(f"Removed {before - after} duplicate rows.\n")

# ----------------- Step 2: Exploratory Data Analysis with graphs -----------------

target = 'fare_amount'
feature_sample = ['feature1', 'feature2']  # Update with actual numeric features for plotting pairplot

# Distribution plot of target
plt.figure(figsize=(8, 5))
sns.histplot(data[target].sample(5000) if len(data) > 5000 else data[target], bins=30, kde=True)
plt.title(f'Distribution of {target}')
plt.show()

# Pairplot of few features against target, sampling for large data
sns.pairplot(data.sample(1000) if len(data) > 1000 else data, vars=feature_sample + [target], diag_kind='kde')
plt.suptitle('Scatter and Density Plot of Selected Features and Target', y=1.02)
plt.show()

# Correlation heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(data.sample(min(len(data), 5000)).corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# ----------------- Step 3: Feature selection -----------------

features = ['feature1', 'feature2', 'feature3', 'feature4', 'feature5']  # Replace with your actual features
X = data[features]
y = data[target]

# (Remaining steps continue below as before)
# ...
