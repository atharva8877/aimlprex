import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ----------------- Step 1: Load Dataset -----------------

file_path = r"C:\Users\DELL\OneDrive\Desktop\aiml practical exam\aiml data set\House Price Prediction Dataset_11.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found at {file_path}")

data = pd.read_csv(file_path)
print("Dataset loaded successfully!\n")

print("Dataset Info:")
print(data.info(), "\n")

# ----------------- Step 2: Data Cleaning -----------------

if data.isnull().sum().any():
    print("Missing values found — filling with mean for numeric cols and mode for categorical")
    # Fill numeric columns
    numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns
    for col in numeric_cols:
        data[col].fillna(data[col].mean(), inplace=True)
    # Fill categorical columns
    categorical_cols = ['Location', 'Condition', 'Garage']
    for col in categorical_cols:
        data[col].fillna(data[col].mode()[0], inplace=True)

before = len(data)
data.drop_duplicates(inplace=True)
after = len(data)
if before != after:
    print(f"Removed {before - after} duplicate rows.\n")

# ----------------- Step 3: Encoding Categorical Columns -----------------

label_encoders = {}
categorical_cols = ['Location', 'Condition', 'Garage']
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

# ----------------- Step 4: Exploratory Data Analysis -----------------

target = 'Price'

plt.figure(figsize=(8, 5))
sns.histplot(data[target], bins=30, kde=True)
plt.title(f"Distribution of {target}")
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# ----------------- Step 5: Feature Selection -----------------

features = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt', 'Location', 'Condition', 'Garage']
X = data[features]
y = data[target]

# ----------------- Step 6: K-Fold Cross Validation -----------------

kf = KFold(n_splits=5, shuffle=True, random_state=42)

mse_scores = []
mae_scores = []
r2_scores = []

scaler = StandardScaler()

for train_idx, test_idx in kf.split(X):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    mse_scores.append(mean_squared_error(y_test, y_pred))
    mae_scores.append(mean_absolute_error(y_test, y_pred))
    r2_scores.append(r2_score(y_test, y_pred))

print("K-Fold Cross Validation Results:")
print(f"Average MSE: {np.mean(mse_scores):.4f}")
print(f"Average MAE: {np.mean(mae_scores):.4f}")
print(f"Average R2 Score: {np.mean(r2_scores):.4f}")
