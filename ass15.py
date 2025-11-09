import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ----------------- Step 1: Create Sample Dataset -----------------

data_dict = {
    'Year': [2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019],
    'Mileage': [50000, 40000, 30000, 25000, 20000, 15000, 12000, 11000, 9000, 8000],
    'Engine_Size': [2.0, 2.2, 2.4, 2.5, 2.7, 3.0, 3.2, 3.3, 3.5, 3.7],
    'Horsepower': [150, 160, 170, 180, 190, 200, 210, 220, 230, 240],
    'Price': [15000, 16000, 17000, 18000, 19000, 21000, 22000, 23000, 24000, 25000]
}

data = pd.DataFrame(data_dict)
print("Sample dataset created successfully!\n")

print(data.head())

# ----------------- Step 2: Exploratory Data Analysis -----------------

target = 'Price'
features = ['Year', 'Mileage', 'Engine_Size', 'Horsepower']

plt.figure(figsize=(8, 5))
sns.histplot(data[target], bins=10, kde=True)
plt.title(f'Distribution of {target}')
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(data[features + [target]].corr(), annot=True, cmap='coolwarm')
plt.title("Feature and Target Correlation Heatmap")
plt.show()

# ----------------- Step 3: Feature selection -----------------

X = data[features]
y = data[target]

# ----------------- Step 4: K-Fold Cross Validation -----------------

kf = KFold(n_splits=3, shuffle=True, random_state=42) # Reduced folds due to small data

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

print("K-Fold Cross Validation Results on Sample Data:")
print(f"Average MSE: {np.mean(mse_scores):.4f}")
print(f"Average MAE: {np.mean(mae_scores):.4f}")
print(f"Average R2 Score: {np.mean(r2_scores):.4f}")
