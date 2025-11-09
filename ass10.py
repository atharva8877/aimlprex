import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ----------------- Step 1: Load Dataset and Preprocessing -----------------

file_path = r'C:\Users\DELL\OneDrive\Desktop\aiml practical exam\aiml data set\uber_9 _ 10.csv' 

if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found at {file_path}")

data = pd.read_csv(file_path)
print("Dataset loaded successfully!\n")

print("Dataset Info:")
print(data.info(), "\n")

if data.isnull().sum().any():
    print("Missing values found. Filling missing values with mean.")
    data.fillna(data.mean(), inplace=True)

before = len(data)
data.drop_duplicates(inplace=True)
after = len(data)
if before != after:
    print(f"Removed {before - after} duplicate rows.\n")

# ----------------- Step 2: Exploratory Data Analysis -----------------

target = 'fare_amount'

plt.figure(figsize=(8, 5))
if len(data) > 5000:
    sns.histplot(data[target].sample(5000, random_state=42), bins=30, kde=True)
else:
    sns.histplot(data[target], bins=30, kde=True)
plt.title(f'Distribution of {target}')
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(data.sample(min(len(data), 5000)).corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.show()

# ----------------- Step 3: Feature Selection -----------------

features = ['feature1', 'feature2', 'feature3', 'feature4', 'feature5']  # Update to actual features
X = data[features]
y = data[target]

# ----------------- Step 4: Train-Test Split and Scaling -----------------

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------- Step 5: Linear Regression WITHOUT PCA -----------------

model_no_pca = LinearRegression()
model_no_pca.fit(X_train_scaled, y_train)
y_pred_no_pca = model_no_pca.predict(X_test_scaled)

print("Linear Regression WITHOUT PCA performance:")
print(f"R2 Score: {r2_score(y_test, y_pred_no_pca):.4f}")
print(f"RMSE: {mean_squared_error(y_test, y_pred_no_pca, squared=False):.4f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred_no_pca):.4f}")

# ----------------- Step 6: PCA Transformation -----------------

pca = PCA(n_components=3)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print("Explained Variance Ratio by PCA components:", pca.explained_variance_ratio_)

# ----------------- Step 7: Linear Regression WITH PCA -----------------

model_pca = LinearRegression()
model_pca.fit(X_train_pca, y_train)
y_pred_pca = model_pca.predict(X_test_pca)

print("\nLinear Regression WITH PCA performance:")
print(f"R2 Score: {r2_score(y_test, y_pred_pca):.4f}")
print(f"RMSE: {mean_squared_error(y_test, y_pred_pca, squared=False):.4f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred_pca):.4f}")

# ----------------- Step 8: Visualization -----------------

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_no_pca, alpha=0.5, label='Without PCA')
plt.scatter(y_test, y_pred_pca, alpha=0.5, label='With PCA')
plt.xlabel('Actual Fare Amount')
plt.ylabel('Predicted Fare Amount')
plt.title('Actual vs Predicted Fare Comparison')
plt.legend()
plt.show()
