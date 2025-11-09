# Problem Statement:
# 12. Build a Linear Regression model from scratch to predict students’ final exam scores
# based on their study hours. Implement all computations manually (without using built-in
# regression libraries) — including parameter estimation, prediction, and model evaluation
# using Mean Squared Error (MSE) and R2 Score.

import pandas as pd
import matplotlib.pyplot as plt
import os

# ----------------- Step 1: Loading and doing Preprocessing of Dataset -----------------

file_path = r"C:\Users\DELL\OneDrive\Desktop\student_scores.csv"

# Checking if file exists or not
if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found at {file_path}")

# Loading dataset
data = pd.read_csv(file_path)
print(" Dataset loaded successfully!\n")

# Displaying basic info from the loaded dataset
print("Dataset Info:")
print(data.info(), "\n")

# Handling missing values from the loaded dataset
if data.isnull().sum().any():
    print(" Missing values found — filling with mean...")
    data = data.fillna(data.mean())

# Now removing duplicates.. from the loaded dataset
before = len(data)
data = data.drop_duplicates()
after = len(data)
if before != after:
    print(f" Removed {before - after} duplicate rows.\n")

# ----------------- Step 2: Extract Features and Target -----------------
X = data["Hours"].tolist()
Y = data["Scores"].tolist()


# ----------------- Step 3: Helper Functions -----------------

# Mean
def mean(values):
    return sum(values) / len(values)

# Linear Regression: calculate slope (m) and intercept (c)
def linear_regression(X, Y):
    n = len(X)
    sum_x = sum(X)
    sum_y = sum(Y)
    sum_xy = sum([X[i] * Y[i] for i in range(n)])
    sum_x2 = sum([x ** 2 for x in X])

    m = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x ** 2)
    c = (sum_y - m * sum_x) / n
    return m, c

# Predict
def predict(X, m, c):
    return [m * x + c for x in X]

# Mean Squared Error
def mean_squared_error(y_true, y_pred):
    return sum([(y_true[i] - y_pred[i]) ** 2 for i in range(len(y_true))]) / len(y_true)

# R² Score
def r2_score(y_true, y_pred):
    mean_y = mean(y_true)
    ss_total = sum([(y - mean_y) ** 2 for y in y_true])
    ss_res = sum([(y_true[i] - y_pred[i]) ** 2 for i in range(len(y_true))])
    return 1 - (ss_res / ss_total)


# ----------------- Step 4: Train the Model -----------------
m, c = linear_regression(X, Y)
print(" Linear Regression Model (from scratch):")
print(f"Slope (m): {m:.4f}")
print(f"Intercept (c): {c:.4f}")

# ----------------- Step 5: Make Predictions -----------------
y_pred = predict(X, m, c)

# ----------------- Step 6: Evaluate Model -----------------
mse = mean_squared_error(Y, y_pred)
r2 = r2_score(Y, y_pred)

print("\n Model Evaluation:")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R² Score: {r2:.4f}")

# ----------------- Step 7: Predict for new data -----------------
new_hours = 9.25
predicted_score = m * new_hours + c
print(f"\n Predicted score for {new_hours} study hours = {predicted_score:.2f}")

# ----------------- Step 8: Visualization -----------------
plt.scatter(X, Y, color='blue', label='Actual Scores')
plt.plot(X, y_pred, color='red', label='Regression Line')
plt.xlabel('Study Hours')
plt.ylabel('Scores')
plt.title('Study Hours vs Exam Scores (Manual Linear Regression)')
plt.legend()
plt.show()
