import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ----------------- Step 1: Load Dataset -----------------

file_path = r"C:\Users\DELL\OneDrive\Desktop\aiml practical exam\aiml data set\Breast Cancer Wisconsin (Diagnostic)_21.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found at {file_path}")

data = pd.read_csv(file_path)
print("Dataset loaded successfully!\n")

print("Dataset Info:")
print(data.info(), "\n")
print(data.head())

# ----------------- Step 2: Data Cleaning -----------------

if data.isnull().sum().any():
    print("Missing values found — filling with mean or mode accordingly")

    for column in data.columns:
        if data[column].dtype == 'object':
            data[column].fillna(data[column].mode()[0], inplace=True)
        else:
            data[column].fillna(data[column].mean(), inplace=True)

before = len(data)
data.drop_duplicates(inplace=True)
after = len(data)
if before != after:
    print(f"Removed {before - after} duplicate rows.\n")

# ----------------- Step 3: Explore Data -----------------

target = 'diagnosis'  # Adjust based on dataset label column

plt.figure(figsize=(6,4))
sns.countplot(data[target])
plt.title(f"Distribution of {target}")
plt.show()

# ----------------- Step 4: Encoding Categorical Variables -----------------

le = LabelEncoder()
data[target] = le.fit_transform(data[target])  # Typically benign/malignant to 0/1

# ----------------- Step 5: Split Features and Target -----------------

features = [col for col in data.columns if col != target and col != 'id']  # Exclude id if exists
X = data[features]
y = data[target]

# ----------------- Step 6: Train-Test Split -----------------

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# ----------------- Step 7: Feature Scaling -----------------

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------- Step 8: Model Training -----------------

model = SVC(kernel='linear', random_state=42)
model.fit(X_train_scaled, y_train)

# ----------------- Step 9: Model Evaluation -----------------

y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy on test set: {accuracy:.4f}")

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

print("Classification Report:")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
