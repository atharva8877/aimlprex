import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ----------------- Step 1: Load Dataset -----------------

file_path = r"C:\Users\DELL\OneDrive\Desktop\aiml practical exam\aiml data set\student_performance_dataset_20.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found at {file_path}")

data = pd.read_csv(file_path)
print("Dataset loaded successfully!\n")

print("Dataset Info:")
print(data.info(), "\n")
print(data.head())

# ----------------- Step 2: Data Cleaning -----------------

if data.isnull().sum().any():
    print("Missing values found — filling with mode for categorical, mean for numerical columns.")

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

# ----------------- Step 3: Exploratory Data Analysis -----------------

target = 'Pass_Fail'
cat_cols = [col for col in data.columns if data[col].dtype == 'object' and col != target]

plt.figure(figsize=(8,5))
sns.countplot(data[target])
plt.title(f"Distribution of {target}")
plt.show()

for col in cat_cols:
    plt.figure(figsize=(10,6))
    sns.countplot(x=col, hue=target, data=data)
    plt.title(f"{col} vs {target}")
    plt.xticks(rotation=45)
    plt.show()

# ----------------- Step 4: Encoding Categorical Variables -----------------

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
for col in cat_cols + [target]:
    data[col] = le.fit_transform(data[col])

# ----------------- Step 5: Feature Selection -----------------

features = [col for col in data.columns if col != target]
X = data[features]
y = data[target]

# ----------------- Step 6: Train-Test Split -----------------

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# ----------------- Step 7: Random Forest Classifier -----------------

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ----------------- Step 8: Evaluation -----------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy on test set: {accuracy:.4f}")

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

print("Classification Report:")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
