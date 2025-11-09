import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ----------------- Step 1: Load Dataset -----------------

file_path = r"C:\Users\DELL\OneDrive\Desktop\aiml practical exam\aiml data set\emails_16_17_18_19.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(f"File not found at {file_path}")

data = pd.read_csv(file_path)
print("Dataset loaded successfully!\n")

print("Dataset Info:")
print(data.info(), "\n")
print(data.head())

# ----------------- Step 2: Class Distribution -----------------

print("Class distribution:")
print(data['Prediction'].value_counts())

plt.figure(figsize=(6,4))
sns.countplot(data['Prediction'])
plt.title("Spam (1) vs Ham (0) Emails Count")
plt.show()

# ----------------- Step 3: Prepare Features and Target -----------------

X = data.drop(['Email No.', 'Prediction'], axis=1)
y = data['Prediction']

# ----------------- Step 4: Train-Test Split -----------------

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

# ----------------- Step 5: Logistic Regression Model Training -----------------

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ----------------- Step 6: Model Evaluation -----------------

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"Accuracy on test set: {acc:.4f}")

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

print("Classification Report:")
print(classification_report(y_test, y_pred))

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=[0,1], yticklabels=[0,1])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')
plt.show()
