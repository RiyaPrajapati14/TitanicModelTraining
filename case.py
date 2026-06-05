# -------------------------------
# Import Libraries
# -------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv(r"d:\cs\CS(APP)\archive\Titanic_train.csv")

# -------------------------------
# Fix Column Names
# -------------------------------
df.columns = df.columns.str.lower()

# -------------------------------
# Check Columns (for safety)
# -------------------------------
print("Columns in dataset:", df.columns)

# If dataset has 'gender', rename it
if 'gender' in df.columns:
    df.rename(columns={'gender': 'sex'}, inplace=True)

# -------------------------------
# Data Cleaning
# -------------------------------
df['age'] = df['age'].fillna(df['age'].median())
df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])
df['fare'] = df['fare'].fillna(df['fare'].median())

# -------------------------------
# Visualization (ALL IN ONE FRAME)
# -------------------------------
sns.set_style("whitegrid")

plt.figure(figsize=(12,10))

# ---- Pie Chart ----
plt.subplot(2,2,1)
survival_counts = df['survived'].value_counts()

plt.pie(survival_counts,
        labels=['Not Survived', 'Survived'],
        autopct='%1.1f%%',
        startangle=90)

plt.title("Survival Distribution")

# ---- Bar Chart (Gender) ----
plt.subplot(2,2,2)
sns.countplot(x='sex', hue='survived', data=df)
plt.title("Survival by Gender")

# ---- Bar Chart (Class) ----
plt.subplot(2,2,3)
sns.countplot(x='pclass', hue='survived', data=df)
plt.title("Class vs Survival")

# ---- Age Histogram ----
plt.subplot(2,2,4)
sns.histplot(df['age'], bins=20, kde=True)
plt.title("Age Distribution")

plt.tight_layout()
plt.show()

# -------------------------------
# Convert Categorical to Numeric (for ML)
# -------------------------------
df['sex'] = df['sex'].map({'male': 0, 'female': 1})
df['embarked'] = df['embarked'].map({'S': 0, 'C': 1, 'Q': 2})

# -------------------------------
# Features and Target
# -------------------------------
X = df[['pclass', 'sex', 'age', 'fare', 'embarked']]
y = df['survived']

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Model Training
# -------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# -------------------------------
# Prediction
# -------------------------------
y_pred = model.predict(X_test)

# -------------------------------
# Evaluation
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# Confusion Matrix
# -------------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            linewidths=1,
            linecolor='black')

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.xticks([0.5, 1.5], ['Not Survived', 'Survived'])
plt.yticks([0.5, 1.5], ['Not Survived', 'Survived'], rotation=0)

plt.show()

# -------------------------------
# Sample Prediction
# -------------------------------
# Format: [pclass, sex, age, fare, embarked]
new_passenger = [[3, 0, 22, 7.25, 0]]

prediction = model.predict(new_passenger)

if prediction[0] == 1:
    print("\nPrediction: Passenger Survived")
else:
    print("\nPrediction: Passenger Did NOT Survive")