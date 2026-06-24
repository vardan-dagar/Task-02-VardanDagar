
# Iris Flower Classification Project


import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("=" * 50)
print("IRIS FLOWER CLASSIFICATION SYSTEM")
print("=" * 50)


# Loading of Dataset


iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["Species"] = iris.target

print("\nDataset Loaded Successfully!")
print(f"Total Samples : {len(df)}")
print(f"Features      : {len(iris.feature_names)}")

print("\nFirst 5 Records:")
print(df.head())


# Featuring & Target Selection


X = iris.data
y = iris.target


# Training and Testing Split


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))


# Model Training


print("\nTraining Decision Tree Model...")

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)

print("Model Training Completed!")


# Predicting


y_pred = model.predict(X_test)


# Evaluating


accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)

print(f"\nAccuracy Score: {accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))


# Sample Predictions


print("\nSample Predictions:")
print("-" * 50)

for i in range(5):
    actual = iris.target_names[y_test[i]]
    predicted = iris.target_names[y_pred[i]]

    print(
        f"Sample {i+1}: "
        f"Actual = {actual:<10} | "
        f"Predicted = {predicted}"
    )


# Confusion Matrix


cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

disp.plot()

plt.title("Confusion Matrix")
plt.show()


# Dataset Visualization


plt.figure(figsize=(8,5))

plt.scatter(
    df["sepal length (cm)"],
    df["petal length (cm)"],
    c=df["Species"]
)

plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.title("Iris Dataset Visualization")

plt.show()

print("\nProject Completed Successfully!")