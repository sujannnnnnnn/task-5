# tree_models.py
# Decision Tree & Random Forest on Heart Disease Dataset
# -------------------------------------------

# 📦 Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import graphviz

# 1️⃣ Load Dataset
df = pd.read_csv("heart.csv")
print("\n✅ Dataset Loaded!")
print(df.head(), "\n")
print("Shape:", df.shape)

# 2️⃣ Split into Features & Target
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training samples: {X_train.shape[0]} | Testing samples: {X_test.shape[0]}")

# 3️⃣ Decision Tree Classifier
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)
print("\n🌳 Decision Tree Results")
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))

# 4️⃣ Visualize the Decision Tree
dot_data = export_graphviz(
    dt, out_file=None,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True, rounded=True, special_characters=True
)
graph = graphviz.Source(dot_data)
graph.render("decision_tree")      # Saves as decision_tree.pdf
print("📁 Decision tree visualization saved as 'decision_tree.pdf'")

# 5️⃣ Control Tree Depth to Reduce Overfitting
dt_depth3 = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_depth3.fit(X_train, y_train)
y_pred_depth3 = dt_depth3.predict(X_test)

print("\n🌳 Decision Tree (max_depth=3)")
print("Accuracy:", accuracy_score(y_test, y_pred_depth3))

# 6️⃣ Random Forest Classifier
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("\n🌲 Random Forest Results")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# 7️⃣ Feature Importances
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

print("\n⭐ Feature Importances:")
for i in indices:
    print(f"{X.columns[i]}: {importances[i]:.4f}")

# Plot Feature Importances
plt.figure(figsize=(10,5))
plt.bar(range(X.shape[1]), importances[indices])
plt.xticks(range(X.shape[1]), X.columns[indices], rotation=45)
plt.ylabel("Importance")
plt.title("Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importances.png")
plt.show()
print("📁 Feature importances saved as 'feature_importances.png'")

# 8️⃣ Cross-Validation
cv_scores_dt = cross_val_score(dt, X, y, cv=5)
cv_scores_rf = cross_val_score(rf, X, y, cv=5)

print("\n🔁 Cross-Validation Results")
print("Decision Tree CV Accuracy:", cv_scores_dt.mean())
print("Random Forest CV Accuracy:", cv_scores_rf.mean())

print("\n✅ All tasks completed successfully!")
