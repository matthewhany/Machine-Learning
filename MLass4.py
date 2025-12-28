# ===== 1. تحميل الداتا وتقسيمها =====
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import numpy as np

# تحميل البيانات
data = load_breast_cancer()
X = data.data
y = data.target
feature_names = data.feature_names

# train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===== 2. Decision Tree كامل و Decision Tree pruned (max_depth = 3) =====
# full tree
dt_full = DecisionTreeClassifier(random_state=42)
dt_full.fit(X_train, y_train)

train_acc_full = accuracy_score(y_train, dt_full.predict(X_train))
test_acc_full  = accuracy_score(y_test, dt_full.predict(X_test))

print("=== Decision Tree (full) ===")
print("Train accuracy:", train_acc_full)
print("Test  accuracy:", test_acc_full)
print()

# pruned tree
dt_pruned = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_pruned.fit(X_train, y_train)

train_acc_pruned = accuracy_score(y_train, dt_pruned.predict(X_train))
test_acc_pruned  = accuracy_score(y_test, dt_pruned.predict(X_test))

print("=== Decision Tree (max_depth = 3) ===")
print("Train accuracy:", train_acc_pruned)
print("Test  accuracy:", test_acc_pruned)
print()

# ===== 3. Random Forest (100 trees) =====
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

train_acc_rf = accuracy_score(y_train, rf.predict(X_train))
test_acc_rf  = accuracy_score(y_test, rf.predict(X_test))

print("=== Random Forest (100 trees) ===")
print("Train accuracy:", train_acc_rf)
print("Test  accuracy:", test_acc_rf)
print()

# ===== 4. Gradient Boosting (default) + تغيير الهايبر بارامترز =====
gb_default = GradientBoostingClassifier(random_state=42)
gb_default.fit(X_train, y_train)

train_acc_gb_def = accuracy_score(y_train, gb_default.predict(X_train))
test_acc_gb_def  = accuracy_score(y_test, gb_default.predict(X_test))

print("=== Gradient Boosting (default) ===")
print("Train accuracy:", train_acc_gb_def)
print("Test  accuracy:", test_acc_gb_def)
print()

# تجربة قيم مختلفة لـ learning_rate و n_estimators
learning_rates = [0.01, 0.1]
n_estimators_list = [50, 100, 200]

print("=== Gradient Boosting: hyperparameter combinations ===")
for lr in learning_rates:
    for n_est in n_estimators_list:
        gb = GradientBoostingClassifier(
            learning_rate=lr,
            n_estimators=n_est,
            random_state=42
        )
        gb.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, gb.predict(X_train))
        test_acc  = accuracy_score(y_test, gb.predict(X_test))
        print(f"learning_rate = {lr}, n_estimators = {n_est}")
        print(f"  Train accuracy = {train_acc:.4f}")
        print(f"  Test  accuracy = {test_acc:.4f}")
print()

# ===== 5. Top 5 feature importances لــ Random Forest و Gradient Boosting =====
def print_top_features(model, model_name, k=5):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:k]
    print(f"=== Top {k} features for {model_name} ===")
    for i in indices:
        print(f"{feature_names[i]} : {importances[i]:.4f}")
    print()

# Random Forest
print_top_features(rf, "Random Forest", k=5)

# Gradient Boosting (نستخدم الموديل الـ default)
print_top_features(gb_default, "Gradient Boosting (default)", k=5)