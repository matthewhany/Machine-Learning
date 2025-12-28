####Assignments######شيت 3
#السوال الاول

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# تحميل الداتا
data = load_breast_cancer()
X = data.data   # الخصائص
y = data.target # الهدف

# تقسيم البيانات تدريب واختبار
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# عمل Pipeline: Scaling + Logistic Regression
pipeline = Pipeline([
    ('scaler', StandardScaler()),           
    ('logreg', LogisticRegression(random_state=42, max_iter=1000))  
])

# تدريب الموديل
pipeline.fit(X_train, y_train)

# عمل التوقعات
y_pred = pipeline.predict(X_test)

# تقييم الأداء
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=data.target_names)

print(f"Accuracy: {accuracy:.4f}")
print("Confusion Matrix:")
print(cm)
print("Classification Report:")
print(report)
#####السوال التاني#####
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

data = load_breast_cancer()
X = data.data
y = data.target
feature_names = data.feature_names

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(random_state=42, max_iter=1000))
])

pipeline.fit(X, y)

coefficients = pipeline.named_steps['logreg'].coef_[0]

feat_importance = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': coefficients,
    'AbsCoefficient': np.abs(coefficients)
})

feat_importance = feat_importance.sort_values(by='AbsCoefficient', ascending=False)

print("Top 10 Important Features:")
print(feat_importance.head(10))

plt.figure(figsize=(12,6))
plt.barh(feat_importance['Feature'], feat_importance['AbsCoefficient'])
plt.xlabel('Importance (Absolute Coefficient)')
plt.title('Feature Importance for Logistic Regression')
plt.gca().invert_yaxis()
plt.show()
 