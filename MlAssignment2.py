import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

# 1) قراءة البيانات
df = pd.read_csv(r'D:\Machine learning\employee_salary_data (1).csv')

# 2) اختيار الـ Features والـ Target
X = df[['YearsExperience', 'Age', 'WorkingHoursPerWeek']]
y = df['Salary']

# 3) تقسيم البيانات (70% تدريب - 30% اختبار)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 4) توحيد القيم (Standardization)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ======================
# 5) Linear Regression
# ======================
lin_model = LinearRegression()
lin_model.fit(X_train_scaled, y_train)

y_train_pred_lin = lin_model.predict(X_train_scaled)
y_test_pred_lin = lin_model.predict(X_test_scaled)

train_mse_lin = mean_squared_error(y_train, y_train_pred_lin)
test_mse_lin = mean_squared_error(y_test, y_test_pred_lin)

print("Linear Regression - Training MSE:", train_mse_lin)
print("Linear Regression - Testing MSE:", test_mse_lin)

# ======================
# 6) Ridge Regression
# ======================
ridge = Ridge(alpha=0.1)
ridge.fit(X_train_scaled, y_train)

y_train_pred_ridge = ridge.predict(X_train_scaled)
y_test_pred_ridge = ridge.predict(X_test_scaled)

train_mse_ridge = mean_squared_error(y_train, y_train_pred_ridge)
test_mse_ridge = mean_squared_error(y_test, y_test_pred_ridge)

print("\nRidge Regression - Training MSE:", train_mse_ridge)
print("Ridge Regression - Testing MSE:", test_mse_ridge)

# ======================
# 7) Lasso Regression
# ======================
lasso = Lasso(alpha=0.01, max_iter=10000)
lasso.fit(X_train_scaled, y_train)

y_train_pred_lasso = lasso.predict(X_train_scaled)
y_test_pred_lasso = lasso.predict(X_test_scaled)

train_mse_lasso = mean_squared_error(y_train, y_train_pred_lasso)
test_mse_lasso = mean_squared_error(y_test, y_test_pred_lasso)

print("\nLasso Regression - Training MSE:", train_mse_lasso)
print("Lasso Regression - Testing MSE:", test_mse_lasso)

# ======================
# 8) Visualization (المقارنة بالرسم)
# ======================
models = ['Linear Regression', 'Ridge Regression', 'Lasso Regression']
train_mse_values = [train_mse_lin, train_mse_ridge, train_mse_lasso]
test_mse_values = [test_mse_lin, test_mse_ridge, test_mse_lasso]

x = range(len(models))
plt.figure(figsize=(8,5))

plt.bar(x, train_mse_values, width=0.4, label='Training MSE', color='skyblue', align='center')
plt.bar([i + 0.4 for i in x], test_mse_values, width=0.4, label='Testing MSE', color='orange', align='center')

plt.xticks([i + 0.2 for i in x], models)
plt.xlabel("Model Name")
plt.ylabel("MSE Value")
plt.title("MSE Comparison of Linear, Ridge, and Lasso Regression")
plt.legend()
plt.tight_layout()
plt.show()
