import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

data = pd.read_csv('parkinsons.data', delimiter=',', encoding='utf-8')

x = data.drop(['name', 'status'], axis=1)
y = data['status']

X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


model = XGBClassifier(
    random_state=42,
    subsample=0.8,
    colsample_bytree=0.8,
)

model.fit(X_train_scaled, y_train)


y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)


print(f"Точность модели: {accuracy * 100:.2f}%")

