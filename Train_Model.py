import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

data = pd.read_csv("car_data.csv")

data["fuel"] = data["fuel"].map({
    "Petrol": 0,
    "Diesel": 1
})

X = data.drop("selling_price", axis=1)
y = data["selling_price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor()

model.fit(X_train, y_train)

joblib.dump(
    model,
    "models/car_price_model.pkl"
)

print("Model Saved Successfully")