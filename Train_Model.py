import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

data = pd.read_csv("Car_Data.csv")

# Encoding

data["fuel"] = data["fuel"].map({
    "Petrol": 0,
    "Diesel": 1
})

data["transmission"] = data["transmission"].map({
    "Manual": 0,
    "Automatic": 1
})

data["owner"] = data["owner"].map({
    "First": 1,
    "Second": 2,
    "Third": 3
})

X = data.drop("selling_price", axis=1)
y = data["selling_price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

joblib.dump(
    model,
    "models/car_price_model.pkl"
)

print("Model Saved Successfully")