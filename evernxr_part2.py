import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# Step 1: Load the Data
train_file = "train_data.csv"  # Ensure this file exists
test_file = "test_points.csv"  # Ensure this file exists

df = pd.read_csv(train_file)
test_points = pd.read_csv(test_file)

# Step 2: Handle Missing Values and Preprocessing
df["Deaths"] = df["Deaths"].fillna(df["Deaths"].median())
df["Case_Fatality_Ratio"] = df["Case_Fatality_Ratio"].replace([np.inf, -np.inf], np.nan).fillna(df["Case_Fatality_Ratio"].median())

# Calculate Confirmed Cases if missing (Confirmed = Deaths / (CFR / 100))
df["Confirmed_Cases"] = df["Deaths"] / (df["Case_Fatality_Ratio"] / 100)
df["Confirmed_Cases"] = df["Confirmed_Cases"].replace([np.inf, -np.inf], np.nan)

# Drop any remaining NaN values
df = df.dropna()

# Step 3: Define Features (X) and Targets (y)
X = df[["Lat", "Long_"]]
y_deaths = df["Deaths"]
y_confirmed = df["Confirmed_Cases"]

# Step 4: Split Data into Training and Testing Sets
X_train, X_test, y_deaths_train, y_deaths_test = train_test_split(X, y_deaths, test_size=0.2, random_state=42)
X_train_c, X_test_c, y_confirmed_train, y_confirmed_test = train_test_split(X, y_confirmed, test_size=0.2, random_state=42)

# Step 5: Train the RandomForest Models
model_deaths = RandomForestRegressor(random_state=42, n_estimators=100)
model_deaths.fit(X_train, y_deaths_train)

model_confirmed = RandomForestRegressor(random_state=42, n_estimators=100)
model_confirmed.fit(X_train_c, y_confirmed_train)

# Step 6: Make Predictions
test_points["Predicted_Deaths"] = model_deaths.predict(test_points[["Lat", "Long_"]])
test_points["Predicted_Confirmed"] = model_confirmed.predict(test_points[["Lat", "Long_"]])

# Calculate Predicted CFR
test_points["Predicted_CFR"] = (test_points["Predicted_Deaths"] / test_points["Predicted_Confirmed"]) * 100

# Step 7: Evaluate the Model using RMSE (Fix applied)
rmse_deaths = np.sqrt(mean_squared_error(y_deaths_test, model_deaths.predict(X_test)))
rmse_confirmed = np.sqrt(mean_squared_error(y_confirmed_test, model_confirmed.predict(X_test_c)))

print(f"RMSE for Deaths: {rmse_deaths:.4f}")
print(f"RMSE for Confirmed Cases: {rmse_confirmed:.4f}")

# Step 8: Save Predictions to CSV
output_file = "predictions.csv"
test_points.to_csv(output_file, index=False)

print(f"Predictions saved to {output_file}")
print(test_points.head())  # Display the first few rows of the predictions
