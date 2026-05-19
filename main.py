import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

# Load dataset
data = pd.read_csv("kc_house_data.csv", sep="\s+")

# Show first 5 rows
print(data.head())

# Select features
features = [
    'bedrooms',
    'bathrooms',
    'sqft_living',
    'floors',
    'waterfront',
    'grade',
    'sqft_above',
    'sqft_basement',
    'yr_built',
    'zipcode'
]

X = data[features]
y = data['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = XGBRegressor()

# Train model
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Check accuracy
error = mean_absolute_error(y_test, predictions)

print("\nAverage Prediction Error:", error)

# Plot graph
plt.figure(figsize=(8,5))
sns.scatterplot(x=y_test, y=predictions)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")

plt.show()