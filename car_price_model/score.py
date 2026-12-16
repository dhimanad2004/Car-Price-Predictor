import sys
import warnings
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings('ignore')

# Load dataset
data = pd.read_csv("z_Car.csv")
print("Done with data loading")
print("Python Environment:", sys.executable)

# 1. Extract brand from name and drop name
data["brand"] = data["name"].str.split().str[0]
data.drop(columns=["name"], inplace=True)

# 2. Clean mileage
data["mileage"] = data["mileage"].str.replace(" kmpl", " ", regex=False)
data["mileage"] = data["mileage"].str.replace(" km/kg", " ", regex=False)
data["mileage"] = data["mileage"].astype(float)

# 3. Clean engine
data["engine"] = data["engine"].str.replace("cc", " ", regex=False)
data["engine"] = data["engine"].str.replace("CC", " ", regex=False)
data["engine"] = data["engine"].str.replace(" ", "", regex=False)
data["engine"] = data["engine"].replace("", np.nan).astype(float)

# 4. Clean max_power
data["max_power"] = data["max_power"].str.replace(" bhp", " ", regex=False)
data["max_power"] = data["max_power"].str.replace(".bhp", " ", regex=False)
data["max_power"] = data["max_power"].replace(" ", np.nan).astype(float)

# 5. Clean torque and split into torque(Nm) and torque_at_rpm
data["torque"] = data["torque"].str.replace(" ", "", regex=False)
data["torque"] = data["torque"].str.replace("at", "@", regex=False)
data["torque"] = data["torque"].str.replace("nm", "Nm", regex=False)
data["torque"] = data["torque"].str.replace(",", "", regex=False)
data["torque"] = data["torque"].str.replace("480Nm", "480Nm@", regex=False)

# Drop rows with kgm notation or malformed double '@' values
data = data[~data["torque"].astype(str).str.contains("kgm", na=False)]
data = data[data["torque"] != "48@3000+/-500(NM@rpm)"]

# Split torque column
data[["torque_value", "rpm"]] = data["torque"].str.split("@", expand=True)
data.drop("torque", axis=1, inplace=True)
data.rename(columns={"torque_value": "torque(Nm)", "rpm": "torque_at_rpm"}, inplace=True)

# Clean torque(Nm)
data["torque(Nm)"] = data["torque(Nm)"].apply(lambda x: x if "Nm" in str(x) else np.nan)
data["torque(Nm)"] = data["torque(Nm)"].str.replace("Nm", "", regex=False)
data["torque(Nm)"] = data["torque(Nm)"].replace("400/2000rpm", np.nan).astype(float)

# Clean torque_at_rpm
def rem(x):
    if '-' in str(x):
        return str(x).split('-')[0]
    elif '~' in str(x):
        return str(x).split('~')[0]
    elif x == '':
        return np.nan
    return x

data["torque_at_rpm"] = data["torque_at_rpm"].apply(rem)
data["torque_at_rpm"] = data["torque_at_rpm"].str.replace("rpm", "", regex=False)
data["torque_at_rpm"] = data["torque_at_rpm"].str.replace("RPM", "", regex=False)
data["torque_at_rpm"] = data["torque_at_rpm"].replace(['', '4000+/'], np.nan).astype(float)

print("Done with feature string cleaning")

# 6. Handle missing values (imputed with each column's respective mean/median)
data["mileage"] = data["mileage"].fillna(data["mileage"].mean())
data["engine"] = data["engine"].fillna(data["engine"].median())
data["max_power"] = data["max_power"].fillna(data["max_power"].median())
data["seats"] = data["seats"].fillna(data["seats"].median())
data["torque(Nm)"] = data["torque(Nm)"].fillna(data["torque(Nm)"].median())
data["torque_at_rpm"] = data["torque_at_rpm"].fillna(data["torque_at_rpm"].mean())

# Reset index before concatenating encoded columns
data = data.reset_index(drop=True)

# 7. Categorical Encoding
owner_mapping = {
    "First Owner": 1,
    "Second Owner": 2,
    "Third Owner": 3,
    "Fourth & Above Owner": 4,
    "Fifth": 4,
    "Test Drive Car": 0
}
data["owner"] = data["owner"].map(owner_mapping)

one_hot_column = ['brand', 'fuel', 'seller_type', 'transmission']
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
encoded_data = encoder.fit_transform(data[one_hot_column])
column_name = encoder.get_feature_names_out(one_hot_column)
encoded_df = pd.DataFrame(encoded_data, columns=column_name)

data = data.drop(columns=one_hot_column)
data = pd.concat([data, encoded_df], axis=1)

if "Unnamed: 0" in data.columns:
    data = data.drop(columns=["Unnamed: 0"])

print("Done with preprocessing and encoding")

# 8. Train-Test Split & Standard Scaling
X = data.drop("selling_price", axis=1)
y = data["selling_price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

std_scaler = StandardScaler()
X_train = std_scaler.fit_transform(X_train)
X_test = std_scaler.transform(X_test)

# 9. Model Training & Evaluation
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    results.append({
        "Model": name,
        "MAE": round(mae, 2),
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2 Score": round(r2, 4)
    })

# Display evaluation metrics summary
results_df = pd.DataFrame(results)
print("\n" + "="*65)
print("MODEL EVALUATION METRICS SUMMARY")
print("="*65)
print(results_df.to_string(index=False))
print("="*65)
