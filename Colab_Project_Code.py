print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())

import pandas as pd

df = pd.read_parquet('/content/data.parquet')

print(df.head())
print(df.shape)
print(df.columns.tolist())

import pandas as pd

df = pd.read_parquet('/content/data.parquet')

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())

import pandas as pd

df = pd.read_parquet('/content/data.parquet')

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())
X = df.drop('Price', axis=1)
y = df['Price']

print(X.shape)
print(y.shape)

import pandas as pd

df = pd.read_parquet('/content/data.parquet')

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())
X = df.drop('Price', axis=1)
y = df['Price']

print(X.shape)
print(y.shape)
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        X[col] = le.fit_transform(X[col].astype(str))

print(X.head())
print(X.dtypes)

import pandas as pd

df = pd.read_parquet('/content/data.parquet')

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())
X = df.drop('Price', axis=1)
y = df['Price']

print(X.shape)
print(y.shape)
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        X[col] = le.fit_transform(X[col].astype(str))

print(X.head())
print(X.dtypes)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape)
print(X_test.shape)

import pandas as pd

df = pd.read_parquet('/content/data.parquet')

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())
X = df.drop('Price', axis=1)
y = df['Price']

print(X.shape)
print(y.shape)
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        X[col] = le.fit_transform(X[col].astype(str))

print(X.head())
print(X.dtypes)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape)
print(X_test.shape)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Model trained successfully!")

import pandas as pd

df = pd.read_parquet('/content/data.parquet')

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())
X = df.drop('Price', axis=1)
y = df['Price']

print(X.shape)
print(y.shape)
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        X[col] = le.fit_transform(X[col].astype(str))

print(X.head())
print(X.dtypes)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape)
print(X_test.shape)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Model trained successfully!")
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

import pandas as pd

df = pd.read_parquet('/content/data.parquet')

print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.dtypes)
print(df.isnull().sum())
X = df.drop('Price', axis=1)
y = df['Price']

print(X.shape)
print(y.shape)
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in X.columns:
    if X[col].dtype == 'object' or X[col].dtype.name == 'category':
        X[col] = le.fit_transform(X[col].astype(str))

print(X.head())
print(X.dtypes)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape)
print(X_test.shape)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Model trained successfully!")
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))
from sklearn.ensemble import RandomForestRegressor

model_rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model_rf.fit(X_train, y_train)

y_pred_rf = model_rf.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred_rf))
print("MAE:", mean_absolute_error(y_test, y_pred_rf))

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

model_rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model_rf.fit(X_train, y_train)

y_pred_rf = model_rf.predict(X_test)

print("R2 Score:", r2_score(y_test, y_pred_rf))
print("MAE:", mean_absolute_error(y_test, y_pred_rf))

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred_rf, alpha=0.5)
plt.xlabel("Actual Car Price (PKR)")
plt.ylabel("Predicted Car Price (PKR)")
plt.title("Actual vs Predicted Car Prices")
plt.show()

import joblib
from sklearn.preprocessing import LabelEncoder

encoders = {}

for col in df.columns:
    if col != 'Price' and (
        df[col].dtype == 'object' or df[col].dtype.name == 'category'
    ):
        le = LabelEncoder()
        le.fit(df[col].astype(str))
        encoders[col] = le

joblib.dump(
    {'model': model_rf, 'encoders': encoders},
    'car_price_model.pkl'
)

print("Model saved successfully!")

from google.colab import files

files.download('car_price_model.pkl')

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
import joblib

knn_model = make_pipeline(
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=5, n_jobs=-1)
)

knn_model.fit(X_train, y_train)

joblib.dump(
    {'model': knn_model, 'encoders': encoders},
    'KNNmodel.pkl'
)

print("KNNmodel saved successfully!")

from google.colab import files
files.download('KNNmodel.pkl')

import joblib

joblib.dump(
    {'model': knn_model, 'encoders': encoders},
    'KNNmodel.pkl',
    compress=3
)

print("Compressed KNN model saved!")