import pandas as pd
import numpy as np
import joblib
import os
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from scipy.sparse import issparse 


DATA_PATH = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
MODEL_FILENAME = 'churn_model_kaggle.h5'
PREPROCESSOR_FILENAME = 'churn_preprocessor_pipeline_kaggle.joblib'

try:
    df = pd.read_csv(DATA_PATH)
    print(f"1. Successfully loaded data from {DATA_PATH}. Shape: {df.shape}")
except FileNotFoundError:
    print(f"ERROR: Data file not found at {DATA_PATH}. Please download the Telco Customer Churn dataset from Kaggle.")
    exit()

print("\n" + "="*50)
print("2. EDA & CLEANING (Telco-Specific Adjustments)")
print("="*50)

df = df.drop('customerID', axis=1, errors='ignore')


df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

df['TotalCharges'] = df['TotalCharges'].fillna(0)

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
print(f"Churn Distribution (1=Yes, 0=No):\n{df['Churn'].value_counts(normalize=True).round(3)}")


X = df.drop('Churn', axis=1)
y = df['Churn'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

numerical_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(include='object').columns.tolist()

numerical_pipeline = Pipeline([
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline([
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_pipeline, numerical_features),
        ('cat', categorical_pipeline, categorical_features)
    ],
    remainder='passthrough'
)

print("\n3. Fitting Preprocessing Pipeline...")
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)


if issparse(X_train_processed):
    X_train_processed = X_train_processed.toarray()
if issparse(X_test_processed):
    X_test_processed = X_test_processed.toarray()

print("4. Training Keras Model...")
input_dim = X_train_processed.shape[1]

model = Sequential([
    Dense(128, activation='relu', input_shape=(input_dim,)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])


model.fit(X_train_processed, y_train,
          epochs=100,
          batch_size=32,
          validation_split=0.1,
          verbose=0)

print("\n" + "="*50)
print("5. EVALUATION AND ARTIFACT SAVING")
print("="*50)

y_pred_proba = model.predict(X_test_processed).flatten()
auc_score = roc_auc_score(y_test, y_pred_proba)

print(f"Model Trained on Telco Data. Achieved AUC: {auc_score:.4f}")
print(f"   (Target was 88% AUC / 0.88)")

joblib.dump(preprocessor, PREPROCESSOR_FILENAME)
print(f"Preprocessing Pipeline saved to '{PREPROCESSOR_FILENAME}'")

model.save(MODEL_FILENAME)
print(f"Keras model saved to '{MODEL_FILENAME}'")

print("\nPROCESS COMPLETE: The model and preprocessor are now saved and ready for deployment (Phase 2).")
