import pandas as pd
import joblib
import os

print("--- Checking Dataset/hypothyroid.csv ---")
if os.path.exists('Dataset/hypothyroid.csv'):
    df = pd.read_csv('Dataset/hypothyroid.csv')
    print("Columns:", df.columns.tolist())
else:
    print("Dataset/hypothyroid.csv NOT FOUND")

print("\n--- Checking Model/hypothyroid_feature_cols.pkl ---")
if os.path.exists('Model/hypothyroid_feature_cols.pkl'):
    cols = joblib.load('Model/hypothyroid_feature_cols.pkl')
    print("Features:", cols)
else:
    print("Model/hypothyroid_feature_cols.pkl NOT FOUND")

print("\n--- Checking Model/heart_feature_cols.pkl ---")
if os.path.exists('Model/heart_feature_cols.pkl'):
    cols = joblib.load('Model/heart_feature_cols.pkl')
    print("Features:", cols)
else:
    print("Model/heart_feature_cols.pkl NOT FOUND")
