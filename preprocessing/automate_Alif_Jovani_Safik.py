import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

def load_data(path):
    """Load raw dataset"""
    return pd.read_csv(path)

def preprocess_data(df):
    """Cleaning & preprocessing dataset"""
    df = df.copy()
    
    df = df.drop(columns=['id', 'date'], errors='ignore')

    df = df.dropna()

    df = df.drop_duplicates()

    if 'zipcode' in df.columns:
        df['zipcode'] = df['zipcode'].astype(str)
        df = pd.get_dummies(df, columns=['zipcode'], drop_first=True)

    if 'price' in df.columns:
        Q1 = df['price'].quantile(0.25)
        Q3 = df['price'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)]

    if 'price' in df.columns:
        numerical_cols = df.drop(columns=['price']).select_dtypes(include=np.number).columns
        scaler = StandardScaler()
        df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

    return df

def save_data(df, output_path):
    """Simpan hasil preprocessing"""
  
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Hasil preprocessing disimpan di: {output_path}")

if __name__ == "__main__":  
    raw_path = "kc_house_data_raw.csv"
    output_path = "preprocessing/kc_house_preprocessing.csv"

    print(f"Loading data from: {raw_path}")
    print(f"File exists: {os.path.exists(raw_path)}")
    
    data = load_data(raw_path)
    print(f"Data loaded with shape: {data.shape}")
    
    data_prep = preprocess_data(data)
    print(f"Data after preprocessing shape: {data_prep.shape}")
    
    save_data(data_prep, output_path)