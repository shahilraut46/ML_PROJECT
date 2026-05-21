# This file handles feature scaling, selection, class imbalance and model training

import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import pickle
from dotenv import load_dotenv
import os

load_dotenv()

def get_pg_engine():
    url = (
        f"postgresql+psycopg2://{os.getenv('PG_USER')}:{os.getenv('PG_PASSWORD')}"
        f"@{os.getenv('PG_HOST')}:{os.getenv('PG_PORT')}/{os.getenv('PG_NAME')}"
    )
    return create_engine(url)

def load_transformed_data():
    engine = get_pg_engine()
    df = pd.read_sql("SELECT * FROM transformed_shoppers", engine)
    print(f"Loaded {len(df)} rows from PostgreSQL warehouse")
    return df

def preprocess(df):
    X = df.drop('Revenue', axis=1)
    y = df['Revenue']

    print(f"Before SMOTE — Revenue 0: {(y==0).sum()}, Revenue 1: {(y==1).sum()}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    selector = SelectKBest(score_func=f_classif, k=10)
    X_selected = selector.fit_transform(X_scaled, y)

    selected_features = X.columns[selector.get_support()].tolist()
    print(f"Selected Features: {selected_features}")

    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_selected, y)

    print(f"After SMOTE — Revenue 0: {(y_resampled==0).sum()}, Revenue 1: {(y_resampled==1).sum()}")

    with open('./ml/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    with open('./ml/selector.pkl', 'wb') as f:
        pickle.dump(selector, f)

    with open('./ml/selected_features.pkl', 'wb') as f:
        pickle.dump(selected_features, f)

    print("Scaler, Selector saved to ./ml/")
    return X_resampled, y_resampled

def train():
    df = load_transformed_data()
    X, y = preprocess(df)
    print(f"Final shape after preprocessing: {X.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    with open('./ml/model.pkl', 'wb') as f:
        pickle.dump(model, f)

    print("Model saved successfully")

if __name__ == "__main__":
    train()