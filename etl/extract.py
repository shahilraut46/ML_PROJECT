import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv
from urllib.parse import quote_plus
import os

load_dotenv()

def get_engine():

    user = os.getenv("DB_USER")
    password = quote_plus(os.getenv("DB_PASSWORD"))
    host = os.getenv("DB_HOST")
    port = os.getenv("DB_PORT")
    db = os.getenv("DB_NAME")

    url = f"mysql+pymysql://{user}:{password}@{host}:{port}/{db}"

    print(url)   # check generated URL

    engine = create_engine(url)

    return engine

def extract_data():

    engine = get_engine()

    df = pd.read_sql("SELECT * FROM online_shoppers", engine)

    return df

df = extract_data()

print(df.head())