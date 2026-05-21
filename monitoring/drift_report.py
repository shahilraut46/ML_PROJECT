# This file generates data drift report using Evidently AI

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sqlalchemy import create_engine
from dotenv import load_dotenv
from urllib.parse import quote_plus
import os

load_dotenv()  # load .env file

from urllib.parse import quote_plus

def get_engine():
    password = quote_plus(os.getenv("DB_PASSWORD"))
    url = (
        f"mysql+pymysql://{os.getenv('DB_USER')}:{password}"
        f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}/{os.getenv('DB_NAME')}"
    )
    return create_engine(url)

def generate_drift_report():
    engine = get_engine()  # get db connection

    # load full transformed data
    df = pd.read_sql("SELECT * FROM online_shoppers", engine)

    # use first 70% as reference (training data)
    reference = df.iloc[:int(len(df) * 0.7)]

    # use last 30% as current (new incoming data)
    current = df.iloc[int(len(df) * 0.7):]

    print(f"Reference size: {len(reference)} rows")  # log reference size
    print(f"Current size: {len(current)} rows")      # log current size

    # create evidently report with data drift preset
    report = Report(metrics=[DataDriftPreset()])

    # run report on reference vs current data
    report.run(reference_data=reference, current_data=current)

    # save report as html file
    os.makedirs('./monitoring', exist_ok=True)  # create monitoring dir if not exists
    report.save('./monitoring/drift_report.html')  # save html report
    print("Drift report saved to ./monitoring/drift_report.html")  # log save

if __name__ == "__main__":
    generate_drift_report()  # run drift report generation


