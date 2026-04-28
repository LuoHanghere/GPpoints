import pandas as pd
import os

files = [
    r"e:\LH\work\Thecode\point\temperature_datain.csv",
    r"e:\LH\work\Thecode\point\temperature_data.csv",
    r"e:\LH\work\Thecode\point\src\reconstruct\outputs\cache\bc_trim_400.xlsx"
]

for f in files:
    try:
        if f.endswith('.csv'):
            df = pd.read_csv(f, header=None)
        else:
            df = pd.read_excel(f, header=None)
        print(f"{f}: {df.shape}")
    except Exception as e:
        print(f"{f}: Failed - {e}")
