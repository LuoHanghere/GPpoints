import pandas as pd
import os

files = [
    r"E:\Li\Reconstruction1\True\nodes.csv",
    r"E:\Li\Reconstruction1\True\temperature_data.csv"
]

for f in files:
    if os.path.exists(f):
        print(f"Testing {f}...")
        try:
            df = pd.read_csv(f, header=None, nrows=5)
            print(f"  Success! Shape: {df.shape}")
        except Exception as e:
            print(f"  Failed: {e}")
    else:
        print(f"File not found: {f}")
