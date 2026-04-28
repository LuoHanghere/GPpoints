import pandas as pd
import os

files = [
    r"E:\Li\Reconstruction1\DataSet\dataset.xlsx",
    r"E:\Li\Reconstruction\DataSet\dataset.xlsx",
    r"E:\Li\Reconstruction1\boundary\BoundaryCondition_400.xlsx",
    r"E:\Li\Reconstruction\boundary\boundary.xlsx"
]

for f in files:
    if os.path.exists(f):
        print(f"Testing {f}...")
        try:
            df = pd.read_excel(f, header=None, nrows=5)
            print(f"  Success! Shape: {df.shape}")
        except Exception as e:
            print(f"  Failed: {e}")
    else:
        print(f"File not found: {f}")
