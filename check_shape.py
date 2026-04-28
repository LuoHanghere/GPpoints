import pandas as pd

files = [
    r"E:\Li\Reconstruction1\boundary\BoundaryCondition_400.xlsx",
    r"E:\Li\Reconstruction\DataSet\dataset.xlsx",
    r"E:\Li\Reconstruction\boundary\boundary.xlsx"
]

for f in files:
    try:
        df = pd.read_excel(f, header=None)
        print(f"{f}: {df.shape}")
    except Exception as e:
        print(f"{f}: Failed - {e}")
