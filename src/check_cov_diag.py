
import os
import pandas as pd
import numpy as np

def check_diag():
    cov_path = r"e:\LH\work\Thecode\point\reconstructed_fields_cov.feather"
    if not os.path.exists(cov_path):
        print("Feather file not found.")
        return

    print("Reading first 50 columns to check diagonal...")
    # Read first 50 columns
    columns = [str(i) for i in range(50)]
    try:
        df = pd.read_feather(cov_path, columns=columns)
        # Extract diagonal: df[0][0], df[1][1], ...
        diag = [df.iloc[i, i] for i in range(50)]
        print("First 10 diagonal elements:", diag[:10])
        
        # Check variance of diagonal
        diag_np = np.array(diag)
        print(f"Mean: {np.mean(diag_np)}")
        print(f"Std: {np.std(diag_np)}")
        print(f"Min: {np.min(diag_np)}")
        print(f"Max: {np.max(diag_np)}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check_diag()
