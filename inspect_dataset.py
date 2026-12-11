
from pathlib import Path
import pandas as pd

file_path = Path("data/raw/irrigation_dataset.xlsx")

if not file_path.exists():
    print("Dataset file not found!")
else:
    df = pd.read_excel(file_path)

    print("Dataset loaded successfully!")
    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head().to_string())

    print("\nMissing values:")
    print(df.isnull().sum().to_string())

    print("\nData types:")
    print(df.dtypes.to_string())
