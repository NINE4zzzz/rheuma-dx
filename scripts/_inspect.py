"""Temporary dataset inspection script."""
import pandas as pd

PATH = "data/raw/Rheumatic and Autoimmune Disease Dataset.xlsx"
xl = pd.ExcelFile(PATH)
print("SHEETS:", xl.sheet_names)
df = pd.read_excel(PATH, sheet_name="Sheet1")
print("\nSHAPE:", df.shape)
print("\nCOLUMNS:", list(df.columns))
print("\nDTYPES:\n", df.dtypes)
print("\nHEAD:\n", df.head(8).to_string())
print("\nTAIL:\n", df.tail(3).to_string())
print("\nMISSING COUNT:\n", df.isna().sum().to_string())
print("\nMISSING %:\n", (df.isna().mean() * 100).round(2).to_string())
print("\nTARGET COUNTS:")
target = df.columns[-1]
print(df[target].value_counts(dropna=False).to_string())
print("\nUNIQUE VALUES PER COLUMN:")
for c in df.columns:
    vals = df[c].dropna().unique()
    print(f"{c}: n_unique={len(vals)} -> {vals[:12]}")
print("\nDESCRIBE NUMERIC:\n", df.describe().T.to_string())
print("\nDUPLICATES:", df.duplicated().sum())
