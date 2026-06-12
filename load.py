
from pathlib import Path
import pandas as pd


HOME = Path(__file__).parent
DATA_PATH = Path(HOME / "disease_prediction.csv")

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()
df["disease"] = df["disease"].astype(str).str.strip()
df["disease_flag"] = (df["disease"].str.lower() == "yes").astype(int)

print(f"Rows: {df.shape[0]:,}")
print(f"Columns: {df.shape[1]:,}")
print(df.head())