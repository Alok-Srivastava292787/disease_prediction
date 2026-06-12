import pandas as pd
from tabulate import tabulate

def audit_data(df):
    audit = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_rate": df.isna().mean(),
            "unique_values": df.nunique(dropna=False),
        }
    )

    class_balance = (
        df["disease"]
        .value_counts()
        .rename_axis("disease")
        .reset_index(name="rows")
    )
    class_balance["rate"] = class_balance["rows"] / len(df)

    print(f"Duplicate rows: {df.duplicated().sum():,}")
    print(tabulate(audit, headers="keys", tablefmt="grid"))
    print(tabulate(class_balance, headers="keys", tablefmt="grid"))

    return audit, class_balance