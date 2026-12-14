import pandas as pd
from pathlib import Path

df = pd.read_csv("data/tilt/tilt_manual.csv")
valid = {p.name for p in Path("data/local_ph/valid/images").iterdir()}
test = {p.name for p in Path("data/local_ph/test/images").iterdir()}

print("rows:", len(df), "| images:", df.file.nunique())
print("in valid:", df.file.isin(valid).sum(), "| in test:", df.file.isin(test).sum(),
      "| in neither:", (~df.file.isin(valid | test)).sum())