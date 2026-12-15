"""Print, as JSON, the most frequently chosen tuned configuration per method of a finished tuned run
(used to fix hyper-parameters for the graph-noise sweep and the ensemble-size curve).

  python scripts/modal_config.py results/synthetic_binary/per_dataset_metrics.csv
"""
import json
import sys

import pandas as pd

df = pd.read_csv(sys.argv[1])
out = {}
for m, g in df.groupby("method"):
    cols = [c for c in g.columns if c.startswith("tuned_") and g[c].notna().any()]
    if not cols or m == "gnn_gate":
        continue
    key = g[cols].astype(str).agg("|".join, axis=1)
    top = g.loc[key == key.value_counts().index[0], cols].iloc[0]
    out[m] = {c[len("tuned_"):]: (int(v) if c.endswith("hidden") else float(v)) for c, v in top.items()}
print(json.dumps(out))
