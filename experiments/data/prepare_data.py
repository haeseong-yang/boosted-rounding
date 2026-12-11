"""Convert the downloaded public datasets (directory given as argv[1]) into numeric arrays in this directory.
Run with:  python3 -I prepare_data.py <download_dir>"""

import sys, os, re, numpy as np
import pandas as pd

src = sys.argv[1]
out = os.path.dirname(os.path.abspath(__file__))

# Housing (scaled), LIBSVM format: 506 x 13, features already scaled to [-1, 1]
rows = []
for line in open(os.path.join(src, "housing", "housing_scale")):
    x = np.zeros(13)
    for tok in line.split()[1:]:
        j, v = tok.split(":")
        x[int(j) - 1] = float(v)
    rows.append(x)
np.save(os.path.join(out, "housing.npy"), np.array(rows))

# Regensburg pediatric appendicitis (UCI 938), preprocessing as in the earlier draft:
# drop columns with > 40 missing values, rows with any missing value, constant columns,
# one-hot encode categoricals (drop first), standardize.
# Deviations (the UCI CSV differs from the file used in the earlier draft, which gave 673 x 28): the three target
# columns are dropped, and one-hot columns of categories with fewer than 5 patients are dropped; otherwise two
# single-patient categories make the design matrix exactly rank deficient.
df = pd.read_csv(os.path.join(src, "regensburg", "data.csv"))
df = df.drop(columns=["Management", "Severity", "Diagnosis"])
df = df.loc[:, df.isna().sum() <= 40].dropna()
df = df.loc[:, df.nunique() > 1]
df = pd.get_dummies(df, drop_first=True).astype(float)
dummies = [c for c in df.columns if set(df[c].unique()) <= {0.0, 1.0}]
df = df.drop(columns=[c for c in dummies if df[c].sum() < 5])
df = df.loc[:, df.std() > 0]
X = ((df - df.mean()) / df.std()).to_numpy()
print("regensburg", X.shape, "rank", np.linalg.matrix_rank(X))
np.save(os.path.join(out, "regensburg.npy"), X)


def gml_edges(path):
    """Read undirected edges from a GML file and return zero-based endpoints and vertex count."""
    txt = open(path).read()
    E = re.findall(r"source\s+(\d+)\s+target\s+(\d+)", txt)
    E = sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in E})
    ids = sorted({v for e in E for v in e})
    pos = {v: i for i, v in enumerate(ids)}
    return np.array([(pos[a], pos[b]) for a, b in E]), len(ids)


for name in ["dolphins", "karate"]:
    E, nv = gml_edges(os.path.join(src, name, name + ".gml"))
    print(name, "vertices", nv, "edges", len(E))
    np.save(os.path.join(out, name + "_edges.npy"), E)
