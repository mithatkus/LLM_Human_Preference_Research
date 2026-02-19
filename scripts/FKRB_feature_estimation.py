#!/usr/bin/env python3
"""
FKRB_feature_estimation_scs.py (updated)

Estimate random-coefficients logit mixing weights on your real 33K×23 labeled-feature dataset
using CVXPY + SCS, with tighter tolerances and a post-solve renormalization safeguard.
"""

import pandas as pd
import numpy as np
import cvxpy as cp

# 1) Load feature-labeled data
feat_df = pd.read_csv("feature_labels.csv")

# 2) Load metadata, build numeric pair_id
meta_raw = pd.read_csv("chatbot_arena_conversations.csv", usecols=["winner"])
meta_df = meta_raw.reset_index().rename(columns={"index": "pair_id"})

# 3) Merge on pair_id
df = feat_df.merge(meta_df, on="pair_id")

# 3b) Keep only valid winners 
valid_labels = {"model_a", "model_b", "tie", "tie (bothbad)"}
df = df[df["winner"].isin(valid_labels)].copy()

# 4) Identify feature columns
feature_cols = [c for c in df.columns if c not in ("pair_id", "winner")]
K = len(feature_cols)
print(f"→ Using {K} features")

# 5) Monte Carlo grid: B draws from N(0,1)
B = 500
rng = np.random.default_rng(seed=0)
grid = rng.standard_normal((B, K))  # shape (B, K)

# 6) Build R with log-sum-exp stabilization
def build_R(df, feats, grid):
    pids = df["pair_id"].values
    N, G = len(df), grid.shape[0]
    R = np.zeros((N, G), dtype=np.float64)
    for pid in np.unique(pids):
        mask = (pids == pid)
        Xm = df.loc[mask, feats].values      # (n_m × K)
        V  = Xm @ grid.T                      # (n_m × G)
        Vm = V.max(axis=0, keepdims=True)     # (1 × G)
        E  = np.exp(V - Vm)                   # stable exp
        denom = 1.0 + E.sum(axis=0, keepdims=True)
        R[mask, :] = E / denom                # broadcast back
    return R

R = build_R(df, feature_cols, grid)
print(f"→ Built R: shape {R.shape}")

# 7) Encode Y
Y = df["winner"].map({
    "model_a": 0.0,
    "model_b": 1.0,
    "tie": 0.5,
    "tie (bothbad)": 0.5
}).values
assert not np.isnan(Y).any()

# 8) Set up CVXPY problem
N = R.shape[0]
b = cp.Variable(B, nonneg=True)
gamma, lamb = 0.01, 1e-6

objective = (1/N)*cp.sum_squares(R @ b - Y) \
            + gamma * cp.norm1(b) \
            + lamb  * cp.norm2(b)**2

constraints = [cp.sum(b) == 1]

prob = cp.Problem(cp.Minimize(objective), constraints)

# 9) Solve with SCS using tighter tolerances
prob.solve(
    solver=cp.SCS,
    eps=1e-6,          # tighter tolerance
    max_iters=50000,   # more iterations
    verbose=True
)

if prob.status not in {"optimal", "optimal_inaccurate"}:
    raise RuntimeError(f"SCS failed: status {prob.status}")

b_hat = b.value
# if minor numerical drift, renormalize to sum exactly 1
sum_b = b_hat.sum()
if abs(sum_b - 1.0) > 1e-4:
    raise ValueError(f"Sum of b deviates by {sum_b-1:.2e}")
b_hat /= sum_b

# 10) Save results
out = pd.DataFrame({"weight": b_hat})
for j in range(K):
    out[f"beta_{j+1}"] = grid[:, j]
out.to_csv("real_random_coeffs.csv", index=False)
print("→ real_random_coeffs.csv saved!")
