# compare_julia_python.py

"""
Automates running the Julia FKRB simulation and Python estimation 100 times,
and compares the resulting weights for consistency within tolerance (1e-6).
After each iteration, prints whether the max difference is within tolerance,
and saves a CSV with columns: iteration and max_diff only.
Assumes the Julia file is named 'FKRB.jl' and uses `--project=.`.
"""

import subprocess
import os
import pandas as pd
import numpy as np
import cvxpy as cp

TOLERANCE = 1e-6
NUM_ITER = 100

# 1. Run the Julia script to generate sim_data.csv and julia_weights.csv
def run_julia():
    script_dir = os.path.dirname(__file__)
    subprocess.run([
        'julia',
        '--project=.',
        'FKRB.jl'
    ], cwd=script_dir, check=True)

# 2. Compute Python weights from sim_data.csv
def compute_python_weights():
    df = pd.read_csv('sim_data.csv')
    def make_grid_points(linear_vars, nonlinear_vars, grid_step=0.05):
        all_vars = list(dict.fromkeys(linear_vars + nonlinear_vars))
        univariate_grid = np.arange(-3, 3 + grid_step, grid_step)
        univariate_grid_reversed = np.arange(3, -3 - grid_step, -grid_step)
        grid = np.tile(univariate_grid.reshape(-1, 1), (1, len(all_vars)))
        grid[:, 1] = univariate_grid_reversed
        return grid

    linear = ['x', 'prices']
    nonlinear = ['x', 'prices']
    grid_points = make_grid_points(linear, nonlinear)

    def logexpratio(X, beta):
        logits = np.exp(X.dot(beta))
        return logits / (1 + logits.sum())

    def generate_regressors(df, grid_points):
        n = df.shape[0]
        G = grid_points.shape[0]
        R = np.zeros((n, G))
        for m in sorted(df['market_ids'].unique()):
            mask = df['market_ids'] == m
            X_m = df.loc[mask, ['x', 'prices']].values
            for i, beta in enumerate(grid_points):
                R[mask, i] = logexpratio(X_m, beta)
        return R

    R = generate_regressors(df, grid_points)
    Y = df['shares'].values

    # Elastic net estimation
    T, G = R.shape
    b = cp.Variable(G)
    gamma = 0.01
    lamb = 1e-6
    obj = (1/T) * cp.sum_squares(R @ b - Y) + gamma * cp.norm1(b) + lamb * cp.sum_squares(b)
    constraints = [b >= 0, cp.sum(b) == 1]
    prob = cp.Problem(cp.Minimize(obj), constraints)
    prob.solve(solver=cp.ECOS, verbose=False)

    return b.value

# 3. Main loop: run both and compare
def main():
    records = []
    for it in range(1, NUM_ITER + 1):
        print(f"Iteration {it}")
        run_julia()
        b_est = compute_python_weights()
        jl_w = pd.read_csv('julia_weights.csv')['weight'].values

        # Compute max difference
        max_diff = np.max(np.abs(b_est - jl_w))

        # Print per-iteration status
        status = "✔" if max_diff <= TOLERANCE else "❌"
        print(f"  {status} max_diff = {max_diff:.2e}")

        # Record only iteration and max_diff
        records.append({
            'iteration': it,
            'max_diff': max_diff
        })

    # Save comparison results with only iteration and max_diff
    comp = pd.DataFrame(records)
    comp.to_csv('comparison_results.csv', index=False)
    print(f"\nResults saved to comparison_results.csv")

if __name__ == '__main__':
    main()

