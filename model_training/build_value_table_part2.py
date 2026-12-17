"""
Precomputation for the Part 2 agent (run once, from the project folder):

    python model_training/build_value_table_part2.py

Same dynamic program as the Part 1 value table (run_project_part1_capacity_2026.ipynb),
but for inventory up to 40 instead of 21, because the Part 2 agent also asks
"what would ONE seller holding BOTH our stocks charge?" (the cooperation price),
and combined stock can be as large as 20 + 20 = 40.

It also stores the cut-offs used to split customers into low / mid / high value
groups, so the agent can watch the opponent separately for each group.

Output: agents/helper_files_here/part2_tables.pkl
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd

project_folder = Path(__file__).resolve().parents[1]

PRICE_GRID = np.arange(0, 421.0)   # must match agents/agent_part2.py
HORIZON = 20                       # customers per restock cycle
MAX_INVENTORY = 40                 # both sellers combined, at most 20 + 20
N_CUSTOMERS = 5000                 # subsample of historical customers (speed)

with open(project_folder / 'agents/helper_files_here/purchase_model_hgb.pkl', 'rb') as f:
    model = pickle.load(f)

data = pd.read_csv(project_folder / 'data/train_prices_decisions_2026.csv')
covs = data[['Covariate1', 'Covariate2', 'Covariate3']].sample(N_CUSTOMERS, random_state=0).to_numpy()

# P(buy) for every (customer, price) pair: shape (customers, prices)
features = pd.DataFrame(np.repeat(covs, len(PRICE_GRID), axis=0),
                        columns=['Covariate1', 'Covariate2', 'Covariate3'])
features['price_item'] = np.tile(PRICE_GRID, len(covs))
demand = model.predict_proba(features)[:, 1].reshape(len(covs), len(PRICE_GRID))

# V[t, k]: expected future revenue with t customers already gone in this cycle and k units left
V = np.zeros((HORIZON + 1, MAX_INVENTORY + 1))
for t in range(HORIZON - 1, -1, -1):
    for k in range(1, MAX_INVENTORY + 1):
        rev = demand * (PRICE_GRID + V[t + 1, k - 1]) + (1 - demand) * V[t + 1, k]
        V[t, k] = rev.max(axis=1).mean()   # best price for each customer, then average

# Customer groups by their no-competition, no-capacity best price
static_price = PRICE_GRID[np.argmax(demand * PRICE_GRID, axis=1)]
group_cutoffs = np.quantile(static_price, [1 / 3, 2 / 3])

out = project_folder / 'agents/helper_files_here/part2_tables.pkl'
with open(out, 'wb') as f:
    pickle.dump({'V': V, 'group_cutoffs': group_cutoffs, 'price_grid': PRICE_GRID}, f)

print('Saved', out)
print('V[0, k] for k = 0..40:', V[0].round(0))
print('Group cut-offs (static price):', group_cutoffs)