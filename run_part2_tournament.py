"""
Local Part 2 round-robin: every agent plays every other agent (like the real tournament).

    python run_part2_tournament.py --seeds 2 --T 2500 --workers 4

Only for local testing (uses several processes); not part of the graded agent.
"""
import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import pandas as pd

AGENTS = [
    'agent_part2',                       # ours
    'part2_dummy_nocomp_optimal',        # TA dummy 1: optimal price, ignores competition
    'part2_dummy_alpha',                 # TA dummy 2: optimal price with adaptive alpha
    'part2_dummy_fixed_prices',          # starter dummy: always 40
    'part2_dummy_fixed_prices_adaptive', # starter dummy: 40 * adaptive alpha
    'part2_dummy_undercutter',           # always undercuts by 5%
    'part2_dummy_tft',                   # tit-for-tat at its own fair price
]


def play(args):
    a, b, seed, T = args
    import make_env_2026 as make_env
    from settings import default_params_2
    params = copy.deepcopy(default_params_2)
    params['seed'] = seed
    env, agents = make_env.make_env_agents([a, b], project_part=2, params=params,
                                           first_file='data/datafile1_2026.csv',
                                           second_file='data/datafile2_2026.csv')
    obs = env.get_current_state_customer_to_send_agents()
    secs = [0.0, 0.0]
    for _ in range(T):
        prices = []
        for i, ag in enumerate(agents):
            t0 = time.perf_counter()
            prices.append(ag.action(copy.deepcopy(obs)))
            secs[i] += time.perf_counter() - t0
        obs = env.step(prices)
    # one row per agent in this game
    return [dict(agent=a, opponent=b, seed=seed, rev=env.agent_profits[0] / T, ms=1000 * secs[0] / T),
            dict(agent=b, opponent=a, seed=seed, rev=env.agent_profits[1] / T, ms=1000 * secs[1] / T)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--agents', nargs='+', default=AGENTS)
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--T', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()

    jobs = [(x, y, s, a.T) for x, y in combinations(a.agents, 2) for s in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = pd.DataFrame([row for game in ex.map(play, jobs) for row in game])

    # Matrix: row agent's revenue per customer against each column opponent
    matrix = res.pivot_table(index='agent', columns='opponent', values='rev', aggfunc='mean')
    leaderboard = (res.groupby('agent')
                      .agg(avg_revenue_per_customer=('rev', 'mean'), ms_per_step=('ms', 'mean'))
                      .sort_values('avg_revenue_per_customer', ascending=False))

    pd.set_option('display.width', 250)
    print('LEADERBOARD (average revenue per customer across all games)')
    print(leaderboard.round(2).to_string())
    print('\nHEAD-TO-HEAD (row agent\'s revenue per customer vs. column opponent)')
    print(matrix.round(2).to_string())