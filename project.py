import numpy as np
import scipy
import pandas as pd
def generate_players(rng, player_cnt, free_draws, mu, var, p_paid, gamemode=0):
    beta = var / mu
    alpha = mu / beta
    players = np.zeros((3, player_cnt), dtype=np.int32) # [[budget], [favorite], [goal number]]
    players_payornot = rng.binomial(n=1, p=p_paid, size=player_cnt)
    players_budget = rng.gamma(shape=alpha, scale=beta, size=player_cnt)
    players[0] = (players_payornot * players_budget).astype(np.int32) + free_draws
    players[1] = rng.integers(0, 10, size=player_cnt)
    k = gamemode.bit_count()
    goals = np.clip(players[0] / (1000 - 200 * k), 1, 6)
    players[2] = goals.astype(np.int32) + rng.binomial(1, goals % 1)
    # print(np.mean(players[0]))
    # print(np.std(players[0]))
    return players

def drawing(rng, players, bound_rarity, bound_character, player_cnt, gamemode):
    pool = np.array(list(range(10)) * 10 + list(range(10, 30)) * 45 + [81925] * 9000, dtype=np.int32)
    budgets_org = players[0]
    favorites = players[1]
    goals = players[2]
    budgets_crt = players[0].copy()
    result = np.zeros((player_cnt, 30), dtype=np.int32)
    last_5stars = np.zeros(player_cnt, dtype=np.int32)
    last_fav = np.zeros(player_cnt, dtype=np.int32)
    active_players = np.flatnonzero(budgets_crt > 0)
    round_ctr = 0
    rarity_pity = gamemode & 1
    character_pity = gamemode & 2
    while active_players.size > 0:
        morethan10 = budgets_crt[active_players] >= 10
        for draw_crt, player_grouped in ((1, active_players[~morethan10]), (10, active_players[morethan10])):
            unlucky = np.ones(player_grouped.shape, dtype=bool) if draw_crt == 10 else None
            for i in range(1, 11):
                if player_grouped.size == 0:
                    break
                round_crt = round_ctr + i
                favorite = favorites[player_grouped]
                draw = rng.integers(0, 10000, size=player_grouped.size, dtype=np.int32)
                draw_results = pool[draw]
                if rarity_pity:
                    due_rarity = (round_crt - last_5stars[player_grouped]) >= bound_rarity
                    draw_results[due_rarity] = draw[due_rarity] % 10
                if character_pity:
                    due_character = (round_crt - last_fav[player_grouped]) >= bound_character
                    draw_results[due_character] = favorite[due_character]
                if unlucky is not None:
                    unlucky &= draw_results == 81925
                    if i == 10:
                        draw_results[unlucky] = 10 + draw[unlucky] % 20
                result_contribute = draw_results != 81925
                result[player_grouped[result_contribute], draw_results[result_contribute]] +=1
                last_5stars[player_grouped[draw_results < 10]] = round_crt
                last_fav[player_grouped[draw_results == favorite]] = round_crt
                if draw_crt == 1 or i == 10:
                    budgets_crt[player_grouped] -= draw_crt
                    player_grouped = player_grouped[(budgets_crt[player_grouped] > 0) & (result[player_grouped, favorite] < goals[player_grouped])]
            if draw_crt == 10:
                active_players = player_grouped
        round_ctr += 10
    return budgets_crt, result

def satisfaction_and_cost(players, budgets_fin, result, free_draws):
    used_cost = np.maximum(players[0] - free_draws - budgets_fin, 0)
    paid_budget = players[0] - free_draws
    scaling = 1 - used_cost / (2 * np.maximum(paid_budget, 1))
    favorites = players[1]
    fav_score = np.array([0, 100, 115, 125, 130, 135, 155])
    five_score = np.array([0, 6, 11, 15, 18, 20, 25])
    valid_results = np.minimum(result, 6)
    five_valid = valid_results[:, :10]
    five_overflow = result[:, :10] - five_valid
    five_satisfaction = five_score[five_valid]
    idx = np.arange(len(favorites))
    five_satisfaction[idx, favorites] = fav_score[five_valid[idx, favorites]]
    satisfaction = five_satisfaction.sum(axis=1)
    satisfaction += five_overflow.sum(axis=1)
    satisfaction += valid_results[:, 10:].sum(axis=1)
    satisfaction = satisfaction * scaling
    return satisfaction, used_cost

def simulation(gamemode, bound_rarity=200, bound_character=1000,
               player_cnt=1000000, free_draws=200, mu=1500,
               var=500000, p_paid=0.5, m=200, c=500000, seed=662):
    '''
    Game mode:
    0: no pity system
    1: rarity pity system
    2: character pity system
    3: both pity system
    '''
    rng = np.random.default_rng(seed)
    cost = c + player_cnt * m
    players = generate_players(rng, player_cnt, free_draws, mu, var, p_paid, gamemode)
    budgets_left, result = drawing(rng, players, bound_rarity, bound_character, player_cnt,gamemode)
    satisfaction, used_cost = satisfaction_and_cost(players, budgets_left, result, free_draws)
    favorites = result[np.arange(player_cnt), players[1]]
    revenue = np.sum(used_cost)
    return {
        'gamemode': gamemode,
        'bound_rarity': bound_rarity,
        'bound_character': bound_character,
        'mean_satisfaction': np.mean(satisfaction),
        'std_satisfaction': np.std(satisfaction),
        'mean_spending': np.mean(used_cost),
        'std_spending': np.std(used_cost),
        'mean_favorites': np.mean(favorites),
        'mean_goals': np.mean(players[2]),
        '1fav_rate': np.mean(favorites >= 1),
        'completion_rate': np.mean(favorites >= players[2]),
        'profit': revenue - cost
    }

if __name__ == '__main__':
    results = [simulation(mode) for mode in range(4)]
    df = pd.DataFrame(results)
    df.to_csv('results.csv', index=False)