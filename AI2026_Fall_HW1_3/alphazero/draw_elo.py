import json, tqdm
from matplotlib import pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

BASELINE_NAME = "baseline"
BASELINE_ELO = 1000.0

def calc_elo(data:list[dict]):
    players = sorted({d[k] for d in data for k in ("p1", "p2") if k in d} - {BASELINE_NAME})
    player2idx = {p: i for i, p in enumerate(players)}
    num_players = len(players)
    
    elo_scores = nn.Parameter(torch.full((num_players,), BASELINE_ELO))
    first_move_bias = nn.Parameter(torch.tensor(0.0))
    
    optimizer = optim.Adam([elo_scores, first_move_bias], lr=20)
    
    T = tqdm.trange(200)
    
    for epoch in T:
        all_loss = []
        for item in data:
            r_b = torch.tensor(BASELINE_ELO) if item["p1"] == BASELINE_NAME else elo_scores[player2idx[item["p1"]]]
            r_w = torch.tensor(BASELINE_ELO) if item["p2"] == BASELINE_NAME else elo_scores[player2idx[item["p2"]]]
            
            delta = (r_b + first_move_bias) - r_w
            
            prob_black_win = 1 / (1 + 10 ** (-delta / 400))
            prob_white_win = 1 - prob_black_win
            # 采用 Elo 的半胜记分：和棋同时给双方半个胜场。
            # 原实现把和棋概率恒定截到 1e-6，导致和棋不影响棋力拟合。
            black_points = item["p1_win"] + 0.5 * item["draw"]
            white_points = item["p2_win"] + 0.5 * item["draw"]
            if black_points > 0: all_loss.append(-torch.log(prob_black_win + 1e-6) * black_points)
            if white_points > 0: all_loss.append(-torch.log(prob_white_win + 1e-6) * white_points)
        
        loss = torch.stack(all_loss).mean()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        T.set_description_str(f"Loss: {loss.detach().cpu().item():4f}")
    return players, elo_scores.cpu().tolist()

def draw(file_path:str, save_path:str="elo.png"):
    from pathlib import Path
    with open(file_path, "r") as f:
        d = json.load(f)
    players, elo_scores = calc_elo(d)
    steps = [int(int(''.join(filter(str.isdigit, player)))) for player in players]
    plt.plot(steps, elo_scores)
    plt.xlabel("Training iteration")
    plt.ylabel("Elo (Random = 1000)")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    Path(save_path).with_suffix('.json').write_text(json.dumps([
        dict(checkpoint=p, iteration=s, elo=e) for p, s, e in zip(players, steps, elo_scores)
    ], indent=2))
    print(f"elo curve saved to {save_path}")


if __name__ == "__main__":
    draw("eval_results.json")
