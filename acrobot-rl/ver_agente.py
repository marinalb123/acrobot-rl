"""
    Muestra en pantalla un agente entrenado (útil para el vídeo de la exposición).
    Uso:
        python ver_agente.py --method dqn --model models/double_dqn_seed0.pkl --episodes 3
        python ver_agente.py --method qlearning --model models/qlearning_seed0.pkl --config configs/qlearning.yaml
        python ver_agente.py --method heuristic
"""
import argparse
import gymnasium as gym
import numpy as np
from common import create_agent, read_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', required=True, choices=['qlearning', 'dqn', 'random', 'heuristic'])
    parser.add_argument('--model', default=None)
    parser.add_argument('--config', default=None, help='necesario en qlearning para saber n_bins')
    parser.add_argument('--episodes', type=int, default=3)
    args = parser.parse_args()
    env = gym.make('Acrobot-v1', render_mode='human')
    params = read_config(args.config)['params'] if args.config else {}
    agent = create_agent(args.method, env, params, seed=0)
    if args.model:
        agent.read_model(args.model)
    for episode in range(args.episodes):
        state, info = env.reset(seed=20000 + episode)
        total_reward = 0
        while True:
            state, reward, terminated, truncated, info = env.step(agent.get_action(state))
            total_reward += reward
            if terminated or truncated:
                break
        print(f'Episodio {episode}: retorno {total_reward:.0f}')
    env.close()


if __name__ == "__main__":
    main()
