"""
    Funciones comunes: semillas, creación de agentes, entrenamiento + evaluación de una
    ejecución y guardado de resultados en JSON.
"""
import json
import os
import platform
import random
import time
import numpy as np
import gymnasium as gym
import yaml
from agents.qlearning_discrete import QLearningDiscrete
from agents.qlearning_dqn import QLearningDQN
from agents.baselines import RandomAgent, HeuristicAgent, run_episodes


def read_config(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def set_seeds(seed, env):
    """Fija las semillas de python, numpy y del entorno (estado inicial y action_space.sample)."""
    random.seed(seed)
    np.random.seed(seed)
    env.reset(seed=seed)
    env.action_space.seed(seed)


def eval_seeds(config):
    """Semillas de los episodios de evaluación: las mismas para todos los métodos."""
    first = config.get('eval_seed_start', 10000)
    return list(range(first, first + config['eval_episodes']))


def create_agent(method, env, params, seed):
    if method == 'qlearning':
        return QLearningDiscrete(environment=env, params=params)
    if method == 'dqn':
        return QLearningDQN(environment=env, params=params, seed=seed)
    if method == 'random':
        return RandomAgent(environment=env)
    if method == 'heuristic':
        return HeuristicAgent(environment=env)
    raise ValueError(f'Método desconocido: {method}')


def run_single(config, seed, params=None, model_filename=None):
    """
    Una ejecución completa con una semilla: entrenamiento (si el método aprende) y
    evaluación voraz (epsilon = 0) en un entorno aparte con las semillas de evaluación.
    Devuelve un diccionario con todo lo necesario para las figuras y tablas.
    """
    if params is None:
        params = dict(config.get('params', {}))
    method = config['method']
    env = gym.make(config.get('env', 'Acrobot-v1'))
    eval_env = gym.make(config.get('env', 'Acrobot-v1'))
    set_seeds(seed, env)
    eval_env.action_space.seed(seed)
    agent = create_agent(method, env, params, seed)

    rewards_train, rewards_inline_test, epsilons = [], [], []
    start = time.time()
    if method in ('qlearning', 'dqn'):
        rewards_train, rewards_inline_test, epsilons = agent.train(total_episodes=config['total_episodes'])
    train_time = time.time() - start

    seeds_eval = eval_seeds(config)
    if method in ('qlearning', 'dqn'):
        rewards_eval = agent.test(total_episodes=len(seeds_eval), env=eval_env, seeds=seeds_eval)
    else:
        rewards_eval = run_episodes(agent, eval_env, seeds_eval)
    rewards_eval = [float(r) for r in rewards_eval]

    if model_filename is not None and method in ('qlearning', 'dqn'):
        os.makedirs(os.path.dirname(model_filename), exist_ok=True)
        agent.save_model(model_filename)

    result = {'name': config['name'],
              'method': method,
              'seed': seed,
              'params': params,
              'total_episodes': config.get('total_episodes', 0),
              'training_tests': list(params.get('training_tests', [])),
              'rewards_train': [float(r) for r in rewards_train],
              'rewards_inline_test': rewards_inline_test,
              'epsilons': [float(e) for e in epsilons],
              'rewards_eval': rewards_eval,
              'mean_eval': float(np.mean(rewards_eval)),
              'std_eval': float(np.std(rewards_eval)),
              # éxito: el episodio termina antes de los 500 pasos (retorno > -500)
              'success_rate': float(np.mean(np.array(rewards_eval) > -500)),
              'train_time_s': train_time,
              # pasos de entrenamiento: un episodio con retorno r ha durado 500 pasos si r = -500
              # (truncado) y -r + 1 pasos si ha terminado (el último paso da recompensa 0)
              'train_steps': int(sum(500 if r <= -500 else -r + 1 for r in rewards_train)),
              'hardware': f'{platform.processor() or platform.machine()} ({os.cpu_count()} núcleos), {platform.system()}'}
    if method == 'qlearning':
        result['visited_states'] = agent.n_visited_states()
    env.close()
    eval_env.close()
    return result


def save_json(data, filename):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f)


def read_json(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return json.load(f)
