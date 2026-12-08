"""
    Agentes de referencia (baseline) para Acrobot-v1:
        - RandomAgent: elige una acción al azar en cada paso.
        - HeuristicAgent: regla fija muy sencilla, sin aprendizaje.
          Aplica el par en sentido contrario a la velocidad del primer eslabón (w1).
          El par en la segunda articulación empuja al primer eslabón en sentido contrario
          (acción-reacción), así que el primer eslabón recibe un empujón en el sentido en el
          que ya se mueve y el péndulo va ganando energía, como al columpiarse.
"""
import numpy as np


class RandomAgent():
    def __init__(self, environment):
        self.env = environment

    def get_action(self, observation):
        return int(self.env.action_space.sample())


class HeuristicAgent():
    def __init__(self, environment):
        self.env = environment

    def get_action(self, observation):
        w1 = observation[4]
        # acción 0: par -1, acción 2: par +1
        if w1 > 0:
            return 0
        return 2


def run_episodes(agent, env, seeds):
    """Ejecuta un episodio por semilla con el agente dado y devuelve los retornos."""
    results = []
    for s in seeds:
        state, info = env.reset(seed=int(s))
        total_reward = 0
        while True:
            action = agent.get_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        results.append(total_reward)
    return results
