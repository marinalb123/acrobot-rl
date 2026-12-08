"""
    Deep Q-learning (DQN) y Double DQN para Acrobot-v1.
    Adaptado de la clase QLearningDQN de la práctica de Q-learning II (parte B):
    la red Q se aproxima con un MLPRegressor de scikit-learn y se actualiza con partial_fit.
    Cambios respecto a la práctica:
        - Parámetro 'double': si es True se usa el target de Double DQN
          (van Hasselt, Guez y Silver, 2016), que no se ha visto en clase.
        - Semilla de la red (random_state) y learning_rate_init configurables.
        - Se guardan los pasos totales de entrenamiento.
"""
import numpy as np
import random
import time
import pickle
import copy
from collections import deque
from sklearn.neural_network import MLPRegressor
from tqdm import tqdm
from agents.epsilon_greedy import EpsilonGreedyGeom


class QLearningDQN():
    def __init__(self, environment, params={}, seed=None):
        self.env = environment
        # Hiperparámetros
        self.batch_size = params.get('batch_size', 64)
        self.gamma = params.get('gamma', 0.99)
        self.epsilon_max = params.get('epsilon_max', 1.0)
        self.epsilon_min = params.get('epsilon_min', 0.01)
        self.epsilon_percentage = params.get('epsilon_percentage', 0.25)
        self.training_tests = params.get('training_tests', (20, 5))
        self.target_update_freq = params.get('target_update_freq', 250)  # pasos entre copias Q^ = Q
        self.hidden_layer_sizes = tuple(params.get('hidden_layer_sizes', (64, 64)))
        self.learning_rate_init = params.get('learning_rate_init', 0.0005)
        # Double DQN: la red online elige la acción y la red target la evalúa
        self.double = params.get('double', False)
        # Red online Q (MLPRegressor de scikit-learn, igual que en la práctica)
        self.q_net = MLPRegressor(hidden_layer_sizes=self.hidden_layer_sizes,
                                  activation="relu",
                                  solver="adam",
                                  learning_rate_init=self.learning_rate_init,
                                  max_iter=1,
                                  random_state=seed)
        state_dim = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.n
        # partial_fit con un dato ficticio para inicializar los pesos y las dimensiones
        dummy_X = np.zeros((1, state_dim))
        dummy_y = np.zeros((1, action_dim))
        self.q_net.partial_fit(dummy_X, dummy_y)
        # Red target Q^ como copia de la online
        self.target_net = copy.deepcopy(self.q_net)
        self.replay_buffer = ReplayBuffer(capacity=params.get('replay_buffer_size', 50000))
        self.total_steps = 0

    def train(self, total_episodes):
        epsilon_greedy = EpsilonGreedyGeom(total_episodes=total_episodes,
                                           epsilon_max=self.epsilon_max,
                                           epsilon_min=self.epsilon_min,
                                           percentage_target=self.epsilon_percentage)
        epsilons = []
        rewards_train = []
        rewards_inline_test = []
        rewards_test = [np.nan]
        name = 'Double DQN' if self.double else 'DQN'
        pbar = tqdm(range(total_episodes), desc=f'{name} train')
        for episode in pbar:
            state, _ = self.env.reset()
            total_reward = 0
            done = False
            while not done:
                self.total_steps += 1
                action = self.exploration_exploitation(state, epsilon_greedy)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                # en el buffer se guarda terminated (fin real), no truncated
                self.replay_buffer.push(state, action, reward, next_state, float(terminated))
                state = next_state
                total_reward += reward
                # IMPORTANTE: se entrena la red online en cada paso
                self.train_networks(total_steps=self.total_steps)
            rewards_train.append(total_reward)
            epsilons.append(epsilon_greedy.epsilon)
            if episode % self.training_tests[0] == 0:
                rewards_test = self.test(total_episodes=self.training_tests[1])
                rewards_inline_test.append(float(np.mean(rewards_test)))
            pbar.set_postfix(mean_train_reward=np.mean(rewards_train[-100:]),
                             epsilon=epsilon_greedy.epsilon,
                             mean_test_reward=np.mean(rewards_test))
            epsilon_greedy.step()
        return rewards_train, rewards_inline_test, epsilons

    def train_networks(self, total_steps):
        """
        Entrena la red online Q con un mini-batch del buffer.
        Los targets y se calculan con la red target Q^.
        """
        if len(self.replay_buffer) >= self.batch_size:
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
            # se rellenan todas las salidas con la red online (error 0 en las acciones no tomadas)
            target_y = self.q_net.predict(states)
            next_q_target = self.target_net.predict(next_states)
            if self.double:
                # Double DQN: a* = argmax_a Q(s', a) con la red online,
                # y se evalúa con la red target: Q^(s', a*)
                next_q_online = self.q_net.predict(next_states)
                best_actions = np.argmax(next_q_online, axis=1)
                next_value = next_q_target[np.arange(self.batch_size), best_actions]
            else:
                # DQN: max_a Q^(s', a)
                next_value = np.max(next_q_target, axis=1)
            for i in range(self.batch_size):
                a = actions[i]
                r = rewards[i]
                d = dones[i]
                if d:
                    target_y[i, a] = r
                else:
                    target_y[i, a] = r + self.gamma * next_value[i]
            # SOLAMENTE un paso de actualización por gradiente
            self.q_net.partial_fit(states, target_y)
        # copia periódica de la red online en la red target
        if total_steps % self.target_update_freq == 0:
            self.target_net = copy.deepcopy(self.q_net)

    def exploration_exploitation(self, state, epsilon_greedy):
        if epsilon_greedy.random_action():
            action = self.env.action_space.sample()
        else:
            action = self.get_action(state)
        return action

    def get_action(self, observation):
        """Acción voraz: la de mayor Q(s, a) según la red online."""
        q_values = self.q_net.predict(observation.reshape(1, -1))[0]
        return int(np.argmax(q_values))

    def test(self, total_episodes, env=None, seeds=None):
        if env is None:
            env = self.env
        results_test = []
        for episode in range(total_episodes):
            if seeds is None:
                state, info = env.reset()
            else:
                state, info = env.reset(seed=int(seeds[episode]))
            total_reward = 0
            while True:
                action = self.get_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                if env.render_mode == 'human':
                    time.sleep(.05)
                if terminated or truncated:
                    break
                state = next_state
            results_test.append(total_reward)
        return results_test

    def read_model(self, filename):
        with open(filename, "rb") as f:
            self.q_net = pickle.load(f)
        self.target_net = copy.deepcopy(self.q_net)

    def save_model(self, filename):
        with open(filename, "wb") as f:
            pickle.dump(self.q_net, f)


# Replay Buffer (igual que en la práctica)
class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        samples = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*samples)
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)

    def __len__(self):
        return len(self.buffer)
