"""
    Q-learning tabular con discretización del estado para Acrobot-v1.
    Adaptado de la práctica de Q-learning II (parte A, Lunar Lander).
    Cambios respecto a la práctica:
        - La discretización se hace sobre los ángulos (theta1, theta2) recuperados con atan2
          y las dos velocidades angulares, con n_bins intervalos iguales por variable.
        - En la actualización de Bellman se distingue entre terminated (fin real del episodio)
          y truncated (corte a los 500 pasos).
        - Se guarda la recompensa de entrenamiento, los tests inline y epsilon en cada episodio.
"""
import numpy as np
import pickle
import time
from collections import defaultdict
from tqdm import tqdm
from agents.epsilon_greedy import EpsilonGreedyGeom

# límites de las velocidades angulares en Acrobot-v1 (ver el código de gymnasium)
MAX_VEL_1 = 4 * np.pi
MAX_VEL_2 = 9 * np.pi


class QLearningDiscrete():
    def __init__(self, environment, params={}):
        self.env = environment
        self.action_size = self.env.action_space.n
        # Hiperparámetros de la ecuación de Bellman
        self.learning_rate = params.get('alpha', 0.2)       # alpha
        self.discount_rate = params.get('gamma', 0.99)      # gamma
        # Estrategia epsilon-greedy geométrica (regla 25/75 de las prácticas)
        self.epsilon_max = params.get('epsilon_max', 1.0)
        self.epsilon_min = params.get('epsilon_min', 0.01)
        self.percentage_target = params.get('epsilon_percentage', 0.25)
        # Cada training_tests[0] episodios se hacen training_tests[1] episodios de test (inline)
        self.training_tests = params.get('training_tests', (20, 10))
        # Discretización: número de intervalos por variable
        self.n_bins = params.get('n_bins', 6)
        n = self.n_bins
        # np.linspace da n+1 bordes; nos quedamos con los n-1 bordes interiores para np.digitize
        self.angle_bins = np.linspace(-np.pi, np.pi, n + 1)[1:-1]
        self.vel1_bins = np.linspace(-MAX_VEL_1, MAX_VEL_1, n + 1)[1:-1]
        self.vel2_bins = np.linspace(-MAX_VEL_2, MAX_VEL_2, n + 1)[1:-1]
        # La tabla Q se guarda en un diccionario (como en la práctica 7)
        self.q_table = defaultdict(lambda: np.zeros(self.action_size))

    def discretize_state(self, state):
        """
        Pasa la observación de 6 componentes (cos t1, sin t1, cos t2, sin t2, w1, w2)
        a una tupla de 4 índices enteros.
        """
        cos1, sin1, cos2, sin2, w1, w2 = state
        theta1 = np.arctan2(sin1, cos1)
        theta2 = np.arctan2(sin2, cos2)
        return (int(np.digitize(theta1, self.angle_bins)),
                int(np.digitize(theta2, self.angle_bins)),
                int(np.digitize(w1, self.vel1_bins)),
                int(np.digitize(w2, self.vel2_bins)))

    def train(self, total_episodes):
        epsilon_greedy = EpsilonGreedyGeom(epsilon_max=self.epsilon_max,
                                           epsilon_min=self.epsilon_min,
                                           total_episodes=total_episodes,
                                           percentage_target=self.percentage_target)
        rewards_train = []
        rewards_inline_test = []
        epsilons = []
        rewards_test = [np.nan]
        pbar = tqdm(range(total_episodes), desc='Q-learning discreto train')
        for episode in pbar:
            state, info = self.env.reset()
            state = self.discretize_state(state)
            total_reward = 0
            while True:
                if epsilon_greedy.random_action():
                    action = self.env.action_space.sample()  # Explore
                else:
                    action = int(np.argmax(self.q_table[state]))  # Exploit
                next_state, reward, terminated, truncated, info = self.env.step(action)
                next_state = self.discretize_state(next_state)
                total_reward += reward
                self.update_q_table(state, action, next_state, reward, terminated)
                if terminated or truncated:
                    break
                state = next_state
            rewards_train.append(total_reward)
            epsilons.append(epsilon_greedy.epsilon)
            # test inline: solo se explota la tabla Q (epsilon = 0)
            if episode % self.training_tests[0] == 0:
                rewards_test = self.test(total_episodes=self.training_tests[1])
                rewards_inline_test.append(float(np.mean(rewards_test)))
            pbar.set_postfix(mean_train_reward=np.mean(rewards_train[-100:]),
                             epsilon=epsilon_greedy.epsilon,
                             mean_test_reward=np.mean(rewards_test))
            # reducimos epsilon en cada episodio
            epsilon_greedy.step()
        return rewards_train, rewards_inline_test, epsilons

    def update_q_table(self, state, action, next_state, reward, terminated):
        # Ecuación de Bellman. Si el episodio termina de verdad, no hay Q del estado siguiente.
        if terminated:
            target = reward
        else:
            target = reward + self.discount_rate * np.max(self.q_table[next_state])
        self.q_table[state][action] = (self.q_table[state][action] +
                                       self.learning_rate * (target - self.q_table[state][action]))

    def get_action(self, observation):
        """Acción voraz (epsilon = 0) a partir de la observación continua del entorno."""
        return int(np.argmax(self.q_table[self.discretize_state(observation)]))

    def test(self, total_episodes, env=None, seeds=None):
        """
        Ejecuta episodios con la política voraz. Si se pasan env y seeds, se usa ese entorno
        y cada episodio empieza con env.reset(seed=seeds[i]) (evaluación final).
        """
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

    def n_visited_states(self):
        return len(self.q_table)

    def save_model(self, filename):
        # defaultdict con lambda no se puede guardar con pickle: lo pasamos a dict normal
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)

    def read_model(self, filename):
        with open(filename, 'rb') as f:
            table = pickle.load(f)
        self.q_table = defaultdict(lambda: np.zeros(self.action_size))
        self.q_table.update(table)
