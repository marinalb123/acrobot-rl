"""
    Genera las figuras y la tabla de la memoria a partir de los JSON de results/.
    Uso:
        python make_figures.py
    Salidas:
        figures/curvas_aprendizaje.png
        figures/barrido_qlearning.png
        figures/barrido_dqn.png
        figures/mapa_V_qlearning.png
        results/tabla_final.csv y results/tabla_final.tex
"""
import glob
import os
import numpy as np
import matplotlib.pyplot as plt
from common import read_json, read_config
from agents.qlearning_discrete import QLearningDiscrete
import gymnasium as gym

METHODS = [('qlearning', 'Q-learning discretizado', 'tab:blue'),
           ('dqn', 'DQN', 'tab:orange'),
           ('double_dqn', 'Double DQN', 'tab:green')]
BASELINES = [('random', 'Aleatorio', 'tab:gray'),
             ('heuristic', 'Regla fija', 'tab:red')]
THRESHOLD = -100   # umbral fijado de antemano (reward_threshold de gymnasium)


def load(name):
    files = sorted(glob.glob(f'results/{name}/seed_*.json'))
    return [read_json(f) for f in files]


def moving_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode='valid')


def episodes_to_threshold(run):
    """Primer episodio en el que la media del test inline llega al umbral (None si nunca)."""
    every = run['training_tests'][0]
    for i, r in enumerate(run['rewards_inline_test']):
        if r >= THRESHOLD:
            return i * every
    return None


def plot_learning_curves():
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    window = 50
    for name, label, color in METHODS:
        runs = load(name)
        if not runs:
            continue
        n = len(runs)
        window = min(window, len(runs[0]['rewards_train']) // 5)  # por si hay pocos episodios
        # (a) retorno de entrenamiento (con exploración), media móvil y media entre semillas
        train = np.array([moving_average(r['rewards_train'], window) for r in runs])
        x = np.arange(train.shape[1]) + window
        axs[0].plot(x, train.mean(axis=0), color=color, label=f'{label} ({n} semillas)')
        axs[0].fill_between(x, train.mean(axis=0) - train.std(axis=0),
                            train.mean(axis=0) + train.std(axis=0), color=color, alpha=0.2)
        # (b) test inline con epsilon = 0
        test = np.array([r['rewards_inline_test'] for r in runs])
        x = np.arange(test.shape[1]) * runs[0]['training_tests'][0]
        axs[1].plot(x, test.mean(axis=0), color=color, label=f'{label} ({n} semillas)')
        axs[1].fill_between(x, test.mean(axis=0) - test.std(axis=0),
                            test.mean(axis=0) + test.std(axis=0), color=color, alpha=0.2)
    for name, label, color in BASELINES:
        runs = load(name)
        if not runs:
            continue
        value = np.mean([r['mean_eval'] for r in runs])
        for ax in axs:
            ax.axhline(value, color=color, linestyle='--', label=f'{label} ({len(runs)} semillas)')
    axs[1].axhline(THRESHOLD, color='black', linestyle=':', linewidth=1, label='Umbral -100')
    axs[0].set_title(f'(a) Entrenamiento (media móvil de {window} episodios)')
    axs[1].set_title('(b) Test inline con $\\epsilon=0$')
    for ax in axs:
        ax.set_xlabel('Episodio de entrenamiento')
        ax.set_ylabel('Retorno por episodio (-pasos)')
        ax.set_ylim(-520, 0)
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=8, loc='lower right')
    plt.tight_layout()
    plt.savefig('figures/curvas_aprendizaje.png', dpi=200)
    plt.close()


def plot_sweep_qlearning():
    filename = 'results/sweeps/sweep_qlearning.json'
    if not os.path.exists(filename):
        return
    data = read_json(filename)
    config = read_config('configs/sweep_qlearning.yaml')
    alphas = config['sweep']['params']['alpha']
    bins = config['sweep']['params']['n_bins']
    M = np.full((len(alphas), len(bins)), np.nan)
    for i, a in enumerate(alphas):
        for j, b in enumerate(bins):
            vals = [d['mean_eval'] for d in data if d['changed']['alpha'] == a and d['changed']['n_bins'] == b]
            if vals:
                M[i, j] = np.mean(vals)
    plt.figure(figsize=(6, 4.5))
    plt.imshow(M, cmap='viridis', origin='lower', aspect='auto')
    plt.colorbar(label='Retorno medio de evaluación')
    for i in range(len(alphas)):
        for j in range(len(bins)):
            if not np.isnan(M[i, j]):
                plt.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', color='white', fontsize=9)
    plt.xticks(range(len(bins)), bins)
    plt.yticks(range(len(alphas)), alphas)
    plt.xlabel('Intervalos por variable $n$')
    plt.ylabel('Factor de aprendizaje $\\alpha$')
    plt.title(f"Q-learning discretizado ({len(config['seeds'])} semillas, "
              f"{config['total_episodes']} episodios)")
    plt.tight_layout()
    plt.savefig('figures/barrido_qlearning.png', dpi=200)
    plt.close()


def plot_sweep_dqn():
    filename = 'results/sweeps/sweep_dqn.json'
    if not os.path.exists(filename):
        return
    data = read_json(filename)
    config = read_config('configs/sweep_dqn.yaml')
    params = config['sweep']['params']
    labels = {'gamma': 'Factor de descuento $\\gamma$',
              'target_update_freq': 'Pasos entre copias de la red target'}
    fig, axs = plt.subplots(1, len(params), figsize=(11, 4))
    for ax, (pname, values) in zip(axs, params.items()):
        means, stds = [], []
        for v in values:
            vals = [d['mean_eval'] for d in data if d['changed'].get(pname) == v]
            means.append(np.mean(vals) if vals else np.nan)
            stds.append(np.std(vals) if vals else np.nan)
        x = np.arange(len(values))
        ax.errorbar(x, means, yerr=stds, marker='o', capsize=4)
        ax.set_xticks(x)
        ax.set_xticklabels(values)
        ax.set_xlabel(labels.get(pname, pname))
        ax.set_ylabel('Retorno medio de evaluación')
        ax.grid(alpha=0.3)
    fig.suptitle(f"DQN: barrido de un hiperparámetro cada vez ({len(config['seeds'])} semillas, "
                 f"{config['total_episodes']} episodios; barras: desv. típica entre semillas)")
    plt.tight_layout()
    plt.savefig('figures/barrido_dqn.png', dpi=200)
    plt.close()


def plot_value_map_qlearning(seed=0):
    """
    Mapa de V(s) = max_a Q(s, a) de la tabla aprendida, proyectado sobre (theta1, w1).
    Como el estado discreto tiene 4 dimensiones, para cada casilla (theta1, w1) se muestra
    la media de V sobre las casillas visitadas de theta2 y w2.
    """
    model = f'models/qlearning_seed{seed}.pkl'
    if not os.path.exists(model):
        return
    config = read_config('configs/qlearning.yaml')
    agent = QLearningDiscrete(gym.make('Acrobot-v1'), params=config['params'])
    agent.read_model(model)
    n = agent.n_bins
    suma = np.zeros((n, n))
    cuenta = np.zeros((n, n))
    for (i1, i2, iw1, iw2), q in agent.q_table.items():
        suma[iw1, i1] += np.max(q)
        cuenta[iw1, i1] += 1
    V = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), np.nan)
    plt.figure(figsize=(5.5, 4.5))
    plt.imshow(V, origin='lower', cmap='viridis', aspect='auto',
               extent=[-np.pi, np.pi, -4 * np.pi, 4 * np.pi])
    plt.colorbar(label='$V(s)=\\max_a Q(s,a)$ (media sobre $\\theta_2$, $\\dot\\theta_2$)')
    plt.xlabel('$\\theta_1$ (rad)')
    plt.ylabel('$\\dot\\theta_1$ (rad/s)')
    plt.title(f'Q-learning discretizado, semilla {seed} (blanco: no visitado)')
    plt.tight_layout()
    plt.savefig('figures/mapa_V_qlearning.png', dpi=200)
    plt.close()


def final_table():
    rows = []
    for name, label, _ in BASELINES + METHODS:
        runs = load(name)
        if not runs:
            continue
        seed_means = [r['mean_eval'] for r in runs]
        all_eval = np.concatenate([r['rewards_eval'] for r in runs])
        success = np.mean([r['success_rate'] for r in runs])
        if name in dict((m[0], 1) for m in METHODS):
            eps = [episodes_to_threshold(r) for r in runs]
            reached = [e for e in eps if e is not None]
            eff = f"{np.mean(reached):.0f} ({len(reached)}/{len(runs)})" if reached else f"no (0/{len(runs)})"
            t = f"{np.mean([r['train_time_s'] for r in runs]):.0f}"
            steps = f"{np.mean([r['train_steps'] for r in runs]):.0f}"
        else:
            eff, t, steps = '-', '-', '-'
        rows.append([label, f"{np.mean(seed_means):.1f} ± {np.std(seed_means):.1f}",
                     f"{all_eval.mean():.1f} ± {all_eval.std():.1f}",
                     f"{100 * success:.0f} %", eff, steps, t])
    header = ['Método', 'Retorno eval. (media ± d.t. entre semillas)',
              'Retorno eval. (todos los episodios)', 'Tasa de éxito',
              f'Episodios hasta {THRESHOLD} (semillas que llegan)', 'Pasos de entrenamiento', 'Tiempo (s)']
    with open('results/tabla_final.csv', 'w', encoding='utf-8') as f:
        f.write(';'.join(header) + '\n')
        for r in rows:
            f.write(';'.join(r) + '\n')
    with open('results/tabla_final.tex', 'w', encoding='utf-8') as f:
        f.write('\\begin{tabular}{lcccccc}\n\\toprule\n')
        f.write(' & '.join(header) + ' \\\\\n\\midrule\n')
        for r in rows:
            f.write(' & '.join(c.replace('±', '$\\pm$').replace('%', '\\%') for c in r) + ' \\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
    for r in rows:
        print(' | '.join(r))


if __name__ == "__main__":
    os.makedirs('figures', exist_ok=True)
    plot_learning_curves()
    plot_sweep_qlearning()
    plot_sweep_dqn()
    plot_value_map_qlearning()
    final_table()
