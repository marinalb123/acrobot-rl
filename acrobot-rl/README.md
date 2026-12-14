# acrobot-rl

Trabajo de la asignatura **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH, curso 2026/27).
Autora: Marina Lorca Blasco.

Se resuelve el entorno **Acrobot-v1** de Gymnasium con aprendizaje por refuerzo y se comparan:

| Método | Fichero | Origen |
|---|---|---|
| Agente aleatorio (baseline) | `agents/baselines.py` | propio |
| Regla fija: par contrario a la velocidad del primer eslabón (baseline) | `agents/baselines.py` | propio |
| Q-learning tabular con el estado discretizado | `agents/qlearning_discrete.py` | adaptado de la práctica de Q-learning II (parte A) |
| DQN con red MLP de scikit-learn | `agents/qlearning_dqn.py` | adaptado de la práctica de Q-learning II (parte B) |
| Double DQN (no visto en clase) | `agents/qlearning_dqn.py` (`double: true`) | van Hasselt, Guez y Silver (2016) |

La clase `EpsilonGreedyGeom` (`agents/epsilon_greedy.py`) es la del repositorio de prácticas de la asignatura.
No se usa Stable-Baselines3.

## Instalación

Probado con Python 3.13, solo en CPU (no hace falta GPU).

```bash
conda create -n acrobot python=3.13 -y
conda activate acrobot
pip install -r requirements.txt
```

## Cómo reproducir los experimentos

Toda la configuración (hiperparámetros, número de episodios, semillas) está en `configs/*.yaml`.
Los scripts se lanzan desde la carpeta `acrobot-rl/` que hay dentro del repositorio (la que contiene este README):

```bash
cd acrobot-rl
```

```bash
# 1. Baselines
python run_experiment.py --config configs/random.yaml
python run_experiment.py --config configs/heuristic.yaml

# 2. Barridos de hiperparámetros
python sweep.py --config configs/sweep_qlearning.yaml   # alpha x n_bins (rejilla 5 x 5, 3 semillas)
python sweep.py --config configs/sweep_dqn.yaml         # gamma y frecuencia de la red target (5 valores cada uno, 3 semillas)

# 3. Métodos principales con los hiperparámetros elegidos en el barrido (5 semillas)
python run_experiment.py --config configs/qlearning.yaml
python run_experiment.py --config configs/dqn.yaml
python run_experiment.py --config configs/double_dqn.yaml

# 4. Figuras y tabla de la memoria
python make_figures.py

# Ver un agente entrenado en pantalla
python ver_agente.py --method dqn --model models/double_dqn_seed0.pkl
python ver_agente.py --method qlearning --model models/qlearning_seed0.pkl --config configs/qlearning.yaml
```

Si `sweep.py` se interrumpe, al volver a lanzarlo continúa donde se quedó.

## Diseño experimental

- **Semillas**: cada ejecución fija `random.seed`, `np.random.seed`, la semilla del entorno (`env.reset(seed=...)`), la de `env.action_space` y la de la red (`random_state` del `MLPRegressor`). Con las mismas versiones de las librerías, una ejecución da el mismo resultado al repetirla.
- **Presupuesto**: 1000 episodios de entrenamiento para todos los métodos (500 en el barrido de DQN para que sea abordable en CPU).
- **Evaluación**: separada del entrenamiento, con la política voraz (ε = 0), en un entorno aparte y con las mismas 100 semillas de episodio (10000-10099) para todos los métodos.
- **Durante el entrenamiento**: cada cierto número de episodios se hace un test inline con ε = 0 (como en las prácticas), que se usa para la curva de aprendizaje y la eficiencia de muestras.
- **Umbral para la eficiencia de muestras**: retorno de −100 (el `reward_threshold` de Gymnasium para Acrobot-v1), fijado antes de los experimentos.

## Estructura

```
agents/            agentes (baselines, Q-learning discretizado, DQN / Double DQN, epsilon-greedy)
configs/           un YAML por experimento
results/           resultados en crudo (JSON) de todas las ejecuciones, y tabla final (CSV y LaTeX)
figures/           figuras de la memoria
models/            tablas Q y redes entrenadas (pickle)
common.py          semillas, creación de agentes, una ejecución de entrenamiento + evaluación
run_experiment.py  entrena y evalúa un método con todas sus semillas
sweep.py           barrido de hiperparámetros
make_figures.py    figuras y tabla final
ver_agente.py      visualizar un agente entrenado
```

## Hardware

Los tiempos de entrenamiento de la memoria se miden en el equipo donde se ejecutan; el procesador queda guardado en cada JSON (campo `hardware`).
