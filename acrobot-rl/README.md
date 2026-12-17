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
python sweep.py --config configs/sweep_qlearning.yaml   # alpha x n_bins (rejilla 5 x 5, 3 semillas, 1000 episodios)
python sweep.py --config configs/sweep_dqn.yaml         # gamma y frecuencia de la red target, uno a uno (5 valores cada uno, 3 semillas, 500 episodios)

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

- **Semillas**: cada ejecución fija `random.seed`, `np.random.seed`, la semilla del entorno (`env.reset(seed=...)`), la de `env.action_space` y la de la red (`random_state` del `MLPRegressor`). Con las mismas versiones de las librerías y en el mismo equipo, una ejecución da exactamente el mismo resultado al repetirla. En otro sistema operativo los números pueden cambiar: el Acrobot es un sistema caótico y diferencias mínimas de coma flotante entre plataformas se amplifican con el tiempo (comprobado clonando el repositorio en Linux: los baselines salen idénticos y Q-learning coincide durante los primeros 139 episodios de entrenamiento y después diverge). Las conclusiones no deberían cambiar, pero los valores exactos de la memoria corresponden al equipo indicado en "Hardware".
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

## Hiperparámetros elegidos

Elegidos con el mayor retorno medio de evaluación en los barridos (3 semillas por configuración):

| Método del barrido | Hiperparámetro | Valores probados | Elegido | Retorno medio en el barrido |
|---|---|---|---|---|
| Q-learning discretizado | α × n_bins (rejilla) | α ∈ {0.05, 0.1, 0.2, 0.4, 0.8}, n_bins ∈ {4, 6, 8, 10, 12} | α = 0.2, n_bins = 4 | −128.91 |
| DQN | γ | 0.9, 0.95, 0.99, 0.995, 1.0 | 1.0 | −83.23 |
| DQN | pasos entre copias de la red target (C) | 1, 10, 100, 250, 1000 | 100 | −89.3 |

Double DQN usa los mismos hiperparámetros que DQN, para que la única diferencia entre los dos sea el cálculo del objetivo. En Q-learning, γ = 0.99 (no se barrió).

El resto de hiperparámetros (red 64 × 64, Adam con tasa 0.0005, mini-lote de 64, memoria de 50 000 transiciones, ε de 1 a 0.01 en el 25 % de los episodios) están en `configs/*.yaml`.

## Resultados

Evaluación voraz (ε = 0) con las mismas 100 semillas de episodio para todos los métodos; 5 semillas de entrenamiento (`results/tabla_final.csv`):

| Método | Retorno (media ± d.t. entre semillas) | Tasa de éxito | Tiempo medio por semilla |
|---|---|---|---|
| Aleatorio | −499.0 ± 1.1 | 1.2 % | – |
| Regla fija | −84.8 ± 0.0 | 100 % | – |
| Q-learning discretizado | −132.4 ± 17.2 | 99.6 % | 44 s |
| DQN | −82.5 ± 2.5 | 100 % | 746 s |
| Double DQN | −84.4 ± 3.5 | 99.6 % | 790 s |

Figuras en `figures/`: curvas de aprendizaje (`curvas_aprendizaje.png`), barridos (`barrido_qlearning.png`, `barrido_dqn.png`) y mapa de V(s) de Q-learning (`mapa_V_qlearning.png`).

## Hardware

Todos los experimentos se han ejecutado en CPU, en un portátil con Windows y un procesador Intel de 14 núcleos (Intel64 Family 6 Model 170), sin GPU. El procesador queda guardado en cada JSON de resultados (campo `hardware`). Los tiempos son orientativos: varios experimentos se ejecutaron a la vez y compartían la CPU.
