"""
    Entrena y evalúa un método con todas las semillas de su fichero de configuración.
    Uso:
        python run_experiment.py --config configs/dqn.yaml
    Guarda un JSON por semilla en results/<name>/seed_<s>.json y el modelo en models/.
"""
import argparse
import numpy as np
from common import read_config, run_single, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    print(f"Experimento: {config['name']} ({config['method']}) con semillas {config['seeds']}")
    means = []
    for seed in config['seeds']:
        model_filename = f"models/{config['name']}_seed{seed}.pkl" if config.get('save_model', False) else None
        result = run_single(config, seed, model_filename=model_filename)
        save_json(result, f"results/{config['name']}/seed_{seed}.json")
        means.append(result['mean_eval'])
        print(f"  semilla {seed}: evaluación {result['mean_eval']:.1f} +- {result['std_eval']:.1f} "
              f"| éxito {100 * result['success_rate']:.0f} % | {result['train_time_s']:.0f} s")
    print(f"Media entre semillas: {np.mean(means):.1f} +- {np.std(means):.1f}")


if __name__ == "__main__":
    main()
