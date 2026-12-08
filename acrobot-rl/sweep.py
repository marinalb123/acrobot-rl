"""
    Barrido de hiperparámetros.
    Uso:
        python sweep.py --config configs/sweep_qlearning.yaml
    En el YAML, 'sweep' tiene dos hiperparámetros con su lista de valores y 'mode':
        - grid: todas las combinaciones (rejilla, como el mapa de calor de la práctica 6).
        - one_at_a_time: se varía un hiperparámetro cada vez y el resto se deja en params.
    Cada combinación se entrena con todas las semillas. Los resultados se guardan en
    results/sweeps/<name>.json (uno por combinación y semilla).
"""
import argparse
import itertools
import os
from common import read_config, run_single, save_json, read_json


def combinations(config):
    sweep = config['sweep']
    names = list(sweep['params'].keys())
    values = [sweep['params'][n] for n in names]
    if sweep.get('mode', 'grid') == 'grid':
        for combo in itertools.product(*values):
            yield dict(zip(names, combo))
    else:
        for n, vals in zip(names, values):
            for v in vals:
                yield {n: v}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    filename = f"results/sweeps/{config['name']}.json"
    # si el barrido se cortó a medias, se continúa sin repetir lo ya hecho
    done = read_json(filename) if os.path.exists(filename) else []
    hechos = {(str(sorted(d['changed'].items())), d['seed']) for d in done}
    for changed in combinations(config):
        params = dict(config['params'])
        params.update(changed)
        for seed in config['seeds']:
            if (str(sorted(changed.items())), seed) in hechos:
                continue
            print(f'{changed} semilla {seed}')
            result = run_single(config, seed, params=params)
            result['changed'] = changed
            # para no ocupar demasiado, del barrido solo se guarda lo necesario
            for k in ('rewards_eval', 'epsilons'):
                result.pop(k)
            done.append(result)
            save_json(done, filename)
            print(f"   -> evaluación {result['mean_eval']:.1f} +- {result['std_eval']:.1f}")


if __name__ == "__main__":
    main()
