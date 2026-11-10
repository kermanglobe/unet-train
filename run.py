import argparse
import random
import secrets
import sys
from pathlib import Path

import metrics
import numpy as np
import pydantic
import torch
import train
import yaml
from config import RuntimeConfig


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def main(run_cfg : RuntimeConfig):
    torch.backends.cudnn.benchmark = True

    print("Identifying device...")
    device_type = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_type)
    print(f"Will use {device}")

    print(f"Workers for train: {run_cfg.workers_train}, workers for validation: {run_cfg.workers_val}")

    if run_cfg.random_state is None:
        seed = secrets.randbits(32)
        print(f"Setting seed: {seed}")
        set_seeds(seed)
        run_cfg.random_state = seed

    if run_cfg.compile:
        metrics.combined_loss = torch.compile(metrics.combined_loss)
        metrics.confusion_matrix = torch.compile(metrics.confusion_matrix)

    if not run_cfg.grid:
        train.normal_run(run_cfg, device)
    else:
        train.run_grid_search(run_cfg, device)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="UNet Training Pipeline",
        description="Program for training UNet models for OCT images segmentation. Trains a UNet model if special argument is not specified. For details, check help section."
    )

    # TODO: add new cli arguments to represent field in yaml config
    #parser.add_argument('--compile', action='store_true', help='compiles PyTorch kernels')
    #parser.add_argument('--kfold', default=1, type=int, help='cross-validation (number of folds)')
    #parser.add_argument('--batch', default=2, type=int, help='batch size')
    #parser.add_argument('--epochs', default=75, type=int, help='epochs limit')
    #parser.add_argument('--grid', default=False, type=bool, help='perform grid search over parameter set')
    #parser.add_argument('--unicode', action='store_true', help='allows Unicode symbols in paths')

    parser.add_argument('config', help='configuration file for training pipeline')
    args = parser.parse_args()

    config_path = Path(args.config)
    config_path = config_path.resolve()

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config_file = yaml.safe_load(f) or {}
        
        config = RuntimeConfig(**config_file)

    except pydantic.ValidationError as e:
        print(f"Error: config validation failed, check for structural errors. Found errors: {e.error_count()}", file=sys.stderr)
        for err in e.errors():
            loc = " -> ".join(map(str, err['loc']))
            print(f" - {loc}: {err['msg']}", file=sys.stderr)

        sys.exit(1)

    except FileNotFoundError:
        print(f"Error: file not found. {config_path}.", file=sys.stderr)
        sys.exit(1)

    except IsADirectoryError:
        print(f"Error: provided directory instead of file. {config_path}", file=sys.stderr)
        sys.exit(1)

    except PermissionError:
        print(f"Error: permission denied for file. {config_path}", file=sys.stderr)
        sys.exit(1)

    except yaml.YAMLError as e:
        print("Error: failed parsing YAML file.", file=sys.stderr)
        if hasattr(e, 'problem_mark'):
            mark = e.problem_mark
            print(f"Error position: {mark.line + 1}, {mark.column + 1}", file=sys.stderr)

        sys.exit(1)
    else:
        main(config)
