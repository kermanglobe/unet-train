import json
from pathlib import Path

import torch


def format_param(value) -> str:
    if isinstance(value, torch.Tensor):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return "_".join(format_param(v) for v in value)
    if isinstance(value, bool):
        return(str(int(bool)))
    if isinstance(value, float):
        return f"{value:g}".replace("-", "m").replace(".", "p").replace("+", "")
    if isinstance(value, int):
        return f"{value}".replace("-", "m")
    return str(value)

def create_output_path(output_path, folder):
    output_path = Path(output_path) / folder
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path

def create_savepath(output_path, save_name):
    save_name_path = Path(save_name)
    stem = save_name_path.stem
    suffix = save_name_path.suffix if save_name_path.suffix else ".pth"

    counter = 1
    savepath = output_path / f"{stem}_{counter}{suffix}"
        
    while savepath.exists():
        savepath = output_path / f"{stem}_{counter}{suffix}"
        counter += 1

    return savepath

def create_savename(savename, **cfg):
    return "".join([savename] + [f"_{k}_{format_param(v)}" for k, v in cfg.items()])

def to_jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value

def save_report(train_loss_history, val_loss_history, confusion_matrix_history, output_path, savename, **params):
    output_path = create_output_path(output_path, "reports")

    report = {
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
        "confusion_matrix_history": confusion_matrix_history,
    }

    report.update({k: to_jsonable(v) for k, v in params.items()})

    savename_full = create_savename(savename, **params)

    with open(create_savepath(output_path, savename_full), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

def save_model(model : torch.nn.Module, output_path, savename, **params):
    output_path = create_output_path(output_path, "weights")
    savename_full = create_savename(savename, **params)
    torch.save(model.state_dict(), create_savepath(output_path, savename_full))