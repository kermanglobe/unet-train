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
    return str(value)

def create_filename(model_type, **params):
    return "".join([model_type] + [f"_{k}_{format_param(v)}" for k, v in params.items()])

def save_model(model : torch.nn.Module, output_path, save_name):
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    save_name_path = Path(save_name)
    stem = save_name_path.stem
    suffix = save_name_path.suffix
    
    savepath = output_path / save_name
    counter = 1
    
    while savepath.exists():
        savepath = output_path / f"{stem}_{counter}{suffix}"
        counter += 1

    savepath = output_path / save_name
    torch.save(model.state_dict(), savepath)

def to_jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value

def save_report(train_loss_history, val_loss_history, confusion_matrix_history, filename, **params):
    report = {
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
        "confusion_matrix_history": confusion_matrix_history,
    }

    report.update({k: to_jsonable(v) for k, v in params.items()})

    base_path = Path(f"{filename}.json")

    if base_path.exists():
        counter = 1

        while True:
            new_path = base_path.with_name(
                f"{base_path.stem}_{counter}{base_path.suffix}"
            )
            if not new_path.exists():
                base_path = new_path
                break
            counter += 1

    with open(base_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)