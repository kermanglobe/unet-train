import os
from collections.abc import Iterator
from itertools import product
from pathlib import Path
from typing import Annotated

import albumentations as A
import pydantic
import torch
import transforms as trs
import unet


def check_list_of_lists(x : list[float] | list[torch.Tensor]) -> bool:
    return isinstance(x, list) \
        and x \
        and isinstance(x[0], (list, torch.Tensor))

def default_workers() -> int:
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    return max(1, cpus // 2)

def parse_compose(v) -> A.Compose:
    if isinstance(v, A.Compose):
        return v

    v = v or []    
    if not isinstance(v, list):
        raise ValueError("Passed transforms section not as list of transforms")

    transforms = [trs.build_albumentations_transform(t) for t in v]

    return A.Compose([
        *transforms,
        A.Normalize(mean=0.0, std=1.0, max_pixel_value=255.0)
    ])

def parse_channel_transforms(v) -> list:
    v = v or []
    if not isinstance(v, list):
        raise ValueError("Passed channel transforms not as list of channel transforms")

    ch_transforms = []

    for item in v:
        name, raw_params = next(iter(item.items()))
        raw_params = dict(raw_params or {})

        if name not in trs.channel_transforms:
            raise ValueError(f"Passed invalid channel transform: {name}")

        try:
            cls = trs.channel_transforms.get(name)(**raw_params)
        except TypeError as e:
            raise ValueError(f"Failed to create {name}: {e}") from e

        ch_transforms.append(cls)

    return ch_transforms

AlbumentationsCompose = Annotated[A.Compose, pydantic.BeforeValidator(parse_compose)]
ChannelTransforms = Annotated[list, pydantic.BeforeValidator(parse_channel_transforms)]
BoundedFloat = Annotated[float, pydantic.Field(ge=0.0, le=1.0)]

class RuntimeConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True, validate_assignment=True, extra='forbid')

    image_path: pydantic.DirectoryPath
    mask_path: pydantic.DirectoryPath
    output_path: Path

    key_scheme: list[int]

    batch_size: int = pydantic.Field(default=1, gt=0)
    num_epochs: int = pydantic.Field(default=10, gt=0)
    n_folds: int = pydantic.Field(default=1, gt=0)
    workers_train: int = pydantic.Field(default_factory=default_workers, gt=0)
    workers_val: int = pydantic.Field(default_factory=default_workers, gt=0)

    grid: bool = False
    compile: bool = False
    unicode: bool = False
    random_state: int | None = pydantic.Field(default=None, ge=0, le=2**32 - 1)

    model_type: str
    img_channels: int = pydantic.Field(default=1, ge=1)
    num_classes: int = pydantic.Field(default=2, ge=2)

    use_fourier: bool = False

    kernel_size: pydantic.NonNegativeInt | list[pydantic.NonNegativeInt] = None
    sigma: pydantic.NonNegativeFloat | list[pydantic.NonNegativeFloat] = None

    omega: BoundedFloat | list[BoundedFloat] = 0.5
    weights: torch.Tensor | list[float] | list[torch.Tensor] | list[list[float]]
    supervision_weights: torch.Tensor | list[float] | list[torch.Tensor] | list[list[float]] = pydantic.Field(
        default_factory=lambda: torch.tensor([1., 1., 1.])
    )

    gamma: pydantic.NonNegativeFloat | list[pydantic.NonNegativeFloat] = 0.0
    beta: pydantic.NonNegativeFloat | list[pydantic.NonNegativeFloat] = 0.0

    train_transforms: AlbumentationsCompose
    val_transforms: AlbumentationsCompose
    channel_transforms: ChannelTransforms

    @property
    def use_kfold(self) -> bool:
        return self.n_folds > 1

    @property
    def in_channels(self) -> int:
        return self.img_channels + len(self.channel_transforms)

    @pydantic.field_validator("image_path", "mask_path", "output_path", mode="before")
    @classmethod
    def expand_user(cls, v):
        if isinstance(v, (str, Path)):
            return os.path.expanduser(str(v))
        return v

    @pydantic.field_validator("supervision_weights", mode="before")
    @classmethod
    def parse_supervision_weights(cls, v):
        if isinstance(v, list) and v and isinstance(v[0], (int, float)):
            return torch.tensor(v, dtype=torch.float32)

        if isinstance(v, list) and v and isinstance(v[0], list):
            return [torch.tensor(item, dtype=torch.float32) for item in v]

        return v

    @pydantic.model_validator(mode="after")
    def parse_weights(self) -> "RuntimeConfig":
        weights = self.weights
        num_classes = self.num_classes

        if isinstance(weights, list) and len(weights) > 0:
            if isinstance(weights[0], (int, float)):
                if len(weights) != num_classes:
                    raise ValueError(f"Class weights mismatch: {len(weights)} given, but expected {num_classes}")
                self.weights = torch.tensor(self.weights, dtype=torch.float32)

            elif isinstance(weights[0], list):
                for w in weights:
                    if len(w) != num_classes:
                        raise ValueError(f"Class weights mismatch: {len(w)} given, but expected {self.num_classes}")
                self.weights = [torch.tensor(item, dtype=torch.float32) for item in weights]

        return self

    @pydantic.model_validator(mode="after")
    def validate_grid_fields(self) -> "RuntimeConfig":
        grid_fields = ("weights", "omega","supervision_weights", 
                       "gamma", "beta",
                       "kernel_size", "sigma")

        if not self.grid:
            for field in grid_fields:
                if isinstance(getattr(self, field), list):
                    raise ValueError(f"grid was set False, but {field} was set as list")

        return self

    def generate_grid(self) -> Iterator["RuntimeConfig"]:
        if not self.grid:
            yield self
            return

        weights_list = self.weights if check_list_of_lists(self.weights) else [self.weights]
        s_weights_list = self.supervision_weights if check_list_of_lists(self.supervision_weights) else [self.supervision_weights]
        omega_list = self.omega if isinstance(self.omega, list) else [self.omega]
        gamma_list = self.gamma if isinstance(self.gamma, list) else [self.gamma]
        beta_list = self.beta if isinstance(self.beta, list) else [self.beta]
        kernel_sz_list = self.kernel_size if isinstance(self.kernel_size, list) else [self.kernel_size]
        sigma_list = self.sigma if isinstance(self.sigma, list) else [self.sigma]

        for w, sw, o, g, b, sz, s in product(weights_list, s_weights_list, omega_list, gamma_list, beta_list, kernel_sz_list, sigma_list):
            yield self.model_copy(
                update={
                    "grid": False,
                    "weights": w,
                    "supervision_weights": sw,
                    "omega": o,
                    "gamma": g,
                    "beta": b,
                    "kernel_size": sz,
                    "sigma": s
                }
            )

    @pydantic.field_validator("model_type")
    @classmethod
    def validate_model_types(cls, v: str) -> str:
        if v not in unet.models:
            raise ValueError(f"Model {v} is not supported")
        return v

    @pydantic.field_validator("key_scheme")
    @classmethod
    def validate_key_scheme(cls, v: list[int]) -> list[int]:
        if not all(0 <= x <= 255 for x in v):
            raise ValueError("All elements in key scheme must be in range [0; 255]")
        return v

    @pydantic.field_validator("output_path")
    @classmethod
    def validate_output_path(cls, v: Path) -> Path:
        if v.exists():
            if not v.is_dir():
                raise ValueError(f"{v} is not a directory")
            return v

        parent = v.parent
        if not (parent.exists() and os.access(parent, os.W_OK)):
            raise ValueError(f"Cannot create directory {v}")

        return v

    @pydantic.model_validator(mode='after')
    def check_key_scheme_length(self) -> "RuntimeConfig":
        if len(self.key_scheme) != self.num_classes:
            raise ValueError("Invalid lengths for key_scheme and num_classes. Check that they are equal.")
        return self