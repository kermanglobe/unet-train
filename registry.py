from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")

class Registry(Generic[T]):
    def __init__(self, name: str):
        self.name = name
        self._items: dict[str, T] = {}

    def register(self, key: str | None = None) -> Callable[[T], T]:
        def decorator(obj: T) -> T:
            self._items[key] = obj
            return obj

        return decorator

    def get(self, key: str) -> T:
        if key not in self._items:
            available = ", ".join(self._items.keys())
            raise KeyError(f"Could not find {key}. Available: [{available}]")

        return self._items[key]

    def __contains__(self, key: str) -> bool:
        return key in self._items