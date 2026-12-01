import pickle
from pathlib import Path
from typing import Any, Union


def save(model: Any, path: Union[str, Path]) -> Path:
    """Save a fitted mymllib model, scaler, or Pipeline to disk."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as f:
        pickle.dump(model, f)
    return dest


def load(path: Union[str, Path]) -> Any:
    """Load a previously saved mymllib model or Pipeline from disk."""
    src = Path(path)
    with src.open("rb") as f:
        return pickle.load(f)
