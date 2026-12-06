"""YAML configuration loading and validation."""

import copy
import pathlib

import numpy as np
import yaml


def deep_merge(base: dict, override: dict) -> dict:
    """`override` on top of `base`: dicts are merged key by key, everything else is replaced."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | pathlib.Path, _seen: tuple = ()) -> dict:
    """Load a YAML config into a plain dict, resolving `base:` inheritance.

    A config may name a `base` file (relative to the file that names it, and it can have a base
    of its own). The child overrides the base: see `deep_merge`. The `base` key itself is not
    part of the result, so the resolved config can be saved with the run.
    """
    path = pathlib.Path(path).resolve()
    if path in _seen:
        raise ValueError(f"circular base: {' -> '.join(str(p) for p in (*_seen, path))}")
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    base = config.pop("base", None)
    if base is None:
        return config
    return deep_merge(load_config(path.parent / base, (*_seen, path)), config)


def set_value(config: dict, key: str, value) -> None:
    """Set a nested value by its dotted key, e.g. "train.lr". The key must already exist."""
    *parents, last = key.split(".")
    node = config
    for part in parents:
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"unknown config key {key!r}")
        node = node[part]
    if not isinstance(node, dict) or last not in node:
        raise KeyError(f"unknown config key {key!r}")
    node[last] = value


def apply_overrides(config: dict, overrides: list[str]) -> dict:
    """Return a copy of `config` with command-line overrides like "train.lr=0.01" applied.

    The value is read as YAML, so 0.5 is a float, true a bool, [10, 5] a list. The key must
    already exist, so a typo is an error and not a silently ignored setting.
    """
    config = copy.deepcopy(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key=value")
        key, raw = item.split("=", 1)
        set_value(config, key, yaml.safe_load(raw))
    return config


def to_plain(value):
    """Convert a value into basic types that YAML and JSON can store.

    Handles nested dicts, lists, tuples and sets, pathlib paths and numpy scalars.
    Raises TypeError for anything else, so an unreproducible value is never saved silently.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    if isinstance(value, set):
        return [to_plain(v) for v in sorted(value)]
    if isinstance(value, pathlib.PurePath):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot store value of type {type(value).__name__}: {value!r}")
