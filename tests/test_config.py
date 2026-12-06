"""Tests for the YAML config system (issue #41): src/fairkg/utils/config.py.

A config can name a `base` file; the child overrides the base. Dicts are merged key by key,
everything else (numbers, strings, lists) is replaced.
"""

from pathlib import Path

import pytest
import yaml

from fairkg.utils.config import apply_overrides, load_config


def write(path: Path, content: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


def test_a_config_without_base_is_loaded_unchanged(tmp_path: Path) -> None:
    path = write(tmp_path / "a.yaml", {"model": "rgcn", "seed": 2})
    assert load_config(path) == {"model": "rgcn", "seed": 2}


def test_an_empty_file_gives_an_empty_config(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    assert load_config(path) == {}


def test_the_child_overrides_the_base_and_keeps_the_rest(tmp_path: Path) -> None:
    write(tmp_path / "base.yaml", {"seed": 1, "lr": 0.01, "model": "rgcn"})
    child = write(tmp_path / "child.yaml", {"base": "base.yaml", "lr": 0.1})
    assert load_config(child) == {"seed": 1, "lr": 0.1, "model": "rgcn"}


def test_nested_dicts_are_merged_key_by_key(tmp_path: Path) -> None:
    write(tmp_path / "base.yaml", {"train": {"lr": 0.01, "epochs": 100, "patience": 5}})
    child = write(tmp_path / "child.yaml", {"base": "base.yaml", "train": {"lr": 0.5}})
    assert load_config(child)["train"] == {"lr": 0.5, "epochs": 100, "patience": 5}


def test_lists_are_replaced_not_merged(tmp_path: Path) -> None:
    write(tmp_path / "base.yaml", {"num_neighbors": [10, 10]})
    child = write(tmp_path / "child.yaml", {"base": "base.yaml", "num_neighbors": [5]})
    assert load_config(child)["num_neighbors"] == [5]


def test_the_base_path_is_relative_to_the_file_that_names_it(tmp_path: Path) -> None:
    write(tmp_path / "shared" / "base.yaml", {"seed": 7})
    child = write(tmp_path / "runs" / "child.yaml", {"base": "../shared/base.yaml"})
    assert load_config(child) == {"seed": 7}


def test_inheritance_can_have_several_levels(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", {"x": 1, "y": 1, "z": 1})
    write(tmp_path / "b.yaml", {"base": "a.yaml", "y": 2, "z": 2})
    child = write(tmp_path / "c.yaml", {"base": "b.yaml", "z": 3})
    assert load_config(child) == {"x": 1, "y": 2, "z": 3}


def test_the_base_key_is_not_part_of_the_resolved_config(tmp_path: Path) -> None:
    write(tmp_path / "base.yaml", {"seed": 1})
    child = write(tmp_path / "child.yaml", {"base": "base.yaml"})
    assert "base" not in load_config(child)


def test_a_missing_base_file_is_an_error(tmp_path: Path) -> None:
    child = write(tmp_path / "child.yaml", {"base": "nope.yaml"})
    with pytest.raises(FileNotFoundError, match="nope.yaml"):
        load_config(child)


def test_a_circular_base_is_an_error(tmp_path: Path) -> None:
    write(tmp_path / "a.yaml", {"base": "b.yaml"})
    write(tmp_path / "b.yaml", {"base": "a.yaml"})
    with pytest.raises(ValueError, match="circular"):
        load_config(tmp_path / "a.yaml")


def test_loading_does_not_change_the_files_or_share_state(tmp_path: Path) -> None:
    write(tmp_path / "base.yaml", {"train": {"lr": 0.01}})
    child = write(tmp_path / "child.yaml", {"base": "base.yaml"})
    first = load_config(child)
    first["train"]["lr"] = 99
    assert load_config(child)["train"]["lr"] == 0.01


def test_overrides_set_nested_values_and_parse_their_type() -> None:
    config = {"train": {"lr": 0.01, "epochs": 100}, "layers": 2, "name": "a"}
    out = apply_overrides(config, ["train.lr=0.5", "layers=3", "name=b"])
    assert out == {"train": {"lr": 0.5, "epochs": 100}, "layers": 3, "name": "b"}
    assert isinstance(out["layers"], int) and isinstance(out["train"]["lr"], float)


def test_overrides_can_set_lists_and_booleans() -> None:
    out = apply_overrides({"n": [1], "on": False}, ["n=[10, 5]", "on=true"])
    assert out == {"n": [10, 5], "on": True}


def test_overrides_do_not_change_the_input() -> None:
    config = {"train": {"lr": 0.01}}
    apply_overrides(config, ["train.lr=0.5"])
    assert config == {"train": {"lr": 0.01}}


def test_an_override_of_an_unknown_key_is_an_error_so_typos_are_caught() -> None:
    with pytest.raises(KeyError, match="learning_rate"):
        apply_overrides({"train": {"lr": 0.01}}, ["train.learning_rate=0.5"])


def test_an_override_without_equals_sign_is_an_error() -> None:
    with pytest.raises(ValueError, match="key=value"):
        apply_overrides({"a": 1}, ["a"])
