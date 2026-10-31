from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    "prepare_ovcoco_extreme", SCRIPTS / "prepare_ovcoco_extreme.py"
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_rebalance_exact_capacity_is_deterministic() -> None:
    rng = np.random.default_rng(7)
    utilities = rng.random((40, 4))
    capacities = np.full(4, 10, dtype=np.int64)
    first, _ = MODULE.rebalance_assignment(utilities, capacities, capacities, seed=3407)
    second, _ = MODULE.rebalance_assignment(utilities, capacities, capacities, seed=3407)
    assert np.array_equal(first, second)
    assert np.array_equal(np.bincount(first, minlength=4), capacities)


def test_pair_swaps_never_reduce_utility_or_change_counts() -> None:
    rng = np.random.default_rng(11)
    utilities = rng.random((80, 4))
    capacities = np.full(4, 20, dtype=np.int64)
    assignment, _ = MODULE.rebalance_assignment(
        utilities, capacities, capacities, seed=3407
    )
    before = float(utilities[np.arange(len(assignment)), assignment].sum())
    improved, report = MODULE.improve_pair_swaps(
        assignment, utilities, seed=3407, max_sweeps=6
    )
    after = float(utilities[np.arange(len(improved)), improved].sum())
    assert after >= before - 1e-12
    assert report["utility_after_swaps"] >= report["utility_before_swaps"] - 1e-12
    assert np.array_equal(
        np.bincount(improved, minlength=4), np.bincount(assignment, minlength=4)
    )


def test_entropy_severity_extremes() -> None:
    iid = np.full((48, 4), 25, dtype=np.int64)
    severe = np.zeros((48, 4), dtype=np.int64)
    for category in range(48):
        severe[category, category % 4] = 100
    iid_score, _, _ = MODULE.entropy_severity(iid)
    severe_score, _, _ = MODULE.entropy_severity(severe)
    assert abs(iid_score) < 1e-12
    assert abs(severe_score - 1.0) < 1e-12


def test_canonical_owner_groups_keep_twelve_classes_each() -> None:
    owners = np.repeat(np.arange(4, dtype=np.int16), 12)
    owners = owners[np.random.default_rng(5).permutation(48)]
    canonical = MODULE.canonicalize_owners(owners)
    assert np.array_equal(np.bincount(canonical, minlength=4), np.full(4, 12))
