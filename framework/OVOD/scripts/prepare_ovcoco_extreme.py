#!/usr/bin/env python3
"""Build a manifest-only, four-client extreme OV-COCO Base partition.

The partition is deliberately optimized only from the 48-class Base training
annotations.  It never reads Novel/All/validation annotations or image pixels.
Every image is an atomic unit and all of its Base annotations remain attached
to that image.  No images, YOLO labels, or per-client COCO JSON files are
copied.  Client YAMLs reference an already validated shared YOLO label tree.

Method
------
1. Split the 48 Base categories into four 12-category owner groups with a
   deterministic co-occurrence-aware graph partition.
2. Score every whole image for every client by macro-normalized owner-category
   presence and box counts.
3. Try two pre-registered capacity policies in order:
   A) exactly equal image counts; B) counts within +/-10% of N/4.
4. Select the first candidate that passes the pre-declared extreme QA gates.

The program retains audit artifacts even when no candidate passes.  In that
case index.json and meta.json are fail-closed (pass/audit_pass=false), so the FL
runner refuses to train on the partition.
"""

from __future__ import annotations
import os as _research_os  # Publication: configurable private paths.

import argparse
import csv
import hashlib
import itertools
import json
import logging
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from prepare_ovcoco import (
    PreparationError,
    PreparedDataset,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    atomic_write_yaml,
    load_base_dataset,
    sha256_file,
    write_sha256sums,
)


LOGGER = logging.getLogger("prepare_ovcoco_extreme")
SCHEMA_VERSION = "ovcoco-owner-shard-partition/v1"
CONDITION = "noniid_severe"
NUM_CLIENTS = 4
NUM_CATEGORIES = 48


@dataclass(frozen=True)
class Candidate:
    name: str
    policy: str
    assignment: np.ndarray
    metrics: dict[str, Any]


def coefficient_of_variation(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    return float(values.std(ddof=0) / mean) if mean > 0.0 else 0.0


def entropy_severity(counts: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Return normalized entropy-complement severity, per-row entropy and shares."""
    values = np.asarray(counts, dtype=np.float64)
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise PreparationError("severity received a category with zero global support")
    shares = values / totals
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(shares > 0.0, shares * np.log(shares), 0.0)
    entropy = -terms.sum(axis=1)
    severity = 1.0 - float(entropy.mean() / math.log(values.shape[1]))
    return severity, entropy, shares


def js_divergence(first: np.ndarray, second: np.ndarray) -> float:
    p = np.asarray(first, dtype=np.float64)
    q = np.asarray(second, dtype=np.float64)
    p = p / p.sum()
    q = q / q.sum()
    midpoint = 0.5 * (p + q)

    def kl(left: np.ndarray, right: np.ndarray) -> float:
        mask = left > 0.0
        return float(np.sum(left[mask] * np.log2(left[mask] / right[mask])))

    return 0.5 * kl(p, midpoint) + 0.5 * kl(q, midpoint)


def category_graph(dataset: PreparedDataset) -> np.ndarray:
    presence = dataset.presence.astype(np.float64, copy=False)
    frequency = presence.sum(axis=0)
    cooccurrence = presence.T @ presence
    denominator = np.sqrt(np.outer(frequency, frequency))
    graph = np.divide(
        cooccurrence,
        denominator,
        out=np.zeros_like(cooccurrence, dtype=np.float64),
        where=denominator > 0.0,
    )
    np.fill_diagonal(graph, 0.0)
    return graph


def group_objective(
    owners: np.ndarray,
    graph: np.ndarray,
    presence_frequency: np.ndarray,
    box_frequency: np.ndarray,
    presence_balance_weight: float,
    box_balance_weight: float,
) -> tuple[float, dict[str, float]]:
    same = owners[:, None] == owners[None, :]
    within = float(np.triu(graph * same, k=1).sum())
    total = float(np.triu(graph, k=1).sum())
    within_fraction = within / total if total > 0.0 else 0.0
    presence_load = np.bincount(
        owners, weights=presence_frequency, minlength=NUM_CLIENTS
    )
    box_load = np.bincount(owners, weights=box_frequency, minlength=NUM_CLIENTS)
    presence_cv = coefficient_of_variation(presence_load)
    box_cv = coefficient_of_variation(box_load)
    score = (
        within_fraction
        - presence_balance_weight * presence_cv * presence_cv
        - box_balance_weight * box_cv * box_cv
    )
    return score, {
        "within_normalized_cooccurrence_fraction": within_fraction,
        "owner_group_presence_load_cv": presence_cv,
        "owner_group_box_load_cv": box_cv,
    }


def canonicalize_owners(owners: np.ndarray) -> np.ndarray:
    groups = [np.flatnonzero(owners == group).tolist() for group in range(NUM_CLIENTS)]
    groups.sort(key=lambda values: tuple(values))
    result = np.empty_like(owners)
    for new_group, categories in enumerate(groups):
        result[categories] = new_group
    return result


def optimize_category_owners(
    dataset: PreparedDataset,
    *,
    seed: int,
    restarts: int,
    max_swaps: int,
    presence_balance_weight: float,
    box_balance_weight: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Partition 48 classes into four fixed-size, co-occurrence-aware groups."""
    if dataset.num_categories != NUM_CATEGORIES:
        raise PreparationError(f"expected {NUM_CATEGORIES} Base categories")
    graph = category_graph(dataset)
    presence_frequency = dataset.presence.sum(axis=0).astype(np.float64)
    box_frequency = dataset.instance_counts.sum(axis=0).astype(np.float64)
    group_size = NUM_CATEGORIES // NUM_CLIENTS
    best_owners: np.ndarray | None = None
    best_score = -math.inf
    best_details: dict[str, float] = {}
    best_restart = -1
    best_swaps = 0

    for restart in range(restarts):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0xC07A, restart]))
        if restart == 0:
            # One frequency-balanced initialization; remaining restarts explore
            # random balanced owner assignments.
            combined = (
                presence_frequency / presence_frequency.sum()
                + box_frequency / box_frequency.sum()
            )
            order = np.argsort(-combined, kind="stable")
            owners = np.full(NUM_CATEGORIES, -1, dtype=np.int16)
            loads = np.zeros(NUM_CLIENTS, dtype=np.float64)
            slots = np.full(NUM_CLIENTS, group_size, dtype=np.int64)
            for category in order:
                available = np.flatnonzero(slots > 0)
                group = int(available[np.argmin(loads[available])])
                owners[int(category)] = group
                slots[group] -= 1
                loads[group] += combined[int(category)]
        else:
            permutation = rng.permutation(NUM_CATEGORIES)
            owners = np.empty(NUM_CATEGORIES, dtype=np.int16)
            for group in range(NUM_CLIENTS):
                owners[permutation[group * group_size : (group + 1) * group_size]] = group

        score, details = group_objective(
            owners,
            graph,
            presence_frequency,
            box_frequency,
            presence_balance_weight,
            box_balance_weight,
        )
        graph_total = float(np.triu(graph, k=1).sum())
        within_raw = float(
            np.triu(graph * (owners[:, None] == owners[None, :]), k=1).sum()
        )
        presence_load = np.bincount(
            owners, weights=presence_frequency, minlength=NUM_CLIENTS
        ).astype(np.float64)
        box_load = np.bincount(
            owners, weights=box_frequency, minlength=NUM_CLIENTS
        ).astype(np.float64)
        accepted = 0
        for _ in range(max_swaps):
            best_delta = 1e-12
            best_pair: tuple[int, int] | None = None
            best_pair_score = score
            best_pair_details = details
            best_pair_within = within_raw
            best_pair_presence_load = presence_load
            best_pair_box_load = box_load
            for first in range(NUM_CATEGORIES):
                for second in range(first + 1, NUM_CATEGORIES):
                    first_group = int(owners[first])
                    second_group = int(owners[second])
                    if first_group == second_group:
                        continue
                    # Exact O(C) swap delta: only edges incident to the two
                    # swapped categories and two group-load entries change.
                    old_edges = float(
                        graph[first, owners == first_group].sum()
                        + graph[second, owners == second_group].sum()
                    )
                    new_edges = float(
                        graph[first, owners == second_group].sum()
                        + graph[second, owners == first_group].sum()
                        - 2.0 * graph[first, second]
                    )
                    trial_within = within_raw + new_edges - old_edges
                    trial_presence_load = presence_load.copy()
                    trial_box_load = box_load.copy()
                    presence_difference = presence_frequency[second] - presence_frequency[first]
                    box_difference = box_frequency[second] - box_frequency[first]
                    trial_presence_load[first_group] += presence_difference
                    trial_presence_load[second_group] -= presence_difference
                    trial_box_load[first_group] += box_difference
                    trial_box_load[second_group] -= box_difference
                    within_fraction = trial_within / graph_total if graph_total > 0.0 else 0.0
                    presence_cv = coefficient_of_variation(trial_presence_load)
                    box_cv = coefficient_of_variation(trial_box_load)
                    trial_score = (
                        within_fraction
                        - presence_balance_weight * presence_cv * presence_cv
                        - box_balance_weight * box_cv * box_cv
                    )
                    trial_details = {
                        "within_normalized_cooccurrence_fraction": within_fraction,
                        "owner_group_presence_load_cv": presence_cv,
                        "owner_group_box_load_cv": box_cv,
                    }
                    delta = trial_score - score
                    if delta > best_delta:
                        best_delta = delta
                        best_pair = (first, second)
                        best_pair_score = trial_score
                        best_pair_details = trial_details
                        best_pair_within = trial_within
                        best_pair_presence_load = trial_presence_load
                        best_pair_box_load = trial_box_load
            if best_pair is None:
                break
            first, second = best_pair
            owners[first], owners[second] = owners[second], owners[first]
            score = best_pair_score
            details = best_pair_details
            within_raw = best_pair_within
            presence_load = best_pair_presence_load
            box_load = best_pair_box_load
            accepted += 1

        canonical = canonicalize_owners(owners)
        canonical_score, canonical_details = group_objective(
            canonical,
            graph,
            presence_frequency,
            box_frequency,
            presence_balance_weight,
            box_balance_weight,
        )
        tie_key = tuple(canonical.tolist())
        best_tie = tuple(best_owners.tolist()) if best_owners is not None else None
        if canonical_score > best_score + 1e-12 or (
            abs(canonical_score - best_score) <= 1e-12
            and (best_tie is None or tie_key < best_tie)
        ):
            best_owners = canonical
            best_score = canonical_score
            best_details = canonical_details
            best_restart = restart
            best_swaps = accepted

    if best_owners is None:
        raise PreparationError("category owner optimization produced no result")
    sizes = np.bincount(best_owners, minlength=NUM_CLIENTS)
    if not np.array_equal(sizes, np.full(NUM_CLIENTS, NUM_CATEGORIES // NUM_CLIENTS)):
        raise PreparationError(f"owner groups are not 12/12/12/12: {sizes.tolist()}")
    return best_owners, {
        "algorithm": "balanced_category_cooccurrence_graph_multistart_swap",
        "restarts": restarts,
        "max_swaps_per_restart": max_swaps,
        "selected_restart": best_restart,
        "selected_restart_accepted_swaps": best_swaps,
        "objective": best_score,
        **best_details,
    }


def owner_utilities(
    dataset: PreparedDataset,
    owners: np.ndarray,
    presence_weight: float,
    box_weight: float,
) -> np.ndarray:
    presence_totals = dataset.presence.sum(axis=0).astype(np.float64)
    box_totals = dataset.instance_counts.sum(axis=0).astype(np.float64)
    normalized_presence = dataset.presence.astype(np.float64) / presence_totals[None, :]
    normalized_boxes = dataset.instance_counts.astype(np.float64) / box_totals[None, :]
    utilities = np.zeros((dataset.num_images, NUM_CLIENTS), dtype=np.float64)
    for client in range(NUM_CLIENTS):
        columns = np.flatnonzero(owners == client)
        utilities[:, client] = (
            presence_weight * normalized_presence[:, columns].sum(axis=1)
            + box_weight * normalized_boxes[:, columns].sum(axis=1)
        )
    return utilities


def _move_tie(seed: int, image_index: int, destination: int) -> int:
    payload = f"{seed}:{image_index}:{destination}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def rebalance_assignment(
    utilities: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Move minimum-loss images until every client lies within [lower, upper]."""
    num_images, num_clients = utilities.shape
    if num_clients != NUM_CLIENTS:
        raise PreparationError("utility matrix must have four clients")
    if int(lower.sum()) > num_images or int(upper.sum()) < num_images:
        raise PreparationError("infeasible capacity interval")
    jitter_rng = np.random.default_rng(np.random.SeedSequence([seed, 0xA551]))
    jitter = jitter_rng.random(utilities.shape) * 1e-15
    assignment = np.argmax(utilities + jitter, axis=1).astype(np.int16)
    counts = np.bincount(assignment, minlength=num_clients).astype(np.int64)
    moved = 0
    total_utility_before = float(utilities[np.arange(num_images), assignment].sum())

    def apply_moves(*, enforce_upper: bool) -> int:
        nonlocal moved
        if enforce_upper:
            sources = np.flatnonzero(counts > upper)
            destinations = np.flatnonzero(counts < upper)
        else:
            sources = np.flatnonzero(counts > lower)
            destinations = np.flatnonzero(counts < lower)
        moves: list[tuple[float, int, int, int, int]] = []
        for source in sources.tolist():
            indices = np.flatnonzero(assignment == source)
            for destination in destinations.tolist():
                if destination == source:
                    continue
                losses = utilities[indices, source] - utilities[indices, destination]
                for local_position, image_index in enumerate(indices.tolist()):
                    moves.append(
                        (
                            float(losses[local_position]),
                            _move_tie(seed, image_index, destination),
                            image_index,
                            source,
                            destination,
                        )
                    )
        moves.sort()
        applied = 0
        for _loss, _tie, image_index, source, destination in moves:
            if int(assignment[image_index]) != source:
                continue
            if enforce_upper:
                if counts[source] <= upper[source] or counts[destination] >= upper[destination]:
                    continue
            else:
                if counts[source] <= lower[source] or counts[destination] >= lower[destination]:
                    continue
            assignment[image_index] = destination
            counts[source] -= 1
            counts[destination] += 1
            applied += 1
            moved += 1
            if enforce_upper and np.all(counts <= upper):
                break
            if not enforce_upper and np.all(counts >= lower):
                break
        return applied

    for _ in range(NUM_CLIENTS + 1):
        if np.all(counts <= upper):
            break
        if apply_moves(enforce_upper=True) == 0:
            raise PreparationError("could not satisfy upper client capacities")
    for _ in range(NUM_CLIENTS + 1):
        if np.all(counts >= lower):
            break
        if apply_moves(enforce_upper=False) == 0:
            raise PreparationError("could not satisfy lower client capacities")
    if np.any(counts < lower) or np.any(counts > upper):
        raise PreparationError(
            f"capacity rebalance failed: counts={counts.tolist()} lower={lower.tolist()} upper={upper.tolist()}"
        )
    total_utility_after = float(utilities[np.arange(num_images), assignment].sum())
    return assignment, {
        "initial_argmax_counts": np.bincount(
            np.argmax(utilities + jitter, axis=1), minlength=num_clients
        ).tolist(),
        "post_rebalance_counts": counts.tolist(),
        "images_moved_for_capacity": moved,
        "utility_before_capacity": total_utility_before,
        "utility_after_capacity": total_utility_after,
    }


def improve_pair_swaps(
    assignment: np.ndarray,
    utilities: np.ndarray,
    *,
    seed: int,
    max_sweeps: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    result = assignment.copy()
    total_swaps = 0
    initial = float(utilities[np.arange(len(result)), result].sum())
    tie_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5A9]))
    tie_keys = tie_rng.random(len(result))
    completed_sweeps = 0
    for sweep in range(max_sweeps):
        sweep_swaps = 0
        for first, second in itertools.combinations(range(NUM_CLIENTS), 2):
            first_indices = np.flatnonzero(result == first)
            second_indices = np.flatnonzero(result == second)
            first_gains = utilities[first_indices, second] - utilities[first_indices, first]
            second_gains = utilities[second_indices, first] - utilities[second_indices, second]
            first_order = np.lexsort((tie_keys[first_indices], -first_gains))
            second_order = np.lexsort((tie_keys[second_indices], -second_gains))
            limit = min(len(first_order), len(second_order))
            if limit == 0:
                continue
            paired_gain = (
                first_gains[first_order[:limit]] + second_gains[second_order[:limit]]
            )
            positive = int(np.sum(paired_gain > 1e-15))
            if positive == 0:
                continue
            swap_first = first_indices[first_order[:positive]]
            swap_second = second_indices[second_order[:positive]]
            result[swap_first] = second
            result[swap_second] = first
            sweep_swaps += positive
        completed_sweeps = sweep + 1
        total_swaps += sweep_swaps
        if sweep_swaps == 0:
            break
    final = float(utilities[np.arange(len(result)), result].sum())
    if final + 1e-12 < initial:
        raise PreparationError("pair-swap optimizer decreased its objective")
    return result, {
        "pair_swap_sweeps": completed_sweeps,
        "accepted_pair_swaps": total_swaps,
        "utility_before_swaps": initial,
        "utility_after_swaps": final,
    }


def pairwise_jsd(counts: np.ndarray) -> dict[str, float]:
    values: dict[str, float] = {}
    for first, second in itertools.combinations(range(NUM_CLIENTS), 2):
        values[f"client_{first}_vs_{second}"] = js_divergence(
            counts[:, first], counts[:, second]
        )
    return values


def audit_candidate(
    dataset: PreparedDataset,
    assignment: np.ndarray,
    owners: np.ndarray,
    args: argparse.Namespace,
    *,
    lower: np.ndarray,
    upper: np.ndarray,
    reference_severity: float,
) -> dict[str, Any]:
    sample_counts = np.bincount(assignment, minlength=NUM_CLIENTS).astype(np.int64)
    presence_counts = np.stack(
        [dataset.presence[assignment == client].sum(axis=0) for client in range(NUM_CLIENTS)],
        axis=1,
    ).astype(np.int64)
    instance_counts = np.stack(
        [
            dataset.instance_counts[assignment == client].sum(axis=0)
            for client in range(NUM_CLIENTS)
        ],
        axis=1,
    ).astype(np.int64)
    presence_severity, presence_entropy, presence_shares = entropy_severity(presence_counts)
    box_severity, box_entropy, box_shares = entropy_severity(instance_counts)
    category_indices = np.arange(dataset.num_categories)
    owner_presence_share = presence_shares[category_indices, owners]
    owner_box_share = box_shares[category_indices, owners]
    max_presence_share = presence_shares.max(axis=1)
    max_box_share = box_shares.max(axis=1)
    effective_clients = np.exp(presence_entropy)
    box_totals_by_client = instance_counts.sum(axis=0)
    image_cv = coefficient_of_variation(sample_counts)
    box_cv = coefficient_of_variation(box_totals_by_client)
    client_fraction = sample_counts / sample_counts.sum()
    integrity_checks = {
        "assignment_length_matches_universe": len(assignment) == dataset.num_images,
        "all_client_ids_valid": bool(np.all((assignment >= 0) & (assignment < NUM_CLIENTS))),
        "image_union_count_matches": int(sample_counts.sum()) == dataset.num_images,
        "client_capacity_bounds_hold": bool(
            np.all(sample_counts >= lower) and np.all(sample_counts <= upper)
        ),
        "presence_totals_preserved": bool(
            np.array_equal(presence_counts.sum(axis=1), dataset.presence.sum(axis=0))
        ),
        "annotation_totals_preserved": bool(
            np.array_equal(
                instance_counts.sum(axis=1), dataset.instance_counts.sum(axis=0)
            )
        ),
        "all_annotations_preserved": int(instance_counts.sum()) == dataset.num_annotations,
        "owner_groups_are_12_each": bool(
            np.array_equal(
                np.bincount(owners, minlength=NUM_CLIENTS),
                np.full(NUM_CLIENTS, NUM_CATEGORIES // NUM_CLIENTS),
            )
        ),
    }
    extreme_checks = {
        "presence_severity_at_least_threshold": presence_severity
        >= args.min_presence_severity,
        "presence_severity_improves_reference": presence_severity - reference_severity
        >= args.min_reference_improvement,
        "box_severity_at_least_threshold": box_severity >= args.min_box_severity,
        "macro_owner_presence_share_at_least_threshold": float(owner_presence_share.mean())
        >= args.min_macro_owner_share,
        "concentrated_category_count_at_least_threshold": int(
            np.sum(max_presence_share >= args.concentrated_share_threshold)
        )
        >= args.min_concentrated_categories,
        "median_effective_clients_at_most_threshold": float(np.median(effective_clients))
        <= args.max_median_effective_clients,
        "image_count_cv_at_most_threshold": image_cv <= args.max_image_count_cv,
        "box_count_cv_at_most_threshold": box_cv <= args.max_box_count_cv,
        "each_client_has_minimum_fraction": float(client_fraction.min())
        >= args.min_client_image_fraction,
    }
    checks = {**integrity_checks, **extreme_checks}
    return {
        "pass": bool(all(checks.values())),
        "condition": CONDITION,
        "checks": checks,
        "thresholds": {
            "min_presence_severity": args.min_presence_severity,
            "min_reference_improvement": args.min_reference_improvement,
            "min_box_severity": args.min_box_severity,
            "min_macro_owner_share": args.min_macro_owner_share,
            "concentrated_share_threshold": args.concentrated_share_threshold,
            "min_concentrated_categories": args.min_concentrated_categories,
            "max_median_effective_clients": args.max_median_effective_clients,
            "max_image_count_cv": args.max_image_count_cv,
            "max_box_count_cv": args.max_box_count_cv,
            "min_client_image_fraction": args.min_client_image_fraction,
        },
        "reference_presence_severity": reference_severity,
        "presence_severity_improvement_over_reference": presence_severity
        - reference_severity,
        "presence_severity_normalized_entropy_complement": presence_severity,
        "box_severity_normalized_entropy_complement": box_severity,
        "macro_owner_presence_share": float(owner_presence_share.mean()),
        "macro_owner_box_share": float(owner_box_share.mean()),
        "macro_max_client_presence_share": float(max_presence_share.mean()),
        "macro_max_client_box_share": float(max_box_share.mean()),
        "categories_at_or_above_concentration_threshold": int(
            np.sum(max_presence_share >= args.concentrated_share_threshold)
        ),
        "median_effective_clients": float(np.median(effective_clients)),
        "mean_effective_clients": float(effective_clients.mean()),
        "image_counts": sample_counts.tolist(),
        "image_fractions": client_fraction.tolist(),
        "image_count_cv": image_cv,
        "box_counts": box_totals_by_client.tolist(),
        "box_count_cv": box_cv,
        "category_coverage_per_client": [
            int(np.sum(presence_counts[:, client] > 0)) for client in range(NUM_CLIENTS)
        ],
        "zero_client_category_pairs": int(np.sum(presence_counts == 0)),
        "client_pairwise_presence_jsd_bits": pairwise_jsd(presence_counts),
        "client_pairwise_box_jsd_bits": pairwise_jsd(instance_counts),
        "per_category": [
            {
                "yolo_index": int(index),
                "coco_category_id": int(dataset.category_ids[index]),
                "name": dataset.category_names[index],
                "owner_client": int(owners[index]),
                "presence_counts": presence_counts[index].tolist(),
                "presence_shares": presence_shares[index].tolist(),
                "owner_presence_share": float(owner_presence_share[index]),
                "max_presence_share": float(max_presence_share[index]),
                "effective_clients": float(effective_clients[index]),
                "box_counts": instance_counts[index].tolist(),
                "box_shares": box_shares[index].tolist(),
                "owner_box_share": float(owner_box_share[index]),
                "max_box_share": float(max_box_share[index]),
            }
            for index in range(dataset.num_categories)
        ],
    }


def counts_for_assignment(
    dataset: PreparedDataset, assignment: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    presence = np.stack(
        [dataset.presence[assignment == client].sum(axis=0) for client in range(NUM_CLIENTS)],
        axis=1,
    ).astype(np.int64)
    boxes = np.stack(
        [
            dataset.instance_counts[assignment == client].sum(axis=0)
            for client in range(NUM_CLIENTS)
        ],
        axis=1,
    ).astype(np.int64)
    return presence, boxes


def make_heatmap_svg(dataset: PreparedDataset, metrics: dict[str, Any]) -> str:
    shares = np.asarray(
        [item["presence_shares"] for item in metrics["per_category"]], dtype=np.float64
    ).T
    cell_width = 22
    cell_height = 28
    left = 95
    top = 45
    width = left + cell_width * dataset.num_categories + 30
    height = top + cell_height * NUM_CLIENTS + 70
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="10" y="22" font-family="sans-serif" font-size="15">Client share of image-level Base-category presence</text>',
    ]
    for client in range(NUM_CLIENTS):
        y = top + client * cell_height
        parts.append(
            f'<text x="10" y="{y + 19}" font-family="sans-serif" font-size="12">client {client}</text>'
        )
        for category in range(dataset.num_categories):
            value = float(shares[client, category])
            red = int(round(247 - 214 * value))
            green = int(round(251 - 138 * value))
            blue = int(round(255 - 62 * value))
            x = left + category * cell_width
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_width}" height="{cell_height}" '
                f'fill="rgb({red},{green},{blue})" stroke="#ddd"><title>'
                f'{dataset.category_names[category]}: {value:.4f}</title></rect>'
            )
    for category in range(dataset.num_categories):
        x = left + category * cell_width + 15
        parts.append(
            f'<text x="{x}" y="{top + cell_height * NUM_CLIENTS + 8}" '
            f'transform="rotate(70 {x},{top + cell_height * NUM_CLIENTS + 8})" '
            f'font-family="sans-serif" font-size="8">{category}:{dataset.category_names[category]}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def validate_shared_yolo_root(dataset: PreparedDataset, root: Path) -> dict[str, Any]:
    root = root.resolve()
    category_map_path = root / "category_map.json"
    labels_meta_path = root / "labels_meta.json"
    labels_dir = root / "labels" / "train2017"
    if not category_map_path.is_file() or not labels_meta_path.is_file() or not labels_dir.is_dir():
        raise PreparationError(f"invalid shared YOLO root: {root}")
    category_map = json.loads(category_map_path.read_text(encoding="utf-8"))
    labels_meta = json.loads(labels_meta_path.read_text(encoding="utf-8"))
    if category_map.get("source_json_sha256") != dataset.source_json_sha256:
        raise PreparationError(
            "shared YOLO category_map source hash does not match the Base JSON; refusing mixed labels"
        )
    if int(category_map.get("num_categories", -1)) != dataset.num_categories:
        raise PreparationError("shared YOLO category count mismatch")
    if int(labels_meta.get("num_label_files", -1)) != dataset.num_images:
        raise PreparationError("shared YOLO label-file count metadata mismatch")
    if int(labels_meta.get("num_annotations", -1)) != dataset.num_annotations:
        raise PreparationError("shared YOLO annotation count metadata mismatch")
    return {
        "root": str(root),
        "category_map": str(category_map_path),
        "category_map_sha256": sha256_file(category_map_path),
        "labels_meta": str(labels_meta_path),
        "labels_meta_sha256": sha256_file(labels_meta_path),
        "labels_tree_sha256": labels_meta.get("labels_tree_sha256"),
        "labels_dir": str(labels_dir),
    }


def is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def load_reference_severity(path: Path | None, fallback: float) -> tuple[float, dict[str, Any]]:
    if path is None:
        return fallback, {"source": "cli_fallback", "value": fallback}
    resolved = path.resolve()
    if not resolved.is_file():
        raise PreparationError(f"reference audit does not exist: {resolved}")
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    key = "presence_severity_normalized_entropy_complement"
    if key not in payload:
        raise PreparationError(f"reference audit lacks {key}: {resolved}")
    value = float(payload[key])
    return value, {
        "source": str(resolved),
        "sha256": sha256_file(resolved),
        "value": value,
    }


def write_count_csvs(
    directory: Path,
    dataset: PreparedDataset,
    owners: np.ndarray,
    presence: np.ndarray,
    boxes: np.ndarray,
) -> None:
    header = [
        "yolo_index",
        "coco_category_id",
        "category_name",
        "owner_client",
        "global",
    ] + [f"client_{client}" for client in range(NUM_CLIENTS)]
    presence_rows = []
    box_rows = []
    for index in range(dataset.num_categories):
        common = [
            index,
            dataset.category_ids[index],
            dataset.category_names[index],
            int(owners[index]),
        ]
        presence_rows.append(common + [int(presence[index].sum())] + presence[index].tolist())
        box_rows.append(common + [int(boxes[index].sum())] + boxes[index].tolist())
    atomic_write_csv(directory / "presence_counts.csv", header, presence_rows)
    atomic_write_csv(directory / "instance_counts.csv", header, box_rows)


def write_cooccurrence_csv(directory: Path, dataset: PreparedDataset, owners: np.ndarray) -> None:
    presence = dataset.presence.astype(np.int64)
    cooccurrence = presence.T @ presence
    rows = []
    for first, second in itertools.combinations(range(dataset.num_categories), 2):
        rows.append(
            [
                first,
                dataset.category_names[first],
                int(owners[first]),
                second,
                dataset.category_names[second],
                int(owners[second]),
                int(cooccurrence[first, second]),
                int(owners[first] == owners[second]),
            ]
        )
    atomic_write_csv(
        directory / "cooccurrence_counts.csv",
        [
            "first_yolo_index",
            "first_name",
            "first_owner",
            "second_yolo_index",
            "second_name",
            "second_owner",
            "global_image_cooccurrence",
            "same_owner_group",
        ],
        rows,
    )


def regular_file_storage(root: Path) -> dict[str, int]:
    files = 0
    bytes_total = 0
    symlinks = 0
    # Never traverse the two external dataset-directory symlinks per client.
    for directory, directory_names, file_names in os.walk(root, followlinks=False):
        base = Path(directory)
        for name in list(directory_names):
            path = base / name
            if path.is_symlink():
                symlinks += 1
        for name in file_names:
            path = base / name
            if path.is_symlink():
                symlinks += 1
            else:
                files += 1
                bytes_total += path.stat().st_size
    return {"regular_file_count": files, "regular_file_bytes": bytes_total, "symlink_count": symlinks}


def write_outputs(
    dataset: PreparedDataset,
    owners: np.ndarray,
    group_solver: dict[str, Any],
    candidates: Sequence[Candidate],
    selected: Candidate,
    output_root: Path,
    shared: dict[str, Any],
    reference: dict[str, Any],
    args: argparse.Namespace,
    started: float,
) -> None:
    output_parent = output_root.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.tmp-", dir=output_parent))
    condition_dir = stage / CONDITION
    condition_dir.mkdir(parents=True)
    try:
        assignment = selected.assignment
        metrics = selected.metrics
        presence, boxes = counts_for_assignment(dataset, assignment)
        ordered = np.argsort(dataset.image_ids)
        atomic_write_csv(
            condition_dir / "assignment.csv",
            ["image_id", "client_id", "relative_image_path"],
            (
                (
                    int(dataset.image_ids[index]),
                    int(assignment[index]),
                    dataset.relative_image_paths[index].as_posix(),
                )
                for index in ordered
            ),
        )
        atomic_write_csv(
            condition_dir / "category_groups.csv",
            ["yolo_index", "coco_category_id", "category_name", "owner_client"],
            (
                (
                    index,
                    dataset.category_ids[index],
                    dataset.category_names[index],
                    int(owners[index]),
                )
                for index in range(dataset.num_categories)
            ),
        )
        write_count_csvs(condition_dir, dataset, owners, presence, boxes)
        write_cooccurrence_csv(condition_dir, dataset, owners)
        atomic_write_json(condition_dir / "audit.json", metrics)
        atomic_write_json(
            condition_dir / "candidate_metrics.json",
            {
                "selection_protocol": [
                    "candidate_a_exact_equal_capacity",
                    "candidate_b_capacity_plus_or_minus_10_percent",
                ],
                "selection_rule": "first_candidate_passing_predeclared_QA",
                "selected": selected.name,
                "candidates": {
                    candidate.name: {
                        "policy": candidate.policy,
                        "pass": candidate.metrics["pass"],
                        "metrics": candidate.metrics,
                    }
                    for candidate in candidates
                },
            },
        )
        atomic_write_text(condition_dir / "presence_heatmap.svg", make_heatmap_svg(dataset, metrics))

        clients_meta: dict[str, dict[str, Any]] = {}
        final_condition = output_root / CONDITION
        for client in range(NUM_CLIENTS):
            indices = np.flatnonzero(assignment == client)
            indices = indices[np.argsort(dataset.image_ids[indices])]
            yolo_stage = condition_dir / "yolo" / f"client_{client}"
            yolo_final = final_condition / "yolo" / f"client_{client}"
            (yolo_stage / "images").mkdir(parents=True, exist_ok=True)
            (yolo_stage / "labels").mkdir(parents=True, exist_ok=True)
            os.symlink(
                dataset.images_dir,
                yolo_stage / "images" / "train2017",
                target_is_directory=True,
            )
            os.symlink(
                Path(shared["labels_dir"]),
                yolo_stage / "labels" / "train2017",
                target_is_directory=True,
            )
            image_lines = [
                str(yolo_final / "images" / "train2017" / dataset.relative_image_paths[index])
                for index in indices
            ]
            image_list = final_condition / f"client_{client}.txt"
            data_yaml = final_condition / f"client_{client}.yaml"
            atomic_write_text(
                condition_dir / f"client_{client}.txt", "\n".join(image_lines) + "\n"
            )
            atomic_write_yaml(
                condition_dir / f"client_{client}.yaml",
                {
                    "path": str(yolo_final),
                    "train": str(image_list),
                    "val": str(args.yaml_val.resolve()) if args.yaml_val else None,
                    "test": None,
                    "nc": dataset.num_categories,
                    "names": dataset.category_names,
                },
            )
            clients_meta[str(client)] = {
                "client_id": client,
                "sample_count": int(len(indices)),
                "annotation_count": int(boxes[:, client].sum()),
                "box_count": int(boxes[:, client].sum()),
                "category_coverage": int(np.sum(presence[:, client] > 0)),
                "yaml": str(data_yaml),
                "image_list": str(image_list),
                "yolo_root": str(yolo_final),
            }

        assignment_sha = sha256_file(condition_dir / "assignment.csv")
        meta = {
            "schema_version": SCHEMA_VERSION,
            "condition": CONDITION,
            "audit_pass": bool(metrics["pass"]),
            "partition": {
                "method": "base_category_owner_shards_multilabel_whole_image_assignment",
                "seed": args.seed,
                "num_clients": NUM_CLIENTS,
                "atomic_unit": "image",
                "uses_primary_class": False,
                "deletes_or_masks_annotations": False,
                "duplicates_images": False,
                "selected_candidate": selected.name,
                "selected_capacity_policy": selected.policy,
                "category_group_solver": group_solver,
                "owner_groups": {
                    str(client): np.flatnonzero(owners == client).astype(int).tolist()
                    for client in range(NUM_CLIENTS)
                },
            },
            "dataset": {
                "name": "OV-COCO-2017-Base-full-universe",
                "source_json": str(dataset.source_json),
                "source_json_sha256": dataset.source_json_sha256,
                "images_dir": str(dataset.images_dir),
                "num_images": dataset.num_images,
                "num_annotations": dataset.num_annotations,
                "num_categories": dataset.num_categories,
                "filtering": dataset.filtering,
                "categories": [
                    {
                        "yolo_index": index,
                        "coco_category_id": dataset.category_ids[index],
                        "name": dataset.category_names[index],
                        "owner_client": int(owners[index]),
                    }
                    for index in range(dataset.num_categories)
                ],
            },
            "clients": clients_meta,
            "assignment_sha256": assignment_sha,
            "shared_yolo_labels": shared,
            "reference_partition": reference,
            "novel_leakage_guard": {
                "partition_inputs": ["48-class Base train COCO JSON"],
                "reads_novel_annotations": False,
                "reads_all_class_annotations": False,
                "reads_validation_annotations": False,
                "reads_image_pixels_for_partitioning": False,
                "uses_novel_AP_for_selection": False,
            },
            "storage_contract": {
                "copies_images": False,
                "copies_yolo_labels": False,
                "writes_client_coco_json": False,
                "output_root": str(output_root),
                "forbidden_write_prefix": str(args.forbid_write_prefix.resolve()),
                "work_bytes_written_by_program": 0,
            },
        }
        atomic_write_json(condition_dir / "meta.json", meta)
        atomic_write_json(
            stage / "source_meta.json",
            {
                "schema_version": SCHEMA_VERSION,
                "created_utc_epoch_seconds": int(time.time()),
                "command": sys.argv,
                "python": sys.version,
                "platform": platform.platform(),
                "numpy_version": np.__version__,
                "script": str(Path(__file__).resolve()),
                "script_sha256": sha256_file(Path(__file__).resolve()),
                "source_json": str(dataset.source_json),
                "source_json_sha256": dataset.source_json_sha256,
                "shared_yolo_labels": shared,
                "reference_partition": reference,
            },
        )
        index = {
            "schema_version": SCHEMA_VERSION,
            "seed": args.seed,
            "num_clients": NUM_CLIENTS,
            "pass": bool(metrics["pass"]),
            "condition": CONDITION,
            "selected_candidate": selected.name,
            "conditions": {
                CONDITION: {
                    "directory": str(output_root / CONDITION),
                    "meta": str(output_root / CONDITION / "meta.json"),
                    "audit": str(output_root / CONDITION / "audit.json"),
                    "pass": bool(metrics["pass"]),
                    "alpha": None,
                    "method": "base_category_owner_shards",
                    "clients": clients_meta,
                }
            },
            "elapsed_seconds": time.time() - started,
        }
        atomic_write_json(stage / "index.json", index)
        # Explicit list prevents accidental traversal/hashing of the external
        # 107k-file shared-label directory through a symlink.
        core_files = [
            condition_dir / "assignment.csv",
            condition_dir / "category_groups.csv",
            condition_dir / "presence_counts.csv",
            condition_dir / "instance_counts.csv",
            condition_dir / "cooccurrence_counts.csv",
            condition_dir / "audit.json",
            condition_dir / "candidate_metrics.json",
            condition_dir / "presence_heatmap.svg",
            condition_dir / "meta.json",
        ]
        for client in range(NUM_CLIENTS):
            core_files.extend(
                [
                    condition_dir / f"client_{client}.txt",
                    condition_dir / f"client_{client}.yaml",
                ]
            )
        write_sha256sums(condition_dir, core_files)
        atomic_write_json(
            stage / "storage_audit.json",
            {
                **regular_file_storage(stage),
                "copies_images": False,
                "copies_yolo_labels": False,
                "writes_client_coco_json": False,
                "work_bytes_written_by_program": 0,
                "external_read_only_references": [
                    str(dataset.source_json),
                    str(dataset.images_dir),
                    shared["labels_dir"],
                    str(args.yaml_val.resolve()) if args.yaml_val else None,
                ],
            },
        )
        write_sha256sums(
            stage,
            [stage / "index.json", stage / "source_meta.json", stage / "storage_audit.json"],
        )
        os.replace(stage, output_root)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a manifest-only extreme four-client OV-COCO Base partition.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--base-json", required=True, type=Path)
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--shared-yolo-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--yaml-val", type=Path)
    parser.add_argument("--reference-audit", type=Path)
    parser.add_argument("--reference-severity", type=float, default=0.408365)
    parser.add_argument("--forbid-write-prefix", type=Path, default=Path(_research_os.path.expandvars('${WORK_ROOT}')))
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--expected-num-categories", type=int, default=NUM_CATEGORIES)
    parser.add_argument("--invalid-annotation-policy", choices=("error", "drop"), default="drop")
    parser.add_argument("--bbox-outside-policy", choices=("clip", "error"), default="clip")
    parser.add_argument("--include-crowd", action="store_true")
    parser.add_argument("--skip-image-check", action="store_true")
    parser.add_argument("--group-restarts", type=int, default=48)
    parser.add_argument("--group-max-swaps", type=int, default=64)
    parser.add_argument("--presence-balance-weight", type=float, default=0.20)
    parser.add_argument("--box-balance-weight", type=float, default=0.10)
    parser.add_argument("--utility-presence-weight", type=float, default=0.70)
    parser.add_argument("--utility-box-weight", type=float, default=0.30)
    parser.add_argument("--pair-swap-sweeps", type=int, default=8)
    parser.add_argument("--flexible-capacity-relative", type=float, default=0.10)
    parser.add_argument("--min-presence-severity", type=float, default=0.70)
    parser.add_argument("--min-reference-improvement", type=float, default=0.20)
    parser.add_argument("--min-box-severity", type=float, default=0.60)
    parser.add_argument("--min-macro-owner-share", type=float, default=0.88)
    parser.add_argument("--concentrated-share-threshold", type=float, default=0.85)
    parser.add_argument("--min-concentrated-categories", type=int, default=36)
    parser.add_argument("--max-median-effective-clients", type=float, default=1.7)
    parser.add_argument("--max-image-count-cv", type=float, default=0.10)
    parser.add_argument("--max-box-count-cv", type=float, default=0.15)
    parser.add_argument("--min-client-image-fraction", type=float, default=0.20)
    parser.add_argument("--fail-on-qa", action="store_true")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.seed < 0:
        raise PreparationError("--seed must be non-negative")
    if args.expected_num_categories != NUM_CATEGORIES:
        raise PreparationError("this registered split requires exactly 48 Base categories")
    if args.group_restarts < 1 or args.group_max_swaps < 0 or args.pair_swap_sweeps < 0:
        raise PreparationError("optimizer iteration counts are invalid")
    if not math.isclose(
        args.utility_presence_weight + args.utility_box_weight, 1.0, rel_tol=0.0, abs_tol=1e-12
    ):
        raise PreparationError("utility presence and box weights must sum to 1")
    if not 0.0 <= args.flexible_capacity_relative <= 0.25:
        raise PreparationError("--flexible-capacity-relative must be within [0, 0.25]")
    output = args.output_root.resolve()
    forbidden = args.forbid_write_prefix.resolve()
    if is_within(output, forbidden):
        raise PreparationError(
            f"output root {output} is under forbidden write prefix {forbidden}; use HOME"
        )
    if output.exists() or output.is_symlink():
        raise PreparationError(f"refusing to overwrite existing output root: {output}")
    if args.yaml_val and not args.yaml_val.resolve().is_file():
        raise PreparationError(f"validation image list missing: {args.yaml_val.resolve()}")


def run(args: argparse.Namespace) -> int:
    validate_args(args)
    started = time.time()
    dataset = load_base_dataset(args)
    if dataset.num_categories != NUM_CATEGORIES:
        raise PreparationError("Base category count is not 48")
    shared = validate_shared_yolo_root(dataset, args.shared_yolo_root)
    reference_severity, reference = load_reference_severity(
        args.reference_audit, args.reference_severity
    )
    LOGGER.info("Optimizing four category-owner groups")
    owners, group_solver = optimize_category_owners(
        dataset,
        seed=args.seed,
        restarts=args.group_restarts,
        max_swaps=args.group_max_swaps,
        presence_balance_weight=args.presence_balance_weight,
        box_balance_weight=args.box_balance_weight,
    )
    LOGGER.info("Building image-to-client utilities")
    utilities = owner_utilities(
        dataset,
        owners,
        args.utility_presence_weight,
        args.utility_box_weight,
    )
    num_images = dataset.num_images
    base, remainder = divmod(num_images, NUM_CLIENTS)
    exact = np.full(NUM_CLIENTS, base, dtype=np.int64)
    if remainder:
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, 0xCA9]))
        exact[rng.permutation(NUM_CLIENTS)[:remainder]] += 1
    flexible_delta = args.flexible_capacity_relative
    flexible_lower = np.full(
        NUM_CLIENTS, math.floor((num_images / NUM_CLIENTS) * (1.0 - flexible_delta)), dtype=np.int64
    )
    flexible_upper = np.full(
        NUM_CLIENTS, math.ceil((num_images / NUM_CLIENTS) * (1.0 + flexible_delta)), dtype=np.int64
    )
    policies = [
        ("candidate_a_exact_equal_capacity", "exact_equal_image_capacity", exact, exact),
        (
            "candidate_b_capacity_plus_or_minus_10_percent",
            f"image_capacity_plus_or_minus_{100.0 * flexible_delta:.1f}_percent",
            flexible_lower,
            flexible_upper,
        ),
    ]
    candidates: list[Candidate] = []
    selected: Candidate | None = None
    for position, (name, policy, lower, upper) in enumerate(policies):
        LOGGER.info("Generating %s", name)
        assignment, capacity_solver = rebalance_assignment(
            utilities, lower, upper, seed=args.seed + position
        )
        assignment, swap_solver = improve_pair_swaps(
            assignment,
            utilities,
            seed=args.seed + position,
            max_sweeps=args.pair_swap_sweeps,
        )
        metrics = audit_candidate(
            dataset,
            assignment,
            owners,
            args,
            lower=lower,
            upper=upper,
            reference_severity=reference_severity,
        )
        metrics["candidate_name"] = name
        metrics["capacity_policy"] = policy
        metrics["capacity_lower"] = lower.tolist()
        metrics["capacity_upper"] = upper.tolist()
        metrics["capacity_solver"] = capacity_solver
        metrics["swap_solver"] = swap_solver
        candidate = Candidate(name=name, policy=policy, assignment=assignment, metrics=metrics)
        candidates.append(candidate)
        LOGGER.info(
            "%s pass=%s S_presence=%.6f S_box=%.6f owner=%.6f concentrated=%d",
            name,
            metrics["pass"],
            metrics["presence_severity_normalized_entropy_complement"],
            metrics["box_severity_normalized_entropy_complement"],
            metrics["macro_owner_presence_share"],
            metrics["categories_at_or_above_concentration_threshold"],
        )
        if selected is None and metrics["pass"]:
            selected = candidate
    if selected is None:
        selected = max(
            candidates,
            key=lambda item: (
                item.metrics["presence_severity_normalized_entropy_complement"],
                item.metrics["macro_owner_presence_share"],
            ),
        )
        LOGGER.warning(
            "No candidate passed strict QA; retaining best candidate for diagnosis with pass=false"
        )
    write_outputs(
        dataset,
        owners,
        group_solver,
        candidates,
        selected,
        args.output_root.resolve(),
        shared,
        reference,
        args,
        started,
    )
    passed = bool(selected.metrics["pass"])
    LOGGER.info(
        "Finished: output=%s selected=%s pass=%s elapsed=%.1fs",
        args.output_root.resolve(),
        selected.name,
        passed,
        time.time() - started,
    )
    return 2 if args.fail_on_qa and not passed else 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    try:
        return run(args)
    except (PreparationError, OSError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
