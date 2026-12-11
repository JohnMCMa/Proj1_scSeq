"""Label curation maps: source annotation → project L1 vocabulary.

The cross-corpus CELLxGENE files (Eryilmaz 2026 vaccine PBMC, Fachrul et al.
Indonesia) carry their own cell-type annotations, which must be mapped to the
project's L1 vocabulary (Hao et al. ``celltype.l1``) before evaluation. The
maps are manually curated (one entry per source class; 100% of source classes
covered, verified against the file at curation time), stored next to the
manifest as ``data/manifests/label_maps/{source_dataset}.yaml``, and approved
by the user (2026-12-10; review record in ``docs/FINETUNE_PLAN.md`` §9).

Labels enter the project only at evaluation time (scVI/totalVI are
unsupervised). Consumers:

* golden-fixture generation (``scripts/make_golden_subset.py``),
* cross-corpus transfer evaluation (``scripts/run_transfer.py``, plan rows
  R11/R12).

This module is pure (PyYAML + NumPy + stdlib) so it runs in the 3.9 test venv —
the same dependency layering as ``data.py``. The 100% coverage invariant:
:class:`LabelMap.entries` must cover **every** source value present in the
data; any unmapped value (including NaN) raises :class:`ValueError` rather
than silently producing a bogus class.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

__all__ = [
    "PROJECT_L1",
    "LabelMap",
    "load_label_map",
    "label_map_for_dataset",
    "map_labels",
    "composition",
]

#: Project L1 vocabulary (Hao et al. 2021 ``celltype.l1``): the 7 gate
#: categories of ``gating.py`` plus ``other`` (platelets etc.). This is the
#: only target vocabulary the label maps are allowed to use.
PROJECT_L1: tuple[str, ...] = (
    "Mono",
    "CD4 T",
    "CD8 T",
    "DC",
    "NK",
    "B",
    "other T",
    "other",
)

#: The only target vocabulary supported as of the transfer plan (2026-12-10).
_MAPPINGS = {"project_l1": PROJECT_L1}

_REPO_ROOT = Path(__file__).resolve().parents[2]


class _DuplicateKeySafeLoader(yaml.SafeLoader):
    """SafeLoader that raises on duplicate mapping keys at any depth.

    ``yaml.safe_load`` silently keeps the *last* duplicate; a curated,
    user-approved curation artifact must not depend on that.
    """


def _construct_mapping_dup_check(loader: yaml.SafeLoader, node: yaml.Node) -> dict:
    seen: set = set()
    for key_node, _value_node in node.value:
        key = loader.construct_object(key_node)
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key {key!r} in YAML mapping", key_node.start_mark
            )
        seen.add(key)
    return yaml.SafeLoader.construct_mapping(loader, node)


# PyYAML 6 renamed the resolver's mapping-tag attribute to ``*_TAG``; accept
# either spelling (the tag itself is a YAML-spec constant).
_MAPPING_TAG = getattr(yaml.resolver.BaseResolver, "DEFAULT_MAPPING_TAG", None) or getattr(
    yaml.resolver.BaseResolver, "DEFAULT_MAPPING", "tag:yaml.org,2002:map"
)
_DuplicateKeySafeLoader.add_constructor(_MAPPING_TAG, _construct_mapping_dup_check)


@dataclass(frozen=True)
class LabelMap:
    """One curated source-annotation → project-vocabulary map.

    Attributes mirror the YAML fields; ``entries`` maps each source value
    (exact string as it appears in the file's ``source_column``) to a target
    class. Immutability keeps approved maps unmutatable by accident.
    """

    source_column: str
    source_dataset: str
    maps_to: str
    approved: str
    entries: dict[str, str] = field(repr=False)

    def target_vocabulary(self) -> tuple[str, ...]:
        return _MAPPINGS[self.maps_to]


def load_label_map(path: str | Path) -> LabelMap:
    """Load and validate a label-map YAML file.

    Raises ``ValueError`` for missing fields, an unsupported ``maps_to``, or a
    target class outside the declared vocabulary; raises
    ``yaml.constructor.ConstructorError`` for duplicate keys.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.load(fh, Loader=_DuplicateKeySafeLoader) or {}
    for required in ("source_column", "source_dataset", "maps_to", "approved", "entries"):
        if not doc.get(required):
            raise ValueError(f"{path}: missing required field {required!r}")
    maps_to = doc["maps_to"]
    if maps_to not in _MAPPINGS:
        raise ValueError(
            f"{path}: unsupported maps_to {maps_to!r}; known: {sorted(_MAPPINGS)}"
        )
    entries = dict(doc["entries"])
    if not all(isinstance(k, str) and isinstance(v, str) for k, v in entries.items()):
        raise ValueError(f"{path}: every entry must be a string→string pair")
    vocab = _MAPPINGS[maps_to]
    unknown = sorted({v for v in entries.values() if v not in vocab})
    if unknown:
        raise ValueError(
            f"{path}: target classes outside the {maps_to} vocabulary: {unknown}"
        )
    return LabelMap(
        source_column=str(doc["source_column"]),
        source_dataset=str(doc["source_dataset"]),
        maps_to=maps_to,
        approved=str(doc["approved"]),
        entries=entries,
    )


def label_map_for_dataset(source_dataset: str, root: str | Path | None = None) -> LabelMap:
    """Resolve the curated map for a manifest dataset key.

    Maps live at ``data/manifests/label_maps/{source_dataset}.yaml``; a missing
    file is a hard error (a new corpus needs a curated, approved map before it
    can be evaluated).
    """
    root = Path(root) if root is not None else _REPO_ROOT
    path = root / "data" / "manifests" / "label_maps" / f"{source_dataset}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"no curated label map for dataset {source_dataset!r} at {path}; "
            "curate + approve one (see docs/FINETUNE_PLAN.md §9) before use"
        )
    lm = load_label_map(path)
    if lm.source_dataset != source_dataset:
        raise ValueError(
            f"{path}: source_dataset {lm.source_dataset!r} != requested {source_dataset!r}"
        )
    return lm


def map_labels(values: Sequence[Any], label_map: LabelMap) -> np.ndarray:
    """Map source-annotation values to the target vocabulary.

    Enforces the 100% coverage invariant: ANY value absent from
    ``label_map.entries`` (including NaN) raises ``ValueError`` naming the
    offending values. Returns a 1-D object-dtype NumPy array of target-class
    strings, in input order (deterministic dict lookup — same input → same
    output, per the seed/determinism policy).
    """
    arr = np.asarray(values, dtype=object).ravel()
    entries = label_map.entries
    out = np.empty(arr.shape, dtype=object)
    unmapped: dict[str, int] = {}
    for i, v in enumerate(arr.tolist()):
        target = entries.get(v)
        if target is None:
            key = v if isinstance(v, str) else repr(v)
            unmapped[key] = unmapped.get(key, 0) + 1
        else:
            out[i] = target
    if unmapped:
        detail = "; ".join(
            f"{k} x{n}" for k, n in sorted(unmapped.items(), key=lambda kv: (-kv[1], kv[0]))
        )
        raise ValueError(
            f"label map {label_map.source_dataset!r} (column {label_map.source_column!r}) "
            f"fails the 100% coverage invariant: {sum(unmapped.values())} of {arr.size} "
            f"values unmapped: {detail}"
        )
    return out


def composition(values: Sequence[Any], label_map: LabelMap) -> dict[str, dict[str, int]]:
    """Per-target-class breakdown of the source classes observed in ``values``.

    For the WRITUP's "the `other` composition differs per corpus" reporting.
    Outer keys: target classes present in the map file, in file (entry) order,
    limited to targets with at least one observed cell; inner keys: observed
    source classes in file order with their cell counts. Raises like
    :func:`map_labels` on unmapped values.
    """
    arr = np.asarray(values, dtype=object).ravel()
    # First-appearance order of targets in the (approved) file.
    target_order: list[str] = []
    for _src, tgt in label_map.entries.items():
        if tgt not in target_order:
            target_order.append(tgt)
    comp: dict[str, dict[str, int]] = {t: {} for t in target_order}
    for v in arr.tolist():
        target = label_map.entries.get(v)
        if target is None:
            key = v if isinstance(v, str) else repr(v)
            raise ValueError(
                f"label map {label_map.source_dataset!r} fails the 100% coverage "
                f"invariant: unmapped value {key!r}"
            )
        bucket = comp[target]
        src = v if isinstance(v, str) else repr(v)
        bucket[src] = bucket.get(src, 0) + 1
    return {t: c for t, c in comp.items() if c}
