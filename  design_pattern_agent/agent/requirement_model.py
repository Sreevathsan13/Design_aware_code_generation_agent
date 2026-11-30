"""E1 canonical requirement model v1: offline structural validation.

Source offsets use Python string indices, start inclusive and end exclusive.
Validation checks structural provenance, not semantic entailment or completeness.
"""
from __future__ import annotations

import math
import re
from typing import Any

SCHEMA_VERSION = "1.0"
CORE_CATEGORIES = frozenset({
    "functional", "quality", "constraint", "business_rule",
    "data", "verification", "domain",
})
RELATION_TYPES = frozenset({"depends_on", "refines", "conflicts_with", "duplicates", "constrains"})
MODALITIES = frozenset({"mandatory", "prohibited", "advisory", "unspecified"})
ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")
CATEGORY_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$")


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _json_value(value: Any, depth: int = 0) -> bool:
    if depth > 8:
        return False
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return len(value) <= 100 and all(_json_value(item, depth + 1) for item in value)
    if isinstance(value, dict):
        return len(value) <= 100 and all(
            isinstance(key, str) and _json_value(item, depth + 1)
            for key, item in value.items()
        )
    return False


def validate_requirement_model(model: Any, source_text: Any) -> dict[str, Any]:
    """Validate a versioned requirement artifact without inferring semantics.

    Expected root: schema_version, classification_registry, requirements.
    Categories are explicit, hierarchical and extensible through the registry.
    """
    errors: list[str] = []
    if not isinstance(source_text, str) or not source_text.strip():
        errors.append("source_text must be a nonempty string")
    valid_source = isinstance(source_text, str)

    if not isinstance(model, dict):
        errors.append("model must be an object")
        return {"valid": False, "errors": list(dict.fromkeys(errors))}

    if model.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must equal {SCHEMA_VERSION!r}")
    allowed_root = {"schema_version", "classification_registry", "requirements"}
    for key in model.keys() - allowed_root:
        errors.append(f"unknown root field: {key}")

    registry = model.get("classification_registry")
    if not isinstance(registry, list):
        errors.append("classification_registry must be a list")
        registry = []
    registry_ids: set[str] = set()
    registry_parents: dict[str, str | None] = {}
    for i, item in enumerate(registry):
        path = f"classification_registry[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{path} must be an object")
            continue
        cat = item.get("id")
        if not _nonempty(cat) or CATEGORY_PATTERN.fullmatch(cat) is None:
            errors.append(f"{path}.id must be a valid category path")
            continue
        if cat in registry_ids:
            errors.append(f"duplicate category: {cat}")
        registry_ids.add(cat)
        if not _nonempty(item.get("definition")):
            errors.append(f"{path}.definition must be nonempty")
        parent = item.get("parent")
        expected_parent = cat.rpartition(".")[0] or None
        if not (parent is None or isinstance(parent, str)) or parent != expected_parent:
            errors.append(f"{path}.parent must be {expected_parent!r}")
            parent = None
        registry_parents[cat] = parent
        for key in item.keys() - {"id", "definition", "parent"}:
            errors.append(f"{path} has unknown field {key}")
    for cat, parent in registry_parents.items():
        if parent is not None and parent not in registry_ids:
            errors.append(f"category {cat} has unregistered parent {parent}")

    reqs = model.get("requirements")
    if not isinstance(reqs, list):
        errors.append("requirements must be a list")
        reqs = []
    if not reqs:
        errors.append("requirements must contain at least one item")

    ids: set[str] = set()
    parent_links: dict[str, str] = {}
    pending_links: list[tuple[str, str, str]] = []
    for i, req in enumerate(reqs):
        path = f"requirements[{i}]"
        if not isinstance(req, dict):
            errors.append(f"{path} must be an object")
            continue
        rid = req.get("id")
        usable_id = _nonempty(rid) and ID_PATTERN.fullmatch(rid) is not None
        if not usable_id:
            errors.append(f"{path}.id must be a valid identifier")
        elif rid in ids:
            errors.append(f"duplicate requirement id: {rid}")
            usable_id = False
        else:
            ids.add(rid)

        if not _nonempty(req.get("statement")):
            errors.append(f"{path}.statement must be nonempty")
        labels = req.get("classifications")
        if not isinstance(labels, list) or not labels:
            errors.append(f"{path}.classifications must be a nonempty list")
        else:
            seen_labels: set[str] = set()
            for j, label in enumerate(labels):
                if not isinstance(label, str) or label not in registry_ids:
                    errors.append(f"{path}.classifications[{j}] is not registered")
                elif label in seen_labels:
                    errors.append(f"{path}.classifications contains duplicates")
                else:
                    seen_labels.add(label)

        src = req.get("source")
        if not isinstance(src, dict):
            errors.append(f"{path}.source must be an object")
        else:
            start, end, quote = src.get("start"), src.get("end"), src.get("quote")
            offsets_valid = (
                type(start) is int and type(end) is int
                and start >= 0 and end > start
                and valid_source and end <= len(source_text)
            )
            if not offsets_valid:
                errors.append(f"{path}.source has invalid offsets")
            elif not isinstance(quote, str) or source_text[start:end] != quote:
                errors.append(f"{path}.source.quote does not match source_text span")
            for key in src.keys() - {"start", "end", "quote"}:
                errors.append(f"{path}.source has unknown field {key}")

        attrs = req.get("attributes", {})
        if not isinstance(attrs, dict) or not _json_value(attrs):
            errors.append(f"{path}.attributes must be a JSON-compatible object")
        obligation = req.get("obligation")
        if obligation is not None:
            if not isinstance(obligation, dict) or not _json_value(obligation):
                errors.append(f"{path}.obligation must be a JSON-compatible object")
            else:
                permitted = {"actor", "action", "target", "conditions", "expected_outcome", "failure_outcome"}
                for key in obligation.keys() - permitted:
                    errors.append(f"{path}.obligation has unknown field {key}")
                for key in ("actor", "action", "target", "expected_outcome", "failure_outcome"):
                    if key in obligation and obligation[key] is not None and not _nonempty(obligation[key]):
                        errors.append(f"{path}.obligation.{key} must be a nonempty string or null")
                if "conditions" in obligation and (
                    not isinstance(obligation["conditions"], list)
                    or not all(_nonempty(x) for x in obligation["conditions"])
                ):
                    errors.append(f"{path}.obligation.conditions must be a list of nonempty strings")

        modality = req.get("modality", "unspecified")
        if not isinstance(modality, str) or modality not in MODALITIES:
            errors.append(f"{path}.modality is invalid")
        parent = req.get("parent_id")
        if parent is not None:
            if not _nonempty(parent):
                errors.append(f"{path}.parent_id must be nonempty or null")
            elif usable_id:
                parent_links[rid] = parent
                pending_links.append((path, rid, parent))
        relations = req.get("relationships", [])
        if not isinstance(relations, list):
            errors.append(f"{path}.relationships must be a list")
        else:
            for j, rel in enumerate(relations):
                rpath = f"{path}.relationships[{j}]"
                if (not isinstance(rel, dict)
                    or not isinstance(rel.get("type"), str)
                    or rel.get("type") not in RELATION_TYPES
                    or not _nonempty(rel.get("target_id"))):
                    errors.append(f"{rpath} must contain a valid type and target_id")
                elif usable_id:
                    pending_links.append((rpath, rid, rel["target_id"]))
                if isinstance(rel, dict) and rel.keys() - {"type", "target_id"}:
                    errors.append(f"{rpath} contains unknown fields")
        allowed = {"id", "statement", "classifications", "source", "attributes", "obligation", "modality", "parent_id", "relationships"}
        for key in req.keys() - allowed:
            errors.append(f"{path} has unknown field {key}")

    for path, rid, target in pending_links:
        if target not in ids:
            errors.append(f"{path} references missing requirement {target}")
        if target == rid:
            errors.append(f"{path} must not reference itself")
    for rid in parent_links:
        visited: set[str] = set()
        node = rid
        while node in parent_links:
            if node in visited:
                errors.append(f"parent hierarchy contains a cycle involving {node}")
                break
            visited.add(node)
            node = parent_links[node]

    return {"valid": not errors, "errors": list(dict.fromkeys(errors))}
