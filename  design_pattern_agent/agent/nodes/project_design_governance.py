
"""
Project Design Governance
=========================

Phase 4 of the constraint-governed software generation pipeline.

The LLM proposes a physical project design.
This module validates the proposal against accepted upstream
contracts and local project-integrity constraints.

This module does not:
- Call an LLM.
- Select architecture or GoF patterns.
- Generate code.
- Execute build or test commands.
- Claim that a file plan proves runtime architecture compliance.

Public API:
    govern_project_design(
        requirement,
        analysis,
        architecture,
        pattern_details,
        design,
        schema_validation=None,
        requirement_governance=None,
    ) -> dict
"""
from agent.diagnostics import observed_governance

import re
from agent.coverage import project_coverage
from agent.technology_constraints import ALIASES
from agent.technology_constraints import detect_constraints, design_constraint_errors
from pathlib import PurePosixPath
from typing import Any


TECHNOLOGY_FIELDS = (
    "languages",
    "frameworks",
    "databases",
    "build_tools",
    "test_tools",
    "other",
)

SOURCE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java",
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift",
    ".kt", ".kts", ".scala", ".dart", ".vue",
    ".svelte", ".html", ".css", ".scss", ".sql",
}

TECHNOLOGY_ALIASES = {field: {alias: name for name, aliases in names.items() for alias in aliases}
                    for field, names in ALIASES.items()}


def _clean(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _key(value: Any) -> str:
    return re.sub(
        r"[\s._-]+",
        "",
        _clean(value).casefold(),
    )


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _path(value: Any) -> str:
    """
    Validate and normalize a relative POSIX-style project path.

    Reject absolute paths, traversal, empty segments,
    control characters, and Windows drive paths.
    """
    raw = _clean(value)

    if not raw:
        raise ValueError("Empty file path.")

    if "\x00" in raw or any(
        ord(character) < 32 for character in raw
    ):
        raise ValueError("Control character in file path.")

    if raw.startswith(("/", "\\")):
        raise ValueError("Absolute file path.")

    if re.match(r"^[A-Za-z]:", raw):
        raise ValueError("Windows drive path.")

    if "\\" in raw:
        raise ValueError(
            "Backslash path separators are not allowed."
        )

    parts = raw.split("/")

    if any(part == ".." for part in parts):
        raise ValueError("Parent traversal in file path.")

    if any(part == "" for part in parts):
        raise ValueError("Empty path segment.")

    parts = [part for part in parts if part != "."]

    if not parts:
        raise ValueError("Empty normalized path.")

    return "/".join(parts)


def _is_test(path: str) -> bool:
    path_lower = path.casefold()
    parts = PurePosixPath(path_lower).parts
    name = PurePosixPath(path_lower).name

    if any(
        part in {"test", "tests", "__tests__", "spec", "specs"}
        for part in parts
    ):
        return True

    return (
        name.startswith("test_")
        or "_test." in name
        or ".test." in name
        or ".spec." in name
        or name.endswith(("test.java", "tests.java"))
    )


def _is_source(path: str) -> bool:
    return (
        PurePosixPath(path).suffix.casefold()
        in SOURCE_EXTENSIONS
    )


def _explicit_technologies(requirement: str) -> dict:
    """Return binding positive technologies using the shared contract policy."""
    return detect_constraints(requirement)["required"]


def _validate_technology(
    requirement: str,
    design: dict,
    errors: list[str],
    warnings: list[str],
) -> dict:
    technology = design.get("technology")

    if not isinstance(technology, dict):
        errors.append("technology must be an object.")
        technology = {}

    for category in TECHNOLOGY_FIELDS:
        values = technology.get(category)

        if not isinstance(values, list):
            errors.append(
                f"technology.{category} must be a list."
            )
            continue

        if any(
            not isinstance(value, str) or not value.strip()
            for value in values
        ):
            errors.append(
                f"technology.{category} contains "
                "an empty or non-string value."
            )

    explicit = detect_constraints(requirement)
    errors.extend(design_constraint_errors(requirement, design))
    for category, names in explicit['advisory'].items():
        for name in names:
            warnings.append(f'Advisory or ambiguous technology mention: {name}; not enforced as mandatory.')

    languages = technology.get("languages", [])

    if isinstance(languages, list) and not languages:
        errors.append(
            "Project design does not identify "
            "an implementation language."
        )

    return explicit["required"]


def _validate_files(
    design: dict,
    errors: list[str],
) -> tuple[set[str], list[str], list[str], list[str]]:
    files = design.get("files")

    if not isinstance(files, list):
        errors.append("files must be a list.")
        files = []

    if not files:
        errors.append(
            "Project design contains no files."
        )

    seen = set()
    duplicates = []
    unsafe = []
    valid = []

    for index, item in enumerate(files):
        location = f"files[{index}]"

        if not isinstance(item, dict):
            errors.append(
                f"{location} must be an object."
            )
            continue

        try:
            normalized = _path(item.get("path"))
        except ValueError as error:
            unsafe.append(
                str(item.get("path", ""))
            )
            errors.append(
                f"{location}.path: {error}"
            )
            continue

        if normalized in seen:
            duplicates.append(normalized)
            errors.append(
                f"Duplicate project path: {normalized}"
            )
        else:
            seen.add(normalized)
            valid.append(normalized)

        if not _clean(item.get("purpose")):
            errors.append(
                f"{location}.purpose is missing."
            )

    source = [
        path for path in valid
        if _is_source(path) and not _is_test(path)
    ]

    tests = [
        path for path in valid
        if _is_test(path)
    ]

    if not source:
        errors.append(
            "Project design has no recognizable "
            "implementation source file."
        )

    return seen, duplicates, unsafe, tests


def _validate_pattern_mapping(
    pattern_details: dict,
    design: dict,
    known_paths: set[str],
    errors: list[str],
) -> list[dict]:
    selected = pattern_details.get("patterns", [])

    if not isinstance(selected, list):
        errors.append(
            "Accepted patterns must be a list."
        )
        selected = []

    selected_names = set()

    for index, pattern in enumerate(selected):
        if not isinstance(pattern, dict):
            errors.append(
                f"Accepted patterns[{index}] is malformed."
            )
            continue

        name = _clean(pattern.get("name"))

        if not name:
            errors.append(
                f"Accepted patterns[{index}] has no name."
            )
        else:
            selected_names.add(_key(name))

    mappings = design.get("pattern_mapping")

    if not isinstance(mappings, list):
        errors.append(
            "pattern_mapping must be a list."
        )
        mappings = []

    mapped_names = set()
    traceability = []

    for index, mapping in enumerate(mappings):
        location = f"pattern_mapping[{index}]"

        if not isinstance(mapping, dict):
            errors.append(
                f"{location} must be an object."
            )
            continue

        name = _clean(mapping.get("pattern"))
        key = _key(name)

        if not name:
            errors.append(
                f"{location}.pattern is missing."
            )
        elif key not in selected_names:
            errors.append(
                f"Unapproved pattern mapped: {name}"
            )

        if key in mapped_names:
            errors.append(
                f"Duplicate pattern mapping: {name}"
            )

        mapped_names.add(key)

        if not _clean(mapping.get("application_area")):
            errors.append(
                f"{location}.application_area is missing."
            )

        if not _clean(mapping.get("reason")):
            errors.append(
                f"{location}.reason is missing."
            )

        paths = mapping.get("files")

        if not isinstance(paths, list) or not paths:
            errors.append(
                f"{location}.files must be "
                "a non-empty list."
            )
            paths = []

        resolved = []

        for raw_path in paths:
            try:
                normalized = _path(raw_path)
            except ValueError as error:
                errors.append(
                    f"{location} has unsafe mapped path: "
                    f"{error}"
                )
                continue

            if normalized not in known_paths:
                errors.append(
                    f"{location} references unknown file: "
                    f"{normalized}"
                )
            else:
                resolved.append(normalized)

        traceability.append({
            "pattern": name,
            "files": resolved,
            "application_area": _clean(
                mapping.get("application_area")
            ),
        })

    for selected_name in selected_names - mapped_names:
        errors.append(
            f"Selected pattern {selected_name!r} "
            "has no project-design mapping."
        )

    if not selected_names and mappings:
        errors.append(
            "Zero patterns were approved, but the "
            "project design introduces pattern mappings."
        )

    return traceability


def _validate_commands(
    design: dict,
    errors: list[str],
    warnings: list[str],
) -> None:
    """
    Validate command metadata only.

    Commands are untrusted model-generated text.
    This function never executes them.
    """
    for section in ("build", "test"):
        value = design.get(section)

        if not isinstance(value, dict):
            errors.append(
                f"{section} must be an object."
            )
            continue

        for field in ("tool", "command"):
            if not isinstance(value.get(field), str):
                errors.append(
                    f"{section}.{field} must be a string."
                )

        command = _clean(value.get("command"))

        if not command:
            warnings.append(
                f"No {section} command was proposed."
            )


@observed_governance
def govern_project_design(
    requirement: str,
    analysis: dict,
    architecture: dict,
    pattern_details: dict,
    design: dict,
    schema_validation: dict | None = None,
    requirement_governance: dict | None = None,
) -> dict:
    """
    Validate an LLM-proposed physical project design.

    A successful verdict means the proposal passed the
    implemented structural and traceability constraints.

    It does not prove semantic or runtime conformance.
    """
    errors = []
    warnings = []

    if not isinstance(requirement, str) or not requirement.strip():
        errors.append(
            "Original requirement is missing."
        )
        requirement = ""

    if not isinstance(analysis, dict) or not analysis:
        errors.append(
            "Accepted requirement analysis is missing."
        )

    if requirement_governance is not None:
        if (
            not isinstance(requirement_governance, dict)
            or requirement_governance.get("valid") is not True
        ):
            errors.append(
                "Requirement governance has not passed."
            )

    if not isinstance(architecture, dict):
        architecture = {}
        errors.append(
            "Accepted architecture is missing."
        )

    if architecture.get("validation", {}).get("valid") is not True:
        errors.append(
            "Architecture governance has not passed."
        )

    if not isinstance(pattern_details, dict):
        pattern_details = {}
        errors.append(
            "Accepted pattern decision is missing."
        )

    if pattern_details.get("validation", {}).get("valid") is not True:
        errors.append(
            "Pattern governance has not passed."
        )

    if not isinstance(design, dict):
        design = {}
        errors.append(
            "Project design must be an object."
        )

    if schema_validation is not None:
        if not isinstance(schema_validation, dict):
            errors.append(
                "Existing project-design validation "
                "is malformed."
            )
        else:
            if schema_validation.get("valid") is not True:
                errors.append(
                    "Existing project-design validation "
                    "did not pass."
                )

            existing_errors = schema_validation.get(
                "errors", []
            )

            existing_warnings = schema_validation.get(
                "warnings", []
            )

            if isinstance(existing_errors, list):
                errors.extend(
                    str(item) for item in existing_errors
                )

            if isinstance(existing_warnings, list):
                warnings.extend(
                    str(item) for item in existing_warnings
                )

    if not _clean(design.get("project_name")):
        errors.append(
            "project_name must be a non-empty string."
        )

    explicit_technology = _validate_technology(
        requirement,
        design,
        errors,
        warnings,
    )

    paths, duplicates, unsafe, tests = _validate_files(
        design,
        errors,
    )

    traceability = _validate_pattern_mapping(
        pattern_details,
        design,
        paths,
        errors,
    )

    _validate_commands(
        design,
        errors,
        warnings,
    )

    coverage_traceability, coverage_errors = project_coverage(
        requirement, analysis if isinstance(analysis, dict) else {}, architecture, design,
    )
    errors.extend(coverage_errors)

    if not tests:
        warnings.append(
            "No recognizable test files were proposed."
        )

    notes = design.get("design_notes")

    if not isinstance(notes, list):
        errors.append(
            "design_notes must be a list."
        )

    if not _clean(design.get("technology_reasoning")):
        warnings.append(
            "Technology selection reasoning is empty."
        )

    return {
        "valid": not errors,
        "errors": _unique(errors),
        "warnings": _unique(warnings),
        "file_count": len(paths),
        "source_file_count": sum(
            1 for path in paths
            if _is_source(path) and not _is_test(path)
        ),
        "test_file_count": len(tests),
        "duplicate_paths": _unique(duplicates),
        "unsafe_paths": _unique(unsafe),
        "pattern_traceability": traceability,
        "coverage_traceability": coverage_traceability,
        "explicit_technology_mentions":
            explicit_technology,
        "limitations": [
            "Technology classification uses bounded lexical rules; "
            "unknown names and complex language require review.",
            "File purposes do not prove that accepted "
            "architecture responsibilities are implemented.",
            "Pattern-to-file mappings do not prove correct "
            "GoF implementation.",
            "Commands have not been executed or checked "
            "for operational safety.",
            "Architecture preservation requires additional "
            "source-code-level conformance checks.",
        ],
    }
