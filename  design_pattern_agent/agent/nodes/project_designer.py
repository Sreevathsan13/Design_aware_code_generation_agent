
"""
Constraint-Governed Project Designer
====================================

Phase 4: Physical Project Design

Llama proposes:
    - Project name
    - Technology stack
    - File structure and file responsibilities
    - Approved pattern-to-file mappings
    - Build and test commands

Local governance validates the proposal.

Public LangGraph entry point:
    design_project(state: AgentState) -> AgentState

State outputs:
    project_design
    project_design_structured
    project_design_validation
    current_step
    logs

Dependencies:
    agent.state.AgentState
    agent.model.llama_llm.get_llama_model
    agent.nodes.project_design_governance.govern_project_design

No source code is generated or executed by this node.
"""
from agent.diagnostics import invoke_llm, log_exception, observed_stage

import json
import re
from agent.technology_constraints import ALIASES
from pathlib import PurePosixPath
from typing import Any

from agent.technology_constraints import detect_constraints, project_artifact_contract
from agent.coverage import obligations
from agent.state import AgentState
from agent.model.llama_llm import get_llama_model
from agent.nodes.project_design_governance import (
    govern_project_design,
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_PROJECT_DESIGN_ATTEMPTS = 2

TECHNOLOGY_FIELDS = (
    "languages",
    "frameworks",
    "databases",
    "build_tools",
    "test_tools",
    "other",
)

SOURCE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".c", ".cc", ".cpp", ".cxx",
    ".h", ".hh", ".hpp", ".cs", ".go",
    ".rs", ".rb", ".php", ".swift",
    ".kt", ".kts", ".scala", ".html",
    ".css", ".scss", ".vue", ".svelte",
    ".dart", ".sql",
}

TECHNOLOGY_TERMS = {field: {alias: name for name, aliases in names.items() for alias in aliases}
                    for field, names in ALIASES.items()}


# ============================================================
# GENERAL HELPERS
# ============================================================

def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _unique(values: list) -> list:
    return list(dict.fromkeys(values))


def _extract_response_text(response: Any) -> str:
    """Extract text from a LangChain / Ollama response."""

    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        pieces = []

        for item in content:
            if isinstance(item, str):
                pieces.append(item)

            elif isinstance(item, dict):
                value = item.get("text")

                if isinstance(value, str):
                    pieces.append(value)

        if pieces:
            return "\n".join(pieces)

    return str(content)


def _extract_json(response_text: str) -> dict:
    """Parse one complete object, allowing an enclosing Markdown fence only."""

    if not isinstance(response_text, str):
        raise ValueError("Model response is not text.")

    text = response_text.strip()

    if not text:
        raise ValueError("Empty Llama response.")

    try:
        parsed = json.loads(text)

        if isinstance(parsed, dict):
            return parsed

    except json.JSONDecodeError:
        pass

    cleaned = re.sub(
        r"^\s*```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(
        r"\s*```\s*$",
        "",
        cleaned,
    ).strip()

    try:
        parsed = json.loads(cleaned)

        if isinstance(parsed, dict):
            return parsed

    except json.JSONDecodeError:
        pass

    raise ValueError(
        "Expected one complete JSON project-design object at the top level; "
        "arrays, surrounding prose, and partial/nested-object recovery are not supported."
    )


# ============================================================
# PATH HANDLING
# ============================================================

def _normalize_path(path: str) -> str:
    """
    Normalize a project-relative path.

    Invalid paths raise ValueError. The caller must not
    silently convert invalid paths into valid ones.
    """

    if not isinstance(path, str):
        raise ValueError("Path must be a string.")

    value = path.strip()

    if not value:
        raise ValueError("Path cannot be empty.")

    if "\x00" in value or any(
        ord(character) < 32 for character in value
    ):
        raise ValueError("Path contains control characters.")

    if value.startswith(("/", "\\")):
        raise ValueError("Absolute paths are prohibited.")

    if re.match(r"^[A-Za-z]:", value):
        raise ValueError("Windows drive paths are prohibited.")

    if "\\" in value:
        raise ValueError(
            "Use forward slashes in project-relative paths."
        )

    parts = value.split("/")

    if ".." in parts:
        raise ValueError("Parent traversal is prohibited.")

    if "" in parts:
        raise ValueError("Empty path segments are prohibited.")

    parts = [part for part in parts if part != "."]

    if not parts:
        raise ValueError("Path cannot be empty.")

    return "/".join(parts)


def _normalize_project_name(value: Any) -> str:
    """Normalize the proposed project directory name."""

    if not isinstance(value, str) or not value.strip():
        return ""

    name = value.strip().lower()

    name = re.sub(
        r"[^a-z0-9_-]+",
        "_",
        name,
    )

    name = re.sub(r"_+", "_", name)

    return name.strip("_-")


def _looks_like_source_file(path: str) -> bool:
    return (
        PurePosixPath(path).suffix.lower()
        in SOURCE_EXTENSIONS
    )


def _looks_like_test_file(path: str) -> bool:
    normalized = path.lower()
    parts = PurePosixPath(normalized).parts
    filename = PurePosixPath(normalized).name

    if any(
        part in {
            "test",
            "tests",
            "__tests__",
            "spec",
            "specs",
        }
        for part in parts
    ):
        return True

    return (
        filename.startswith("test_")
        or "_test." in filename
        or ".test." in filename
        or ".spec." in filename
        or filename.endswith("test.java")
        or filename.endswith("tests.java")
    )


# ============================================================
# TECHNOLOGY HELPERS
# ============================================================

def _contains_term(text: str, term: str) -> bool:
    expression = (
        r"(?<![A-Za-z0-9_])"
        + re.escape(term)
        + r"(?![A-Za-z0-9_])"
    )

    return bool(
        re.search(
            expression,
            text,
            flags=re.IGNORECASE,
        )
    )


def _extract_explicit_technology_constraints(requirement: str) -> dict:
    """Return binding positive technologies using the shared contract policy."""
    return detect_constraints(requirement)["required"]


def _technology_matches(
    required: str,
    actual_values: list,
) -> bool:
    def normalize(value):
        return re.sub(
            r"[\s._-]+",
            "",
            str(value).casefold(),
        )

    return any(
        normalize(required) == normalize(actual)
        for actual in actual_values
    )


def _clean_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []

    result = []
    seen = set()

    for item in value:
        cleaned = _text(item)

        if not cleaned:
            continue

        key = cleaned.casefold()

        if key not in seen:
            seen.add(key)
            result.append(cleaned)

    return result


# ============================================================
# OUTPUT CONTRACT
# ============================================================

def _empty_project_design() -> dict:
    return {
        "project_name": "",
        "technology": {
            field: []
            for field in TECHNOLOGY_FIELDS
        },
        "technology_reasoning": "",
        "files": [],
        "pattern_mapping": [],
        "design_notes": [],
        "build": {
            "tool": "",
            "command": "",
        },
        "test": {
            "tool": "",
            "command": "",
        },
    }


def _empty_validation(
    errors=None,
    warnings=None,
) -> dict:
    return {
        "valid": False,
        "errors": list(errors or []),
        "warnings": list(warnings or []),
        "file_count": 0,
        "source_file_count": 0,
        "test_file_count": 0,
        "duplicate_paths": [],
        "unsafe_paths": [],
        "pattern_traceability": [],
    }


def _normalize_command_section(value: Any) -> dict:
    if not isinstance(value, dict):
        return {
            "tool": "",
            "command": "",
        }

    return {
        "tool": _text(value.get("tool")),
        "command": _text(value.get("command")),
    }


def _normalize_project_design(parsed: dict) -> dict:
    """
    Normalize accepted field types and path spelling.

    Does not invent missing files, tools, technologies,
    tests, or pattern mappings.
    """

    design = _empty_project_design()

    if not isinstance(parsed, dict):
        return design

    design["project_name"] = _normalize_project_name(
        parsed.get("project_name")
    )

    technology = parsed.get("technology", {})

    if isinstance(technology, dict):
        for field in TECHNOLOGY_FIELDS:
            design["technology"][field] = (
                _clean_string_list(
                    technology.get(field, [])
                )
            )

    design["technology_reasoning"] = _text(
        parsed.get("technology_reasoning")
    )

    files = parsed.get("files", [])

    if isinstance(files, list):
        for item in files:
            if not isinstance(item, dict):
                continue

            raw_path = item.get("path")

            try:
                path = _normalize_path(raw_path)
            except ValueError:
                path = _text(raw_path)

            design["files"].append({
                "path": path,
                "purpose": _text(item.get("purpose")),
            })

    mappings = parsed.get("pattern_mapping", [])

    if isinstance(mappings, list):
        for mapping in mappings:
            if not isinstance(mapping, dict):
                continue

            mapped_paths = mapping.get("files", [])

            if not isinstance(mapped_paths, list):
                mapped_paths = []

            normalized_paths = []

            for path in mapped_paths:
                try:
                    normalized_paths.append(
                        _normalize_path(path)
                    )
                except ValueError:
                    normalized_paths.append(_text(path))

            design["pattern_mapping"].append({
                "pattern": _text(
                    mapping.get("pattern")
                ),
                "application_area": _text(
                    mapping.get("application_area")
                ),
                "files": normalized_paths,
                "reason": _text(
                    mapping.get("reason")
                ),
            })

    design["design_notes"] = _clean_string_list(
        parsed.get("design_notes", [])
    )

    design["build"] = _normalize_command_section(
        parsed.get("build")
    )

    design["test"] = _normalize_command_section(
        parsed.get("test")
    )

    return design


# ============================================================
# ORIGINAL RESPONSE VALIDATION
# ============================================================

def _validate_original_schema(parsed: dict) -> dict:
    """
    Validate the original JSON before normalization.

    Prevents normalization from concealing omitted or
    malformed fields.
    """

    errors = []

    if not isinstance(parsed, dict):
        return _empty_validation(
            ["Project design response is not an object."]
        )

    required = (
        "project_name",
        "technology",
        "technology_reasoning",
        "files",
        "pattern_mapping",
        "design_notes",
        "build",
        "test",
    )

    for field in required:
        if field not in parsed:
            errors.append(
                f"Original response omitted '{field}'."
            )

    # Missing root fields are the primary failure; do not cascade into
    # absent child fields or normalize a partial contract.
    if errors:
        return {"valid": False, "errors": errors, "warnings": []}

    if not _text(parsed.get("project_name")):
        errors.append(
            "Original project_name must be non-empty."
        )

    technology = parsed.get("technology")

    if not isinstance(technology, dict):
        errors.append(
            "Original technology must be an object."
        )
    else:
        for field in TECHNOLOGY_FIELDS:
            value = technology.get(field)

            if not isinstance(value, list):
                errors.append(
                    f"Original technology.{field} "
                    "must be a list."
                )
            elif any(
                not isinstance(item, str)
                or not item.strip()
                for item in value
            ):
                errors.append(
                    f"Original technology.{field} "
                    "contains an invalid value."
                )

    if not isinstance(
        parsed.get("technology_reasoning"),
        str,
    ):
        errors.append(
            "Original technology_reasoning "
            "must be a string."
        )

    files = parsed.get("files")

    if not isinstance(files, list):
        errors.append(
            "Original files must be a list."
        )
        files = []

    for index, item in enumerate(files):
        if not isinstance(item, dict):
            errors.append(
                f"Original files[{index}] is not an object."
            )
            continue

        for field in ("path", "purpose"):
            if not _text(item.get(field)):
                errors.append(
                    f"Original files[{index}].{field} "
                    "must be non-empty."
                )

    mappings = parsed.get("pattern_mapping")

    if not isinstance(mappings, list):
        errors.append(
            "Original pattern_mapping must be a list."
        )
        mappings = []

    for index, mapping in enumerate(mappings):
        if not isinstance(mapping, dict):
            errors.append(
                f"Original pattern_mapping[{index}] "
                "is not an object."
            )
            continue

        for field in (
            "pattern",
            "application_area",
            "reason",
        ):
            if not _text(mapping.get(field)):
                errors.append(
                    f"Original pattern_mapping[{index}]."
                    f"{field} must be non-empty."
                )

        mapped_files = mapping.get("files")

        if not isinstance(mapped_files, list):
            errors.append(
                f"Original pattern_mapping[{index}].files "
                "must be a list."
            )

        elif any(not isinstance(path, str) or not path.strip() for path in mapped_files):
            errors.append(f"Original pattern_mapping[{index}].files contains an invalid path.")

    if not isinstance(parsed.get("design_notes"), list):
        errors.append(
            "Original design_notes must be a list."
        )

    elif any(not isinstance(note, str) or not note.strip() for note in parsed["design_notes"]):
        errors.append("Original design_notes contains an invalid value.")

    for section in ("build", "test"):
        value = parsed.get(section)

        if not isinstance(value, dict):
            errors.append(
                f"Original {section} must be an object."
            )
            continue

        for field in ("tool", "command"):
            if not isinstance(value.get(field), str):
                errors.append(
                    f"Original {section}.{field} "
                    "must be a string."
                )

    return {
        "valid": not errors,
        "errors": _unique(errors),
        "warnings": [],
    }


# ============================================================
# EXISTING PROJECT DESIGN VALIDATION
# ============================================================

def _validate_project_design(
    design: dict,
    requirement: str,
    pattern_details: dict,
) -> dict:
    """
    Validate the normalized physical project plan.

    The independent governance module will apply
    additional upstream-contract checks.
    """

    errors = []
    warnings = []

    duplicate_paths = []
    unsafe_paths = []

    if not _text(design.get("project_name")):
        errors.append("project_name is missing.")

    technology = design.get("technology", {})

    if not isinstance(technology, dict):
        errors.append(
            "technology must be an object."
        )
        technology = {}

    for field in TECHNOLOGY_FIELDS:
        if not isinstance(
            technology.get(field),
            list,
        ):
            errors.append(
                f"technology.{field} must be a list."
            )

    if not technology.get("languages"):
        errors.append(
            "No implementation language was selected."
        )

    if not _text(
        design.get("technology_reasoning")
    ):
        warnings.append(
            "technology_reasoning is empty."
        )

    # --------------------------------------------------------
    # FILE INTEGRITY
    # --------------------------------------------------------

    files = design.get("files", [])

    if not isinstance(files, list):
        errors.append("files must be a list.")
        files = []

    if not files:
        errors.append(
            "Project Designer produced no files."
        )

    seen_paths = set()
    valid_paths = []

    for index, file_info in enumerate(files):
        if not isinstance(file_info, dict):
            errors.append(
                f"files[{index}] is not an object."
            )
            continue

        raw_path = file_info.get("path")

        try:
            path = _normalize_path(raw_path)
        except ValueError:
            unsafe_paths.append(str(raw_path))
            continue

        if path in seen_paths:
            duplicate_paths.append(path)
        else:
            seen_paths.add(path)
            valid_paths.append(path)

        if not _text(file_info.get("purpose")):
            errors.append(
                f"File {path!r} has no purpose."
            )

    if duplicate_paths:
        errors.append(
            "Duplicate project paths: "
            + ", ".join(_unique(duplicate_paths))
        )

    if unsafe_paths:
        errors.append(
            "Unsafe project paths: "
            + ", ".join(_unique(unsafe_paths))
        )

    source_files = [
        path
        for path in valid_paths
        if _looks_like_source_file(path)
        and not _looks_like_test_file(path)
    ]

    test_files = [
        path
        for path in valid_paths
        if _looks_like_test_file(path)
    ]

    if not source_files:
        errors.append(
            "Project design has no recognizable "
            "implementation source files."
        )

    tests_explicitly_required = bool(
        re.search(
            r"\b("
            r"automated tests?"
            r"|unit tests?"
            r"|integration tests?"
            r"|pytest"
            r"|jest"
            r"|vitest"
            r"|junit"
            r"|test suite"
            r")\b",
            requirement,
            flags=re.IGNORECASE,
        )
    )

    if tests_explicitly_required and not test_files:
        errors.append(
            "Automated tests were explicitly requested "
            "but no test files were designed."
        )

    elif not test_files:
        warnings.append(
            "No recognizable automated test files."
        )

    # --------------------------------------------------------
    # BUILD AND TEST COMMANDS
    # --------------------------------------------------------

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

    test_command = _text(
        design.get("test", {}).get("command")
    )

    if tests_explicitly_required and not test_command:
        errors.append(
            "Automated tests were explicitly requested "
            "but no test command was specified."
        )

    elif test_files and not test_command:
        warnings.append(
            "Test files exist but test command is empty."
        )

    # --------------------------------------------------------
    # APPROVED PATTERN TRACEABILITY
    # --------------------------------------------------------

    selected = pattern_details.get("patterns", [])

    if not isinstance(selected, list):
        selected = []
        errors.append(
            "Accepted patterns must be a list."
        )

    selected_names = {
        _text(pattern.get("name")).casefold()
        for pattern in selected
        if isinstance(pattern, dict)
        and _text(pattern.get("name"))
    }

    mappings = design.get("pattern_mapping", [])

    if not isinstance(mappings, list):
        mappings = []
        errors.append(
            "pattern_mapping must be a list."
        )

    mapped_names = set()

    for index, mapping in enumerate(mappings):
        if not isinstance(mapping, dict):
            errors.append(
                f"pattern_mapping[{index}] is not an object."
            )
            continue

        name = _text(mapping.get("pattern"))
        key = name.casefold()

        if not name:
            errors.append(
                f"pattern_mapping[{index}] has no name."
            )
        elif key not in selected_names:
            errors.append(
                f"Unapproved pattern mapped: {name}"
            )

        if key in mapped_names:
            errors.append(
                f"Duplicate mapping for pattern: {name}"
            )

        mapped_names.add(key)

        if not _text(mapping.get("application_area")):
            errors.append(
                f"pattern_mapping[{index}] has "
                "no application_area."
            )

        if not _text(mapping.get("reason")):
            errors.append(
                f"pattern_mapping[{index}] has no reason."
            )

        mapped_files = mapping.get("files", [])

        if not isinstance(mapped_files, list) or not mapped_files:
            errors.append(
                f"pattern_mapping[{index}] must "
                "reference project files."
            )
            continue

        for mapped_file in mapped_files:
            try:
                normalized = _normalize_path(mapped_file)
            except ValueError:
                errors.append(
                    "Pattern mapping contains unsafe path: "
                    f"{mapped_file}"
                )
                continue

            if normalized not in seen_paths:
                errors.append(
                    "Pattern mapping references "
                    f"unknown file: {normalized}"
                )

    for name in selected_names - mapped_names:
        errors.append(
            f"Selected pattern {name!r} has no "
            "physical project mapping."
        )

    if not selected_names and mappings:
        errors.append(
            "Zero patterns were approved but "
            "pattern mappings were produced."
        )

    return {
        "valid": not errors,
        "errors": _unique(errors),
        "warnings": _unique(warnings),
        "file_count": len(valid_paths),
        "source_file_count": len(source_files),
        "test_file_count": len(test_files),
        "duplicate_paths": _unique(duplicate_paths),
        "unsafe_paths": _unique(unsafe_paths),
    }


# ============================================================
# UPSTREAM GOVERNANCE GATE
# ============================================================

def _upstream_errors(
    state: AgentState,
) -> list[str]:
    errors = []

    requirement = state.get("requirement", "")

    if not _text(requirement):
        errors.append(
            "Original requirement is missing."
        )

    requirement_governance = state.get(
        "requirement_governance",
        {},
    )

    if (
        not isinstance(requirement_governance, dict)
        or requirement_governance.get("valid") is not True
    ):
        errors.append(
            "Requirement governance has not passed."
        )

    analysis = state.get("analysis_structured", {})

    if not isinstance(analysis, dict) or not analysis:
        errors.append(
            "Accepted requirement analysis is missing."
        )

    architecture = state.get(
        "architecture_structured",
        {},
    )

    if not isinstance(architecture, dict):
        errors.append(
            "Accepted architecture is missing."
        )

    elif not isinstance(
        architecture.get("validation"),
        dict,
    ) or architecture["validation"].get("valid") is not True:
        errors.append(
            "Architecture governance has not passed."
        )

    patterns = state.get("pattern_details", {})

    if not isinstance(patterns, dict):
        errors.append(
            "Accepted pattern decision is missing."
        )

    elif not isinstance(
        patterns.get("validation"),
        dict,
    ) or patterns["validation"].get("valid") is not True:
        errors.append(
            "Pattern governance has not passed."
        )

    return errors


# ============================================================
# PROMPT CONSTRUCTION
# ============================================================

def _build_prompt(
    requirement: str,
    analysis: dict,
    architecture: dict,
    pattern_details: dict,
    repair_errors=None,
) -> str:
    # Validation audits are retained in state, not repeated as design input.
    analysis = {key: value for key, value in analysis.items() if key != "validation"}
    architecture = {key: value for key, value in architecture.items() if key != "validation"}
    pattern_details = {key: value for key, value in pattern_details.items() if key != "validation"}

    if not isinstance(repair_errors, list):
        repair_errors = []

    schema = {
        "project_name": "safe_project_name",
        "technology": {
            "languages": [],
            "frameworks": [],
            "databases": [],
            "build_tools": [],
            "test_tools": [],
            "other": [],
        },
        "technology_reasoning":
            "Explain technology selection.",
        "files": [
            {
                "path": "relative/path/with_stack_appropriate_extension",
                "purpose":
                    "Describe this file's responsibility.",
            },
            {
                "path": "relative/path/for_stack_appropriate_tests",
                "purpose":
                    "Describe this file's tests.",
            },
        ],
        "pattern_mapping": [],
        "design_notes": [
            "Relevant implementation constraints"
        ],
        "build": {
            "tool": "Selected build tool",
            "command": "Build command or empty string",
        },
        "test": {
            "tool": "Selected test tool",
            "command": "Test command or empty string",
        },
    }

    repair_section = ""

    if repair_errors:
        repair_section = (
            "\nPREVIOUS PROJECT DESIGN WAS REJECTED\n\n"
            "Correct all of the following validation errors:\n"
            + json.dumps(
                repair_errors,
                indent=2,
                ensure_ascii=False,
            )
            + "\n\nCorrect the primary parsing/schema errors first. Return the complete root "
              "project-design object, not a wrapper, array, schema description, "
              "architecture, or patch. Use double-quoted JSON keys/strings, "
              "JSON booleans, no comments, and no trailing commas. "
              "Preserve the accepted stack, architecture and pattern decision."

        )

    return f"""
ROLE

You are the Project Designer in a constraint-governed
software generation pipeline.

You translate accepted requirements, architecture, and
design-pattern decisions into a physical project plan.

You must not redesign previously approved decisions.

You do not generate implementation source code.

REQUIRED ROOT OUTPUT CONTRACT

Your response must be a JSON object with these eight fields directly at its root:
project_name: non-empty string;
technology: object containing languages, frameworks, databases, build_tools,
    test_tools, other (each an array of non-empty strings; [] if unused);
technology_reasoning: string explaining the chosen stack;
files: array of objects with non-empty string path and purpose;
pattern_mapping: array of objects with non-empty string pattern, application_area,
    reason, and files (an array of non-empty paths matching files[].path);
design_notes: array of non-empty strings (or []);
build and test: each an object with string tool and command (empty strings only
    when the operation is not applicable and not required).
Never wrap this object in another key. Empty approved patterns means
pattern_mapping: [], not an empty overall response. A complete structural
example appears under OUTPUT CONTRACT; replace its illustrative values.

ORIGINAL USER REQUIREMENT

{requirement}


ACCEPTED REQUIREMENT ANALYSIS

{json.dumps(analysis, indent=2, ensure_ascii=False)}


ACCEPTED ARCHITECTURE

{json.dumps(architecture, indent=2, ensure_ascii=False)}


ACCEPTED GOF PATTERN DECISION

{json.dumps(pattern_details, indent=2, ensure_ascii=False)}


SOURCE-OF-TRUTH PRIORITY

1. Original user requirement.
2. Governed requirement analysis.
3. Governed conceptual architecture.
4. Governed GoF pattern decision.

Lower-priority information must not override
higher-priority constraints.


PRIMARY OBJECTIVE

Produce a coherent, implementable project structure
that preserves the accepted conceptual architecture.

Choose the smallest reasonable set of files that can
implement the requested functionality and appropriate
tests.

Avoid unnecessary abstractions and infrastructure.


DESIGN ACCEPTANCE CHECKLIST

Mandatory tooling/file contracts (each alternative group requires one file):
{json.dumps(project_artifact_contract(requirement), indent=2)}

Functional obligations that must be covered by file purposes:
{json.dumps(obligations(requirement, analysis), indent=2)}

Accepted component responsibilities to map into physical files:
{json.dumps(architecture.get('components', []), indent=2)}

Approved GoF patterns requiring one complete pattern_mapping entry each:
{json.dumps(pattern_details.get('patterns', []), indent=2)}

Before returning JSON, cross-check every obligation and component against
files[].purpose, and every approved pattern against pattern_mapping[].files.
An extension or a generic purpose such as data processing is not functional
coverage. Include mandatory manifests/configuration in files, with purposes
that identify required dependencies, build scripts and requested test scripts.
Specify real build/test commands when required; do not invent test evidence.
When patterns is empty, pattern_mapping must be empty. Never silently discard
an approved pattern or add an unapproved pattern to make a retry pass.

On retry, resolve EVERY rejection below by revising the proposed JSON yourself.
The pipeline will not insert files, supply mappings or change patterns for you.
A missing artifact requires a files entry; a missing mapping requires the exact
approved pattern and existing file paths; uncovered behavior requires a concrete
file responsibility. Return the complete corrected plan, not only the changes.

TECHNOLOGY SELECTION

Deterministically identified technology constraints:
{json.dumps(detect_constraints(requirement), indent=2)}

The schema shows types only, not a default stack. Fill technology
lists and paths from the required stack. Include package manifests
and framework entry files when the required runtime needs them.
Represent runtimes, authentication mechanisms, API styles, and
access-control mechanisms in technology.other.

Preserve technologies explicitly required by the user.

Do not replace a required technology with an alternative.

Do not treat a prohibited technology as mandatory.

If no technology is specified, choose an appropriate
minimal implementation stack and explain why.

Do not introduce databases, frameworks, cloud services,
message brokers, authentication, or other infrastructure
without a requirement-grounded reason.

Keep technology choices internally compatible.

Use the selected language consistently across files,
tools, and commands.


ARCHITECTURE PRESERVATION

Treat the accepted architecture as binding.

Translate its conceptual responsibilities into
implementation files.

Do not change its primary architectural style.

Do not introduce additional architectural layers
without justification.

Do not merge responsibilities that must remain separate.

Do not add features that were never requested.

Physical directories are implementation choices,
not permission to alter conceptual architecture.


GOF PATTERN PRESERVATION

Only implement GoF patterns approved by the Pattern
Reasoner.

Do not select new GoF patterns.

Do not silently discard approved patterns.

Every approved pattern must appear in pattern_mapping, once per approved name.
Each entry must contain pattern (exact approved name), application_area (string),
files (non-empty list of paths in files), and reason (physical integration).
The schema's empty array illustrates the list type, not permission to omit
approved patterns. Count approved names before submitting and verify that the
mapping name set matches it exactly.

Every pattern_mapping entry must reference files that
exist in the proposed files list.

Use the exact approved pattern name.

Use meaningful application-specific mappings.

If zero patterns were approved:

    pattern_mapping must be [].

Zero patterns is a valid, successful design outcome.


PROJECT FILE RULES

Every file must:

1. Have a unique project-relative path.
2. Have a specific purpose.
3. Contribute to implementation, configuration,
   testing, documentation, or build support.
4. Fit the accepted architecture.

Do not include absolute paths.

Do not use parent traversal (..).

Do not include duplicate paths.

Do not generate unnecessary empty files.

Do not add speculative features or integrations.

Do not produce source code in the JSON.


TEST DESIGN

Include appropriate automated tests for the proposed
implementation when feasible.

If the original requirement explicitly requests tests,
the project plan must include test files and a test
command.

Choose test tools compatible with the selected language
and project structure.

Do not invent test outcomes.


BUILD AND TEST COMMANDS

Provide build and test command metadata.

Use an empty string if a separate build command is not
applicable.

Commands are planning metadata only; do not claim
they have been executed.

Prefer conventional commands for the chosen stack.


OUTPUT CONTRACT

Return exactly these top-level fields:

- project_name
- technology
- technology_reasoning
- files
- pattern_mapping
- design_notes
- build
- test

The JSON schema example below is illustrative.
Do not copy its example technology or filenames unless
they are actually appropriate for this requirement.

{json.dumps(schema, indent=2, ensure_ascii=False)}


FINAL CHECK

Before responding, verify:

1. Original user constraints are preserved.
2. Accepted architecture is not redesigned.
3. Approved patterns are mapped.
4. No unapproved patterns are introduced.
5. Every referenced file exists in files.
6. File paths are safe and unique.
7. The implementation language is identified.
8. Build and test metadata are present.
9. No unsupported features were added.
10. The output is valid JSON.


OUTPUT FORMAT

Return exactly one JSON object.

Do not include Markdown.

Do not include code fences.

Do not include explanations outside JSON.

The first character must be {{.
The final character must be }}.

{repair_section}
"""


# ============================================================
# GOVERNANCE FAILURE HELPERS
# ============================================================

def _blocked_result(
    logs: list,
    errors: list[str],
) -> AgentState:
    validation = _empty_validation(errors=errors)

    return {
        "project_design": "",
        "project_design_structured":
            _empty_project_design(),
        "project_design_validation": validation,
        "current_step": "design_project",
        "logs": logs + [
            "✗ Project Designer blocked: "
            + "; ".join(errors)
        ],
    }


def _invalid_validation(message: str) -> dict:
    return _empty_validation(errors=[message])


# ============================================================
# LANGGRAPH NODE
# ============================================================

@observed_stage
def design_project(
    state: AgentState,
) -> AgentState:
    """
    Governed physical project-design node.

    The LLM proposes a project design.
    Structural validation and local governance
    determine whether it can be accepted.
    """

    logs = state.get("logs", [])

    if not isinstance(logs, list):
        logs = []

    # --------------------------------------------------------
    # UPSTREAM GOVERNANCE
    # --------------------------------------------------------

    upstream_errors = _upstream_errors(state)

    if upstream_errors:
        return _blocked_result(
            logs,
            upstream_errors,
        )

    requirement = _text(
        state.get("requirement")
    )

    analysis = state.get(
        "analysis_structured",
        {},
    )

    architecture = state.get(
        "architecture_structured",
        {},
    )

    pattern_details = state.get(
        "pattern_details",
        {},
    )

    requirement_governance = state.get(
        "requirement_governance",
        {},
    )

    # --------------------------------------------------------
    # INITIALIZE LLAMA
    # --------------------------------------------------------

    try:
        llm = get_llama_model().bind(format="json")

    except Exception as error:
        log_exception(__name__)
        return _blocked_result(
            logs,
            [f"Unable to initialize Llama: {error}"],
        )

    # --------------------------------------------------------
    # ATTEMPT STATE
    # --------------------------------------------------------

    final_design = _empty_project_design()

    final_validation = _invalid_validation(
        "Project Designer has not produced a proposal."
    )

    last_response = ""
    invocation_error = None
    attempts_used = 0

    # --------------------------------------------------------
    # PROPOSAL / VALIDATION / RETRY
    # --------------------------------------------------------

    for attempt in range(
        1,
        MAX_PROJECT_DESIGN_ATTEMPTS + 1,
    ):
        attempts_used = attempt

        repair_errors = (
            final_validation.get("errors", [])
            if attempt > 1
            else []
        )

        prompt = _build_prompt(
            requirement=requirement,
            analysis=analysis,
            architecture=architecture,
            pattern_details=pattern_details,
            repair_errors=repair_errors,
        )


        # ----------------------------------------------------
        # MODEL INVOCATION
        # ----------------------------------------------------

        try:
            response = invoke_llm(llm, prompt)

            last_response = _extract_response_text(
                response
            )

        except Exception as error:
            log_exception(__name__)
            invocation_error = str(error)

            final_validation = _invalid_validation(
                f"Llama invocation failed: {error}"
            )

            break

        # ----------------------------------------------------
        # JSON PARSING
        # ----------------------------------------------------

        try:
            parsed = _extract_json(last_response)

        except Exception as error:
            log_exception(__name__)
            final_validation = _invalid_validation(
                f"Project-design JSON parsing failed: {error}"
            )
            final_validation["failure_phase"] = "parsing"


            continue

        # ----------------------------------------------------
        # ORIGINAL SCHEMA VALIDATION
        # ----------------------------------------------------

        original_validation = (
            _validate_original_schema(parsed)
        )

        if original_validation.get("valid") is not True:
            final_design = parsed
            final_validation = _empty_validation(original_validation["errors"])
            final_validation["failure_phase"] = "original_schema"
            continue

        # ----------------------------------------------------
        # NORMALIZATION
        # ----------------------------------------------------

        candidate = _normalize_project_design(
            parsed
        )

        # ----------------------------------------------------
        # EXISTING STRUCTURAL VALIDATION
        # ----------------------------------------------------

        structural_validation = (
            _validate_project_design(
                design=candidate,
                requirement=requirement,
                pattern_details=pattern_details,
            )
        )

        combined_errors = _unique(
            original_validation.get("errors", [])
            + structural_validation.get("errors", [])
        )

        combined_warnings = _unique(
            original_validation.get("warnings", [])
            + structural_validation.get("warnings", [])
        )

        schema_validation = {
            **structural_validation,
            "valid": (
                original_validation.get("valid") is True
                and structural_validation.get("valid") is True
            ),
            "errors": combined_errors,
            "warnings": combined_warnings,
        }

        # ----------------------------------------------------
        # INDEPENDENT PROJECT DESIGN GOVERNANCE
        # ----------------------------------------------------

        try:
            governance = govern_project_design(
                requirement=requirement,
                analysis=analysis,
                architecture=architecture,
                pattern_details=pattern_details,
                design=candidate,
                schema_validation=schema_validation,
                requirement_governance=(
                    requirement_governance
                ),
            )

        except Exception as error:
            log_exception(__name__)
            governance = _invalid_validation(
                "Local project-design governance failed: "
                f"{error}"
            )

        final_design = candidate
        final_validation = governance

        # ----------------------------------------------------
        # GOVERNANCE DIAGNOSTICS
        # ----------------------------------------------------


        # ----------------------------------------------------
        # ACCEPT OR RETRY
        # ----------------------------------------------------

        if governance.get("valid") is True:
            break


    # --------------------------------------------------------
    # FINAL STATUS
    # --------------------------------------------------------

    accepted = (
        final_validation.get("valid") is True
    )

    final_validation["attempts_used"] = attempts_used

    if invocation_error:
        log_message = (
            "✗ Project Designer LLM invocation failed"
        )

    elif accepted:
        log_message = (
            "✓ Governed project design completed "
            f"({final_validation.get('file_count', 0)} files)"
        )

    else:
        log_message = (
            "✗ Project design failed local governance"
        )

    # --------------------------------------------------------
    # FINAL DIAGNOSTICS
    # --------------------------------------------------------


    # --------------------------------------------------------
    # LANGGRAPH STATE UPDATE
    # --------------------------------------------------------

    return {
        # Raw Llama output for inspection.
        "project_design": last_response,

        # Proposed physical project plan.
        # Only authoritative when validation.valid is True.
        "project_design_structured": final_design,

        # Local acceptance verdict.
        "project_design_validation": final_validation,

        "current_step": "design_project",

        "logs": logs + [
            log_message
        ],
    }
