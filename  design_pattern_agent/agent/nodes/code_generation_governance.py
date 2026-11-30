
"""
Code Generation Governance
==========================

Phase 5: Deterministic governance of LLM-generated project files.

This module validates generated source code and configuration
against the approved project design.

It does not:
    - Call an LLM.
    - Execute generated code.
    - Install dependencies.
    - Run build or test commands.
    - Prove runtime correctness.
    - Prove full architecture or GoF pattern conformance.

Public API:
    govern_generated_file(
        filepath,
        content,
        project_design,
        architecture=None,
        pattern_details=None,
        generated_files=None,
    ) -> dict

    govern_generated_project(
        generated_files,
        project_design,
        architecture=None,
        pattern_details=None,
    ) -> dict
"""
from agent.diagnostics import observed_governance

import ast
import json
import re
from pathlib import PurePosixPath
from typing import Any


# ============================================================
# CONSTANTS
# ============================================================

PYTHON_EXTENSIONS = {".py"}

JSON_EXTENSIONS = {".json"}

SOURCE_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hpp",
    ".cs",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".swift",
    ".kt",
    ".kts",
    ".scala",
    ".dart",
    ".vue",
    ".svelte",
}

CONFIG_FILENAMES = {
    "package.json",
    "tsconfig.json",
    "jsconfig.json",
    "pyproject.toml",
    "requirements.txt",
    "setup.cfg",
    "setup.py",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "cargo.toml",
    "go.mod",
    "composer.json",
    "gemfile",
}

PLACEHOLDER_PATTERNS = (
    r"\bTODO\b",
    r"\bFIXME\b",
    r"\bTBD\b",
    r"\bnot\s+implemented\b",
    r"\bimplementation\s+goes\s+here\b",
    r"\byour\s+code\s+here\b",
    r"\bplaceholder\s+implementation\b",
    r"\bpseudo[- ]?code\b",
)

PROSE_PREFIXES = (
    "here is the code",
    "here's the code",
    "here is the complete code",
    "here's the complete code",
    "here is the source code",
    "here's the source code",
    "here is the implementation",
    "here's the implementation",
    "below is the code",
    "below is the complete source code",
    "the following code",
)

KNOWN_STDLIB_MODULES = {
    "abc",
    "argparse",
    "array",
    "ast",
    "asyncio",
    "base64",
    "bisect",
    "builtins",
    "calendar",
    "collections",
    "concurrent",
    "contextlib",
    "copy",
    "csv",
    "dataclasses",
    "datetime",
    "decimal",
    "difflib",
    "dis",
    "email",
    "enum",
    "errno",
    "functools",
    "fractions",
    "getopt",
    "getpass",
    "glob",
    "gzip",
    "hashlib",
    "heapq",
    "hmac",
    "html",
    "http",
    "importlib",
    "inspect",
    "io",
    "ipaddress",
    "itertools",
    "json",
    "logging",
    "math",
    "mimetypes",
    "multiprocessing",
    "operator",
    "os",
    "pathlib",
    "pickle",
    "platform",
    "pprint",
    "queue",
    "random",
    "re",
    "secrets",
    "select",
    "selectors",
    "shlex",
    "shutil",
    "signal",
    "socket",
    "sqlite3",
    "ssl",
    "statistics",
    "string",
    "struct",
    "subprocess",
    "sys",
    "tempfile",
    "textwrap",
    "threading",
    "time",
    "timeit",
    "tomllib",
    "traceback",
    "types",
    "typing",
    "typing_extensions",
    "unittest",
    "urllib",
    "uuid",
    "venv",
    "warnings",
    "weakref",
    "xml",
    "zipfile",
    "zoneinfo",
}


# ============================================================
# GENERAL HELPERS
# ============================================================

def _clean(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _unique(values: list) -> list:
    return list(dict.fromkeys(values))


def _normalize_name(value: Any) -> str:
    return re.sub(
        r"[\s._-]+",
        "",
        _clean(value).casefold(),
    )


def _extension(filepath: str) -> str:
    return PurePosixPath(filepath).suffix.lower()


def _is_source_file(filepath: str) -> bool:
    return _extension(filepath) in SOURCE_EXTENSIONS


def _is_python_file(filepath: str) -> bool:
    return _extension(filepath) in PYTHON_EXTENSIONS


def _is_json_file(filepath: str) -> bool:
    return _extension(filepath) in JSON_EXTENSIONS


def _is_test_file(filepath: str) -> bool:
    path = filepath.casefold()
    parts = PurePosixPath(path).parts
    name = PurePosixPath(path).name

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


# ============================================================
# PATH GOVERNANCE
# ============================================================

def _validate_path(filepath: Any) -> tuple:
    """
    Return (normalized_path, error).

    Never silently repair an unsafe path.
    """

    if not isinstance(filepath, str):
        return "", "File path must be a string."

    raw = filepath.strip()

    if not raw:
        return "", "File path is empty."

    if "\x00" in raw or any(
        ord(character) < 32 for character in raw
    ):
        return "", "File path contains control characters."

    if raw.startswith(("/", "\\")):
        return "", "Absolute file paths are prohibited."

    if re.match(r"^[A-Za-z]:", raw):
        return "", "Windows drive paths are prohibited."

    if "\\" in raw:
        return "", "Backslash path separators are prohibited."

    segments = raw.split("/")

    if ".." in segments:
        return "", "Parent-directory traversal is prohibited."

    if "" in segments:
        return "", "Empty file path segments are prohibited."

    segments = [
        segment
        for segment in segments
        if segment != "."
    ]

    if not segments:
        return "", "Normalized file path is empty."

    return "/".join(segments), None


def _approved_files(project_design: dict) -> tuple:
    """
    Extract the authoritative file set.

    Returns:
        (approved_paths, purposes, errors)
    """

    errors = []
    paths = set()
    purposes = {}

    if not isinstance(project_design, dict):
        return set(), {}, [
            "Approved project design must be an object."
        ]

    files = project_design.get("files")

    if not isinstance(files, list):
        return set(), {}, [
            "Approved project design has no valid files list."
        ]

    if not files:
        errors.append(
            "Approved project design contains no files."
        )

    for index, item in enumerate(files):
        if not isinstance(item, dict):
            errors.append(
                f"Project design files[{index}] is malformed."
            )
            continue

        path, path_error = _validate_path(
            item.get("path")
        )

        if path_error:
            errors.append(
                f"Project design files[{index}]: {path_error}"
            )
            continue

        if path in paths:
            errors.append(
                f"Duplicate approved file path: {path}"
            )
            continue

        paths.add(path)

        purpose = _clean(item.get("purpose"))

        if not purpose:
            errors.append(
                f"Approved file {path!r} has no purpose."
            )

        purposes[path] = purpose

    return paths, purposes, errors


# ============================================================
# CONTENT VALIDATION
# ============================================================

def _validate_content(
    filepath: str,
    content: Any,
) -> tuple:
    """
    Return:
        (errors, warnings, syntax_details)
    """

    errors = []
    warnings = []

    syntax_details = {
        "checked": False,
        "language": None,
        "valid": None,
        "message": "",
    }

    if not isinstance(content, str):
        errors.append(
            "Generated file content must be text."
        )

        return errors, warnings, syntax_details

    if not content.strip():
        errors.append(
            "Generated file is empty."
        )

        return errors, warnings, syntax_details

    if content.lstrip().startswith("```"):
        errors.append(
            "Generated content starts with a Markdown code fence."
        )

    if content.rstrip().endswith("```"):
        errors.append(
            "Generated content ends with a Markdown code fence."
        )

    lower = content.lstrip().casefold()

    if any(
        lower.startswith(prefix)
        for prefix in PROSE_PREFIXES
    ):
        errors.append(
            "Generated content contains conversational prose."
        )

    if _is_source_file(filepath):
        for pattern in PLACEHOLDER_PATTERNS:
            if re.search(
                pattern,
                content,
                flags=re.IGNORECASE,
            ):
                warnings.append(
                    "Possible incomplete implementation "
                    f"matching {pattern!r}."
                )

    if _is_python_file(filepath):
        syntax_details["checked"] = True
        syntax_details["language"] = "Python"

        try:
            ast.parse(
                content,
                filename=filepath,
            )

            syntax_details["valid"] = True

        except SyntaxError as error:
            syntax_details["valid"] = False

            syntax_details["message"] = (
                f"line {error.lineno}: {error.msg}"
            )

            errors.append(
                "Python syntax error in "
                f"{filepath}: {syntax_details['message']}"
            )

    elif _is_json_file(filepath):
        syntax_details["checked"] = True
        syntax_details["language"] = "JSON"

        try:
            json.loads(content)
            syntax_details["valid"] = True

        except json.JSONDecodeError as error:
            syntax_details["valid"] = False

            syntax_details["message"] = (
                f"line {error.lineno}: {error.msg}"
            )

            errors.append(
                "JSON syntax error in "
                f"{filepath}: {syntax_details['message']}"
            )

    return (
        _unique(errors),
        _unique(warnings),
        syntax_details,
    )


# ============================================================
# PYTHON IMPORT ANALYSIS
# ============================================================

def _python_module_map(
    approved_paths: set,
) -> dict:
    """
    Build module-to-file mapping from approved Python files.

    This is an approximation of import resolution.
    """

    result = {}

    for path in approved_paths:
        if not path.endswith(".py"):
            continue

        pure = PurePosixPath(path)
        parts = list(pure.parts)

        if not parts:
            continue

        if parts[-1] == "__init__.py":
            module_parts = parts[:-1]
        else:
            module_parts = parts[:-1] + [
                pure.stem
            ]

        if not module_parts:
            continue

        module_name = ".".join(module_parts)

        result[module_name] = path

    return result


def _python_imports(
    filepath: str,
    content: str,
) -> list:
    """
    Extract Python import metadata using AST.
    """

    if not _is_python_file(filepath):
        return []

    try:
        tree = ast.parse(
            content,
            filename=filepath,
        )

    except SyntaxError:
        return []

    imports = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append({
                    "module": alias.name,
                    "relative_level": 0,
                    "kind": "import",
                })

        elif isinstance(node, ast.ImportFrom):
            imports.append({
                "module": node.module or "",
                "relative_level": node.level,
                "kind": "from",
            })

    return imports


def _validate_python_imports(
    filepath: str,
    content: str,
    approved_paths: set,
    generated_files: dict,
) -> tuple:
    """
    Detect selected local-import problems.

    External imports are reported conservatively.
    """

    errors = []
    warnings = []

    if not _is_python_file(filepath):
        return errors, warnings, []

    module_map = _python_module_map(
        approved_paths
    )

    imports = _python_imports(
        filepath,
        content,
    )

    current_parts = list(
        PurePosixPath(filepath).parts
    )

    current_package = current_parts[:-1]

    if (
        current_parts
        and current_parts[-1] == "__init__.py"
    ):
        current_package = current_parts[:-1]

    for imported in imports:
        module = imported["module"]
        level = imported["relative_level"]

        if level > 0:
            if level > len(current_package):
                errors.append(
                    f"Relative import escapes package "
                    f"boundary in {filepath}."
                )
                continue

            base_parts = (
                current_package[
                    :len(current_package) - level + 1
                ]
            )

            suffix_parts = (
                module.split(".")
                if module
                else []
            )

            target = ".".join(
                base_parts + suffix_parts
            )

            if target and target not in module_map:
                if not any(
                    key.startswith(target + ".")
                    for key in module_map
                ):
                    warnings.append(
                        "Relative import target is not "
                        f"found in planned files: {target}"
                    )

            continue

        if not module:
            continue

        root = module.split(".")[0]

        if root in KNOWN_STDLIB_MODULES:
            continue

        if module in module_map:
            continue

        if any(
            key.startswith(module + ".")
            for key in module_map
        ):
            continue

        if root in {
            key.split(".")[0]
            for key in module_map
        }:
            warnings.append(
                "Import may reference a missing "
                f"local module: {module}"
            )

    return (
        _unique(errors),
        _unique(warnings),
        imports,
    )


# ============================================================
# PATTERN CONFORMANCE EVIDENCE
# ============================================================

def _pattern_mappings_for_file(
    filepath: str,
    project_design: dict,
) -> list:
    mappings = project_design.get(
        "pattern_mapping",
        [],
    )

    if not isinstance(mappings, list):
        return []

    result = []

    for mapping in mappings:
        if not isinstance(mapping, dict):
            continue

        paths = mapping.get("files", [])

        if not isinstance(paths, list):
            continue

        if filepath in paths:
            result.append(mapping)

    return result


def _pattern_evidence(
    filepath: str,
    project_design: dict,
    pattern_details: dict,
) -> dict:
    """
    Verify declared pattern-to-file traceability.

    Does not infer GoF pattern implementations from names.
    """

    mappings = _pattern_mappings_for_file(
        filepath,
        project_design,
    )

    selected = pattern_details.get(
        "patterns",
        [],
    )

    if not isinstance(selected, list):
        selected = []

    selected_names = {
        _normalize_name(pattern.get("name"))
        for pattern in selected
        if isinstance(pattern, dict)
    }

    mapped_names = {
        _normalize_name(mapping.get("pattern"))
        for mapping in mappings
    }

    unapproved = sorted(
        name
        for name in mapped_names
        if name not in selected_names
    )

    return {
        "mapped_patterns": [
            mapping.get("pattern", "")
            for mapping in mappings
        ],
        "unapproved_mappings": unapproved,
        "implementation_verified": False,
        "verification_status":
            "Declared mapping only; source-level "
            "GoF verification is not performed here.",
    }


# ============================================================
# ARCHITECTURE CONFORMANCE EVIDENCE
# ============================================================

def _architecture_evidence(
    filepath: str,
    project_design: dict,
    architecture: dict,
) -> dict:
    """
    Report declared architectural context.

    File purpose is traceability metadata, not proof that
    source code preserves dependency or layer constraints.
    """

    purposes = {}

    for item in project_design.get(
        "files",
        [],
    ):
        if isinstance(item, dict):
            purposes[item.get("path")] = item.get(
                "purpose",
                "",
            )

    style = architecture.get(
        "style",
        {},
    )

    if not isinstance(style, dict):
        style = {}

    return {
        "file": filepath,
        "declared_purpose": purposes.get(
            filepath,
            "",
        ),
        "architecture_style": style.get(
            "name",
            "",
        ),
        "implementation_verified": False,
        "verification_status":
            "File-plan traceability only; architectural "
            "source conformance requires separate analysis.",
    }


# ============================================================
# SINGLE-FILE GOVERNANCE
# ============================================================

@observed_governance
def govern_generated_file(
    filepath: str,
    content: str,
    project_design: dict,
    architecture: dict | None = None,
    pattern_details: dict | None = None,
    generated_files: dict | None = None,
) -> dict:
    """
    Validate a generated file against the approved plan.

    The file is accepted only when deterministic hard
    constraints pass.

    Warnings are evidence for later stages and do not
    automatically reject a file.
    """

    errors = []
    warnings = []

    architecture = (
        architecture
        if isinstance(architecture, dict)
        else {}
    )

    pattern_details = (
        pattern_details
        if isinstance(pattern_details, dict)
        else {}
    )

    generated_files = (
        generated_files
        if isinstance(generated_files, dict)
        else {}
    )

    approved_paths, purposes, plan_errors = (
        _approved_files(project_design)
    )

    errors.extend(plan_errors)

    normalized_path, path_error = _validate_path(
        filepath
    )

    if path_error:
        errors.append(path_error)

    elif normalized_path not in approved_paths:
        errors.append(
            "Generated file is not approved by "
            f"Project Designer: {normalized_path}"
        )

    content_errors, content_warnings, syntax = (
        _validate_content(
            normalized_path or _clean(filepath),
            content,
        )
    )

    errors.extend(content_errors)
    warnings.extend(content_warnings)

    import_details = []

    if (
        normalized_path
        and isinstance(content, str)
        and content.strip()
    ):
        (
            import_errors,
            import_warnings,
            import_details,
        ) = _validate_python_imports(
            filepath=normalized_path,
            content=content,
            approved_paths=approved_paths,
            generated_files=generated_files,
        )

        errors.extend(import_errors)
        warnings.extend(import_warnings)

    pattern_evidence = _pattern_evidence(
        normalized_path,
        project_design
        if isinstance(project_design, dict)
        else {},
        pattern_details,
    )

    if pattern_evidence["unapproved_mappings"]:
        errors.append(
            "File has mappings to unapproved patterns: "
            + ", ".join(
                pattern_evidence["unapproved_mappings"]
            )
        )

    architecture_evidence = _architecture_evidence(
        normalized_path,
        project_design
        if isinstance(project_design, dict)
        else {},
        architecture,
    )

    return {
        "valid": not errors,
        "errors": _unique(errors),
        "warnings": _unique(warnings),
        "file": normalized_path,
        "purpose": purposes.get(
            normalized_path,
            "",
        ),
        "syntax": syntax,
        "imports": import_details,
        "pattern_evidence": pattern_evidence,
        "architecture_evidence": architecture_evidence,
        "limitations": [
            "Passing syntax checks does not imply "
            "successful compilation or execution.",
            "Python import analysis is approximate.",
            "Pattern mapping does not prove correct "
            "GoF implementation.",
            "Architecture evidence is based on "
            "declared file responsibilities.",
        ],
    }


# ============================================================
# COMPLETE-PROJECT GOVERNANCE
# ============================================================

@observed_governance
def govern_generated_project(
    generated_files: dict,
    project_design: dict,
    architecture: dict | None = None,
    pattern_details: dict | None = None,
) -> dict:
    """
    Validate all generated files against the project plan.

    A complete project requires:
        - Every approved file to be generated.
        - No extra file to be generated.
        - Every generated file to pass local governance.

    Does not build or execute the project.
    """

    errors = []
    warnings = []

    architecture = (
        architecture
        if isinstance(architecture, dict)
        else {}
    )

    pattern_details = (
        pattern_details
        if isinstance(pattern_details, dict)
        else {}
    )

    if not isinstance(generated_files, dict):
        generated_files = {}
        errors.append(
            "generated_files must be a dictionary."
        )

    approved_paths, _, plan_errors = (
        _approved_files(project_design)
    )

    errors.extend(plan_errors)

    normalized_generated = {}
    unsafe_paths = []

    for raw_path, content in generated_files.items():
        path, path_error = _validate_path(raw_path)

        if path_error:
            unsafe_paths.append(str(raw_path))
            errors.append(
                f"Unsafe generated path {raw_path!r}: "
                f"{path_error}"
            )
            continue

        if path in normalized_generated:
            errors.append(
                f"Duplicate normalized generated path: "
                f"{path}"
            )
            continue

        normalized_generated[path] = content

    actual_paths = set(normalized_generated)

    missing_files = sorted(
        approved_paths - actual_paths
    )

    extra_files = sorted(
        actual_paths - approved_paths
    )

    if missing_files:
        errors.append(
            "Missing approved project files: "
            + ", ".join(missing_files)
        )

    if extra_files:
        errors.append(
            "Unapproved generated files: "
            + ", ".join(extra_files)
        )

    file_results = {}

    for filepath, content in normalized_generated.items():
        result = govern_generated_file(
            filepath=filepath,
            content=content,
            project_design=project_design,
            architecture=architecture,
            pattern_details=pattern_details,
            generated_files=normalized_generated,
        )

        file_results[filepath] = result

        if not result["valid"]:
            errors.extend(
                f"{filepath}: {error}"
                for error in result["errors"]
            )

        warnings.extend(
            f"{filepath}: {warning}"
            for warning in result["warnings"]
        )

    approved_pattern_names = {
        _normalize_name(pattern.get("name"))
        for pattern in pattern_details.get(
            "patterns",
            [],
        )
        if isinstance(pattern, dict)
    }

    mapped_pattern_names = {
        _normalize_name(mapping.get("pattern"))
        for mapping in project_design.get(
            "pattern_mapping",
            [],
        )
        if isinstance(mapping, dict)
    }

    missing_pattern_mappings = sorted(
        approved_pattern_names - mapped_pattern_names
    )

    unapproved_pattern_mappings = sorted(
        mapped_pattern_names - approved_pattern_names
    )

    if missing_pattern_mappings:
        errors.append(
            "Approved patterns missing project mappings: "
            + ", ".join(missing_pattern_mappings)
        )

    if unapproved_pattern_mappings:
        errors.append(
            "Unapproved patterns in project mappings: "
            + ", ".join(unapproved_pattern_mappings)
        )

    return {
        "valid": not errors,
        "complete": (
            not missing_files
            and not extra_files
            and not unsafe_paths
        ),
        "errors": _unique(errors),
        "warnings": _unique(warnings),
        "expected_files": sorted(approved_paths),
        "generated_files": sorted(actual_paths),
        "missing_files": missing_files,
        "extra_files": extra_files,
        "unsafe_paths": unsafe_paths,
        "file_count": len(actual_paths),
        "approved_file_count": len(approved_paths),
        "file_results": file_results,
        "pattern_traceability": {
            "approved_patterns": sorted(
                approved_pattern_names
            ),
            "mapped_patterns": sorted(
                mapped_pattern_names
            ),
            "missing_mappings":
                missing_pattern_mappings,
            "unapproved_mappings":
                unapproved_pattern_mappings,
            "implementation_verified": False,
        },
        "limitations": [
            "The project has not been compiled or executed.",
            "External dependency resolution has not been "
            "verified.",
            "Architecture conformance is not proven "
            "by file-plan metadata.",
            "GoF pattern conformance is not proven "
            "by declared mappings.",
            "Behavioral correctness requires subsequent "
            "tests and independent verification.",
        ],
    }
