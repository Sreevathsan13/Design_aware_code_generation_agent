
"""
Requirement Analyzer
====================

LangGraph node responsible for extracting software requirements
from a natural-language user request.

Responsibilities:
1. Ask the LLM to analyze the requirement.
2. Parse its structured JSON response.
3. Normalize the requirement model.
4. Validate the complete requirement schema.
5. Apply local requirement governance.
6. Retry invalid model responses.
7. Commit only validated analysis to LangGraph state.

The Analyzer does not choose architecture, design patterns,
project structure, technologies, or source code.

The original user requirement remains authoritative.
"""
from agent.diagnostics import invoke_llm, log_exception, observed_stage

from copy import deepcopy
import json
import re
from typing import Any

from agent.technology_constraints import technology_constraint_instructions, detect_constraints
from agent.state import AgentState
from agent.model.llama_llm import get_llama_model
from agent.nodes.requirement_governance import govern_requirements
from agent.universal_requirement_governance import govern_universal_requirements
from agent.requirement_legacy_adapter import adapt_requirements_to_legacy
from agent.requirement_source_anchoring import anchor_requirement_proposal, source_clause_inventory


# ============================================================
# CONFIGURATION
# ============================================================

MAX_ANALYZER_ATTEMPTS = 2

ANALYSIS_LIST_FIELDS = (
    "functional_reqs",
    "actors",
    "entities",
    "business_rules",
    "responsibilities",
    "constraints",
    "technical_challenges",
    "quality_requirements",
    "uncertainties",
)

PLACEHOLDER_VALUES = {
    "a concrete behavior required by the user",
    "actor name",
    "capability supported by the requirement",
    "domain entity name",
    "what the domain concept represents",
    "important attribute or state supported by the requirement",
    "domain behavior supported by the requirement",
    "rule the software must enforce",
    "explicit or implied",
    "logical responsibility area",
    "what this area must accomplish",
    "restriction or technical constraint",
    "engineering problem area",
    "problem that must be handled",
    "requirement-grounded reason this problem exists",
    "quality attribute",
    "requirement-grounded reason it matters",
    "genuinely important ambiguity",
}


# ============================================================
# RESPONSE EXTRACTION
# ============================================================

def _extract_response_text(response: Any) -> str:
    """
    Convert a LangChain model response into plain text.
    """

    if hasattr(response, "content"):
        content = response.content

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts = []

            for item in content:
                if isinstance(item, str):
                    parts.append(item)

                elif isinstance(item, dict):
                    if isinstance(item.get("text"), str):
                        parts.append(item["text"])

            if parts:
                return "\n".join(parts)

        return str(content)

    return str(response)


def _extract_json(response_text: str) -> dict:
    """
    Extract a JSON object from an LLM response.

    Supports:
    - Plain JSON
    - Markdown-fenced JSON
    - Text surrounding a JSON object
    """

    if not isinstance(response_text, str):
        raise ValueError(
            "LLM response must be text."
        )

    text = response_text.strip()

    if not text:
        raise ValueError(
            "Empty response received from Llama."
        )

    try:
        parsed = json.loads(text)

        if isinstance(parsed, dict):
            return parsed

        raise ValueError(
            "Expected a JSON object."
        )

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

    decoder = json.JSONDecoder()

    for index, character in enumerate(text):
        if character != "{":
            continue

        try:
            parsed, _ = decoder.raw_decode(
                text[index:]
            )

            if isinstance(parsed, dict):
                return parsed

        except json.JSONDecodeError:
            continue

    raise ValueError(
        "No valid JSON object found in Llama response."
    )


# ============================================================
# NORMALIZATION
# ============================================================

def _deduplicate_strings(values: Any) -> list[str]:
    """
    Remove duplicate non-empty strings while preserving order.
    """

    if not isinstance(values, list):
        raise ValueError("Expected a list of non-empty strings before normalization.")

    result = []
    seen = set()

    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Malformed string-list entries must be rejected before normalization.")

        cleaned = value.strip()

        key = cleaned.casefold()

        if key in seen:
            continue

        seen.add(key)
        result.append(cleaned)

    return result


def _empty_analysis() -> dict:
    """
    Return the canonical empty requirement model.
    """

    return {
        "functional_reqs": [],
        "actors": [],
        "entities": [],
        "business_rules": [],
        "responsibilities": [],
        "constraints": [],
        "technical_challenges": [],
        "quality_requirements": [],
        "uncertainties": [],
    }


def _normalize_analysis(parsed: dict) -> dict:
    """
    Normalize a candidate without inventing missing content.

    Missing fields become empty lists, but the original missing
    fields are checked separately before normalization. Malformed constraint
    values are retained so validation diagnoses their actual representation;
    nested constraint objects are never converted or filled automatically.
    """

    structured = _empty_analysis()

    if not isinstance(parsed, dict):
        return structured

    for field in ANALYSIS_LIST_FIELDS:
        value = parsed.get(field, [])

        if isinstance(value, list):
            structured[field] = value

    if "constraints" in parsed:
        structured["constraints"] = parsed["constraints"]

    structured["functional_reqs"] = (
        _deduplicate_strings(
            structured["functional_reqs"]
        )
    )

    structured["uncertainties"] = (
        _deduplicate_strings(
            structured["uncertainties"]
        )
    )

    return structured


# ============================================================
# VALIDATION HELPERS
# ============================================================

def _find_placeholder_values(
    value: Any,
    path: str = "analysis",
) -> list[str]:
    """
    Find placeholder text copied from schema instructions.
    """

    errors = []

    if isinstance(value, dict):
        for key, child in value.items():
            errors.extend(
                _find_placeholder_values(
                    child,
                    f"{path}.{key}",
                )
            )

    elif isinstance(value, list):
        for index, child in enumerate(value):
            errors.extend(
                _find_placeholder_values(
                    child,
                    f"{path}[{index}]",
                )
            )

    elif isinstance(value, str):
        normalized = value.strip().lower()

        if normalized in PLACEHOLDER_VALUES:
            errors.append(
                f"{path} contains template placeholder: "
                f"{value!r}"
            )

    return errors


def _validate_required_string(
    item: dict,
    key: str,
    path: str,
    errors: list,
) -> None:
    """
    Check that a required string is present and non-empty.
    """

    value = item.get(key)

    if not isinstance(value, str) or not value.strip():
        errors.append(
            f"{path}.{key} must be a non-empty string."
        )


def _validate_string_list(
    value: Any,
    path: str,
    errors: list,
) -> None:
    """
    Check a list of non-empty strings.
    """

    if not isinstance(value, list):
        errors.append(
            f"{path} must be a list."
        )
        return

    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            errors.append(
                f"{path}[{index}] must be a non-empty string; received "
                + ({dict: "object", list: "array", type(None): "null", bool: "boolean",
                    int: "number", float: "number", str: "empty or whitespace-only string"}
                   .get(type(item), type(item).__name__)) + "."
            )


def _validate_object_list(
    value: Any,
    path: str,
    required_strings: tuple[str, ...],
    required_string_lists: tuple[str, ...],
    errors: list,
) -> None:
    """
    Validate a list of objects with required fields.
    """

    if not isinstance(value, list):
        errors.append(
            f"{path} must be a list."
        )
        return

    for index, item in enumerate(value):
        item_path = f"{path}[{index}]"

        if not isinstance(item, dict):
            errors.append(
                f"{item_path} must be an object."
            )
            continue

        for key in required_strings:
            _validate_required_string(
                item,
                key,
                item_path,
                errors,
            )

        for key in required_string_lists:
            _validate_string_list(
                item.get(key),
                f"{item_path}.{key}",
                errors,
            )


def _validate_sourced_rules(
    value: Any,
    path: str,
    content_field: str,
    errors: list,
) -> None:
    """
    Validate business rules and implementation constraints.
    """

    if not isinstance(value, list):
        errors.append(
            f"{path} must be a list."
        )
        return

    for index, item in enumerate(value):
        item_path = f"{path}[{index}]"

        if not isinstance(item, dict):
            errors.append(
                f"{item_path} must be an object."
            )
            continue

        _validate_required_string(
            item,
            content_field,
            item_path,
            errors,
        )

        if item.get("source") not in (
            "explicit",
            "implied",
        ):
            errors.append(
                f"{item_path}.source must be "
                "'explicit' or 'implied'."
            )


# ============================================================
# REQUIREMENT SCHEMA VALIDATION
# ============================================================

def _validate_analysis(analysis: dict) -> dict:
    """
    Validate the requirement model's structural contract.

    This does not prove that every extracted requirement
    is semantically supported by the original input.
    """

    errors = []
    warnings = []

    if not isinstance(analysis, dict):
        return {
            "valid": False,
            "errors": [
                "Analyzer output must be a JSON object."
            ],
            "warnings": [],
        }

    for field in ANALYSIS_LIST_FIELDS:
        if field not in analysis:
            errors.append(
                f"Missing required field: {field}"
            )

        elif not isinstance(analysis[field], list):
            errors.append(
                f"Field '{field}' must be a list."
            )

    if errors:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
        }

    if not analysis["functional_reqs"]:
        errors.append(
            "Analyzer produced no functional requirements."
        )

    _validate_string_list(
        analysis["functional_reqs"],
        "analysis.functional_reqs",
        errors,
    )

    _validate_object_list(
        analysis["actors"],
        "analysis.actors",
        required_strings=("name",),
        required_string_lists=("capabilities",),
        errors=errors,
    )

    _validate_object_list(
        analysis["entities"],
        "analysis.entities",
        required_strings=(
            "name",
            "responsibility",
        ),
        required_string_lists=(
            "attributes",
            "behaviors",
        ),
        errors=errors,
    )

    _validate_sourced_rules(
        analysis["business_rules"],
        "analysis.business_rules",
        "rule",
        errors,
    )

    _validate_object_list(
        analysis["responsibilities"],
        "analysis.responsibilities",
        required_strings=(
            "area",
            "responsibility",
        ),
        required_string_lists=(),
        errors=errors,
    )

    _validate_sourced_rules(
        analysis["constraints"],
        "analysis.constraints",
        "constraint",
        errors,
    )

    _validate_object_list(
        analysis["technical_challenges"],
        "analysis.technical_challenges",
        required_strings=(
            "area",
            "challenge",
            "reason",
        ),
        required_string_lists=(),
        errors=errors,
    )

    for index, item in enumerate(analysis["quality_requirements"]):
        path = f"analysis.quality_requirements[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{path} must be an object.")
            continue
        _validate_required_string(item, "quality", path, errors)
        if "reason" not in item:
            errors.append(f"{path}.reason must be present (null or a non-empty string).")
        elif item["reason"] is not None and (not isinstance(item["reason"], str) or not item["reason"].strip()):
            errors.append(f"{path}.reason must be null or a non-empty string.")

    _validate_string_list(
        analysis["uncertainties"],
        "analysis.uncertainties",
        errors,
    )

    errors.extend(
        _find_placeholder_values(analysis)
    )

    return {
        "valid": not errors,
        "errors": list(dict.fromkeys(errors)),
        "warnings": warnings,
    }


def _validate_original_schema(parsed: dict) -> dict:
    """
    Detect missing or malformed fields before normalization.

    Without this check, normalization could hide missing fields
    by replacing them with empty lists.
    """

    errors = []

    if not isinstance(parsed, dict):
        return {
            "valid": False,
            "errors": [
                "LLM response must be a JSON object."
            ],
            "warnings": [],
        }

    for field in ANALYSIS_LIST_FIELDS:
        if field not in parsed:
            errors.append(
                f"Original LLM response omitted '{field}'."
            )

        elif not isinstance(parsed[field], list):
            errors.append(
                f"Original LLM field '{field}' is not a list."
                + (" Expected [{\"constraint\": text, \"source\": \"explicit\" or \"implied\"}]; nested required/prohibited/advisory objects are unsupported."
                   if field == "constraints" else "")
            )

    if errors:
        return {"valid": False, "errors": errors, "warnings": []}

    # Validate every canonical item and nested field before any normalization.
    return _validate_analysis(parsed)


# ============================================================
# PROMPT
# ============================================================

def _build_prompt(
    requirement: str,
    repair_errors=None,
) -> str:
    """
    Build the Requirement Analyzer prompt.

    The prompt deliberately avoids filled examples so that
    smaller models do not copy fictional domain content.
    """

    repair_errors = (
        repair_errors
        if isinstance(repair_errors, list)
        else []
    )

    repair_section = ""

    if repair_errors:
        formatted_errors = json.dumps(
            repair_errors,
            indent=2,
            ensure_ascii=False,
        )

        repair_section = f"""
PREVIOUS RESPONSE FAILED VALIDATION

Errors:
{formatted_errors}

Regenerate the COMPLETE JSON object.

Correct the errors without inventing requirements.
A field-path item-type error requires changing that item's JSON representation,
not deleting the requested behavior. functional_reqs and uncertainties contain
strings, not objects. Return every required field in the complete object.
"""

    return f"""
ROLE

You are the Requirement Analyzer in an architecture-aware
software engineering pipeline.

Your only responsibility is to determine WHAT software
the user requested.

You do not decide HOW it will be implemented.


ORIGINAL USER REQUIREMENT

{requirement}


SOURCE OF TRUTH

The original user requirement is authoritative.

Preserve every explicitly requested behavior and constraint.

Every extracted claim must be directly supported by the
requirement or logically necessary to satisfy it.

Do not invent features, actors, technologies, integrations,
business rules, or quality attributes because they are
common in similar applications.

If something is genuinely ambiguous, record it as an
uncertainty instead of presenting an assumption as fact.


REQUIRED CATEGORIES

Return exactly these nine categories:

1. functional_reqs
2. actors
3. entities
4. business_rules
5. responsibilities
6. constraints
7. technical_challenges
8. quality_requirements
9. uncertainties


CATEGORY DEFINITIONS

functional_reqs:
An array of non-empty JSON strings describing concrete observable software behaviors.
Each item MUST be a string, never an object containing behavior, description,
id, or other fields. Do not wrap a behavior in an object.
uncertainties is also an array of non-empty strings. All other list fields
must use the object shapes specified below; nested string lists must contain
only non-empty strings.

Keep distinct explicit behaviors separate.

actors:
People, systems, devices, or external parties that interact
with the requested software.

Each actor has:
- name: string
- capabilities: list of strings

entities:
Problem-domain concepts needed by the software.

Each entity has:
- name: string
- responsibility: string
- attributes: list of strings
- behaviors: list of strings

Do not invent implementation classes, controllers,
repositories, services, adapters, or packages.

business_rules:
Rules the software must enforce.

Each rule has:
- rule: string
- source: "explicit" or "implied"

Use "implied" only when logically necessary.

responsibilities:
Conceptual responsibility areas required by the behavior.

Each item has:
- area: string
- responsibility: string

Do not turn responsibilities into architecture layers,
files, classes, or services.

constraints:
Restrictions the implementation must respect.

constraints MUST be a JSON list, never an object containing
required/prohibited/advisory categories or technology category keys.

Each list item has exactly the canonical fields:
- constraint: non-empty string describing the restriction and its modality
- source: "explicit" or "implied" (provenance, NOT mandatory/optional status)

Preserve modality in constraint text:
- Mandatory: "Must use <technology>."
- Prohibited: "Must not use <technology>."
- Advisory: "May use <technology> (optional)."
Do not put required, prohibited, or advisory in the source field.

INPUT-DERIVED TECHNOLOGY CONSTRAINTS IN THE REQUIRED LIST FORMAT

{json.dumps(technology_constraint_instructions(requirement), indent=2)}

Preserve these input-derived constraints, their modalities, and all other
explicit restrictions. Return them as items in the constraints LIST.
Do not replace this list with the detector's internal grouped representation.
Include runtimes, authentication mechanisms, API styles and access controls.

Preserve explicitly requested languages, frameworks,
databases, runtimes, libraries, protocols, operating
systems, testing tools, and deployment restrictions.

Do not select unspecified technologies.

technical_challenges:
Real engineering problems created by the requirement.

Each item has:
- area: string
- challenge: string
- reason: string

Describe the problem, not a chosen solution.

Do not invent networking, authentication, persistence,
concurrency, scheduling, or integrations.

quality_requirements:
Quality attributes explicitly requested or strongly
implied by required behavior.

Each item has:
- quality: non-empty string
- reason: null or a non-empty string; the key is required
Use null when no supported justification is supplied. Never invent a reason.

Do not automatically invent scalability, security,
availability, performance, or extensibility.

uncertainties:
A list of genuine ambiguities that materially affect
the meaning of the software.

Do not list every unspecified implementation choice.
Return an empty list when there are no material
uncertainties.


STRICT AGENT BOUNDARY

You MUST NOT:

- Choose an architecture
- Recommend an architecture style
- Select GoF design patterns
- Design implementation classes
- Design files or directories
- Generate source code
- Select unspecified technologies
- Invent integrations or business features

Other pipeline stages handle those decisions.


COMPLETENESS CHECK

Before responding:

1. Re-read the original requirement.
2. Preserve every explicitly requested behavior.
3. Preserve explicit business rules.
4. Preserve technology and testing constraints.
5. Remove unsupported features and assumptions.
6. Ensure uncertainties do not contradict the input.
7. Ensure no architecture or pattern decision was made.


OUTPUT CONTRACT

Return exactly ONE valid JSON object.

Use these top-level keys and types:

{{
  "functional_reqs": [],
  "actors": [],
  "entities": [],
  "business_rules": [],
  "responsibilities": [],
  "constraints": [],
  "technical_challenges": [],
  "quality_requirements": [],
  "uncertainties": []
}}

The arrays above define the top-level structure only.

Populate them with requirement-specific values using the
field shapes described earlier.

Do not copy placeholder phrases or schema descriptions
as requirement values.

Return ONLY JSON.

No Markdown.
No code fences.
No introduction.
No conclusion.

The first character must be {{.
The final character must be }}.

{repair_section}
"""


# ============================================================
# REQUIREMENT ANALYZER NODE
# ============================================================

def _analyze_legacy_requirement(
    state: AgentState,
) -> AgentState:
    """
    LangGraph Requirement Analyzer node.

    Only a locally validated requirement model is committed
    to 'analysis_structured'.

    Invalid candidates remain available separately for
    debugging and research evaluation.
    """

    raw_requirement = state.get(
        "requirement",
        "",
    )

    requirement = (
        raw_requirement.strip()
        if isinstance(raw_requirement, str)
        else ""
    )

    logs = state.get(
        "logs",
        [],
    )

    if not isinstance(logs, list):
        logs = []

    # --------------------------------------------------------
    # EMPTY INPUT
    # --------------------------------------------------------

    if not requirement:
        candidate = _empty_analysis()

        candidate["uncertainties"] = [
            "No software requirement was provided."
        ]

        validation = {
            "valid": False,
            "errors": [
                "Original user requirement is empty."
            ],
            "warnings": [],
            "traceability": [],
            "limitations": [],
        }

        candidate["validation"] = validation

        return {
            "analysis": (
                "No software requirement was provided."
            ),
            "analysis_structured": {},
            "candidate_analysis_structured": candidate,
            "requirement_governance": validation,
            "current_step": "analyze_requirement",
            "logs": logs + [
                "✗ Requirement analysis failed: empty requirement"
            ],
        }

    # --------------------------------------------------------
    # INITIAL STATE
    # --------------------------------------------------------

    last_response = ""

    final_analysis = _empty_analysis()

    final_validation = {
        "valid": False,
        "errors": [
            "Requirement Analyzer has not run yet."
        ],
        "warnings": [],
        "traceability": [],
        "limitations": [],
    }

    invocation_error = None

    # --------------------------------------------------------
    # MODEL INVOCATION
    # --------------------------------------------------------

    try:
        llm = get_llama_model().bind(format="json")

    except Exception as error:
        log_exception(__name__)
        invocation_error = str(error)
        llm = None

        final_validation = {
            "valid": False,
            "errors": [
                f"Failed to initialize Llama model: {error}"
            ],
            "warnings": [],
            "traceability": [],
            "limitations": [],
        }

    if llm is not None:
        for attempt in range(
            1,
            MAX_ANALYZER_ATTEMPTS + 1,
        ):
            repair_errors = (
                final_validation.get("errors", [])
                if attempt > 1
                else []
            )

            prompt = _build_prompt(
                requirement=requirement,
                repair_errors=repair_errors,
            )


            # ------------------------------------------------
            # CALL LLM
            # ------------------------------------------------

            try:
                response = invoke_llm(llm, prompt)

                response_text = _extract_response_text(
                    response
                )

                last_response = response_text

            except Exception as error:
                log_exception(__name__)
                invocation_error = str(error)

                final_validation = {
                    "valid": False,
                    "errors": [
                        f"LLM invocation failed: {error}"
                    ],
                    "warnings": [],
                    "traceability": [],
                    "limitations": [],
                }

                break


            # ------------------------------------------------
            # PARSE
            # ------------------------------------------------

            try:
                parsed = _extract_json(
                    response_text
                )

                original_schema_validation = (
                    _validate_original_schema(
                        parsed
                    )
                )

                if original_schema_validation["valid"] is not True:
                    # Retain the invalid proposal as evidence, but never normalize
                    # it or treat it as accepted requirement information.
                    final_analysis = parsed
                    final_validation = {
                        **original_schema_validation,
                        "failure_phase": "original_schema",
                        "traceability": [],
                        "limitations": [],
                    }
                    continue

                candidate_analysis = (
                    _normalize_analysis(
                        parsed
                    )
                )

                schema_validation = (
                    _validate_analysis(
                        candidate_analysis
                    )
                )

                # Preserve errors detected before normalization.
                schema_validation["errors"] = (
                    original_schema_validation["errors"]
                    + schema_validation["errors"]
                )

                schema_validation["valid"] = (
                    original_schema_validation["valid"]
                    and schema_validation["valid"]
                )

                # --------------------------------------------
                # LOCAL REQUIREMENT GOVERNANCE
                # --------------------------------------------

                candidate_validation = (
                    govern_requirements(
                        requirement=requirement,
                        analysis=candidate_analysis,
                        schema_validation=schema_validation,
                    )
                )

            except Exception as error:
                log_exception(__name__)
                final_analysis = _empty_analysis()

                final_validation = {
                    "valid": False,
                    "errors": [
                        "Analyzer response could not be "
                        f"processed: {error}"
                    ],
                    "warnings": [],
                    "traceability": [],
                    "limitations": [],
                }


                continue

            # ------------------------------------------------
            # SAVE CANDIDATE AND VERDICT
            # ------------------------------------------------

            final_analysis = candidate_analysis
            final_validation = candidate_validation


            # ------------------------------------------------
            # ACCEPT OR RETRY
            # ------------------------------------------------

            if candidate_validation.get(
                "valid",
                False,
            ):
                break


    # --------------------------------------------------------
    # FINALIZE
    # --------------------------------------------------------

    final_analysis["validation"] = final_validation

    is_valid = bool(
        final_validation.get(
            "valid",
            False,
        )
    )


    if invocation_error:
        log_message = (
            "✗ Requirement Analyzer LLM call failed"
        )

    elif is_valid:
        log_message = (
            "✓ Requirement analyzed and locally validated"
        )

    else:
        log_message = (
            "✗ Requirement analysis failed local governance"
        )

    # --------------------------------------------------------
    # LANGGRAPH STATE UPDATE
    # --------------------------------------------------------

    return {
        # Original LLM response for debugging and UI.
        "analysis": last_response,

        # Only accepted analysis is authoritative.
        "analysis_structured": (
            final_analysis
            if is_valid
            else {}
        ),

        # Candidate is retained even when rejected.
        "candidate_analysis_structured": (
            final_analysis
        ),

        # Local governance verdict.
        "requirement_governance": (
            final_validation
        ),

        "current_step": "analyze_requirement",

        "logs": logs + [
            log_message
        ],
    }


# Canonical integration is opt-in; the legacy implementation above is unchanged.
def _parse_canonical_json(text: str) -> dict:
    """Accept one complete JSON object, never fenced/prose/nested recovery."""
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    parsed = json.loads(text, object_pairs_hook=unique_object,
                        parse_constant=invalid_constant)
    if not isinstance(parsed, dict):
        raise ValueError("Canonical response must be one JSON object.")
    return parsed


EXTRACTION_CATEGORIES = ("functional", "business_rule", "constraint", "quality",
                         "data", "verification", "domain")
EXTRACTION_MODALITIES = ("mandatory", "prohibited", "advisory", "unspecified")


def _build_canonical_prompt(requirement: str, errors=None) -> str:
    """Small model-facing contract; Python owns canonical metadata."""
    return f"""Extract software obligations from SOURCE. Return ONLY this JSON shape:
{{"requirements": [{{"statement": "...", "evidence": {{"source_unit_id": "S1"}},
"category": "functional", "modality": "mandatory"}}]}}
Every item requires all four fields. No other fields.
category: functional, business_rule, constraint, quality, data, verification, domain.
functional = observable capability; business_rule = domain policy or quantity limit;
constraint = mandated programming languages, frameworks, databases and technology stacks.
"technology" is NOT an allowed category; technology is a subtype of constraint,
not a replacement category. Business rules are domain operating policies, not
mandated implementation technologies. Never put a required stack in business_rule.
modality: mandatory (required capability/technology), prohibited (forbidden behavior),
advisory (optional suggestion), unspecified (no normative force stated).
For each functional requirement, extract ONE independently implementable and
independently testable action. A shared actor, object, sentence or workflow does
not combine separate capabilities into one requirement. If one action could be
implemented or tested without the other, return separate items for those actions.
Before returning, re-read each source unit and account for every requested action,
including coordinated action lists; do not drop an action while separating others.
Preserve each action's original actor, object and applicable conditions. Keep
logically inseparable conditions, alternatives and qualifiers with their action;
do not split compound object names or turn conditions into invented capabilities.
Preserve dates, numerical limits, prohibitions, security requirements and mandated
technology choices in full, including availability and temporal qualifiers.
An introductory system description that only states project scope is context,
not an additional functional capability. Retain any concrete behavior it requests.
Preserve exact source roles; never substitute generic roles.
Do not invent obligations, actors, conditions or implementation technologies.
Independent actions may reference the SAME original compound source unit.
Select evidence.source_unit_id from SOURCE UNITS.
Choose the unit that DIRECTLY supports the specific action and its qualifiers,
not a product-title unit merely naming the system. Two independent actions may
legitimately share their compound source sentence. Python copies the unit's
original text and positions. Never use a rewritten statement as
a quotation. Keep business-rule and technology statements verbatim from their unit.
Optional alternative evidence: {{"quote": "exact original substring"}}; it must match
uniquely. If both quote and source_unit_id are supplied, quote must equal that
unit's entire exact text. Missing, unknown or conflicting references are rejected.
SOURCE UNITS: {json.dumps([{"source_unit_id": u["unit_id"], "text": u["exact_text"]} for u in source_clause_inventory(requirement)], ensure_ascii=False)}
No IDs, registry, schema version, offsets, relationships or legacy hints.
Exact anchoring does not prove semantic completeness.
SOURCE: {json.dumps(requirement, ensure_ascii=False)}
Previous feedback (regenerate the COMPLETE object): {json.dumps(errors or [], ensure_ascii=False)}
"""


def _construct_canonical_extraction(extraction):
    """Validate minimal extraction before generating only mechanical metadata."""
    errors = []
    if (not isinstance(extraction, dict) or set(extraction) != {"requirements"}
            or not isinstance(extraction.get("requirements"), list) or not extraction["requirements"]):
        return {"valid": False, "errors": ["Extraction must contain only a nonempty requirements array."], "proposal": None}
    requirements = []
    for index, item in enumerate(extraction["requirements"]):
        path = f"requirements[{index}]"
        if not isinstance(item, dict) or set(item) != {"statement", "evidence", "category", "modality"}:
            errors.append(f"{path} must contain exactly statement, evidence, category, modality.")
            continue
        if not isinstance(item["statement"], str) or not item["statement"].strip():
            errors.append(f"{path}.statement must be a nonempty string.")
        evidence = item["evidence"]
        if (not isinstance(evidence, dict) or not evidence
                or set(evidence) - {"quote", "source_unit_id"}
                or any(not isinstance(value, str) or not value.strip() for value in evidence.values())):
            errors.append(f"{path}.evidence must contain nonempty source_unit_id and/or quote strings only.")
        if not isinstance(item["category"], str) or item["category"] not in EXTRACTION_CATEGORIES:
            errors.append(f"{path}.category must be one of {', '.join(EXTRACTION_CATEGORIES)}; received {item["category"]!r}.")
        if not isinstance(item["modality"], str) or item["modality"] not in EXTRACTION_MODALITIES:
            errors.append(f"{path}.modality must be one of {', '.join(EXTRACTION_MODALITIES)}.")
        requirements.append({"id": f"R{index+1}", "statement": item["statement"],
                             "classifications": [item["category"]], "modality": item["modality"],
                             "evidence": deepcopy(evidence)})
    if errors:
        return {"valid": False, "errors": errors, "proposal": None}
    used = {item["category"] for item in extraction["requirements"]}
    proposal = {"schema_version": "1.0", "classification_registry": [
        {"id": category, "definition": category} for category in EXTRACTION_CATEGORIES if category in used],
        "requirements": requirements}
    return {"valid": True, "errors": [], "proposal": proposal}


def _canonical_retry_feedback(errors, anchoring, source_text=""):
    """Carry advisory findings into an existing retry, never turn them into gates."""
    feedback = list(errors)
    if errors:
        feedback.append('Regenerate the COMPLETE extraction proposal, preserving all previously valid obligations, source roles, conditions, dates, quantities and prohibitions. Do not drop valid items to fix one field.')
    if any('.category must be one of' in error for error in errors):
        feedback.append('Allowed categories: ' + ', '.join(EXTRACTION_CATEGORIES) +
                        '. Programming languages, frameworks, databases and mandatory stacks require category="constraint". "technology" is invalid; business_rule describes domain policies, not implementation technologies.')
    for error in errors:
        match = re.fullmatch(r'Explicit (required|prohibited) technology constraint missing from analysis: (.+)\.', error)
        if not match:
            continue
        kind, technology = match.groups()
        for unit in source_clause_inventory(source_text):
            detected = detect_constraints(unit['exact_text'])
            if any(technology in values for values in detected[kind].values()):
                feedback.append('TECHNOLOGY CLASSIFICATION CORRECTION: ' + technology +
                                ' is identified by the existing detector in original source clause ' +
                                unit['unit_id'] + ': ' + json.dumps(unit['exact_text'], ensure_ascii=False) +
                                '. Preserve this obligation and its source reference; regenerate with category="constraint", not "business_rule" or "technology". Keep the source modality and all other valid obligations.')
    for diagnostic in anchoring.get('diagnostics', []):
        if diagnostic.get('code') in {'POSSIBLE_MERGED_OBLIGATIONS', 'BROAD_QUOTATION', 'POTENTIALLY_UNCOVERED_SOURCE'}:
            feedback.append('ADVISORY REVIEW: ' + diagnostic['message'] +
                            ' Inspect the cited requirement/source clause. Separate independently testable actions, even with a shared actor; preserve each condition, quantity and modality. Do not split essential alternatives or invent obligations. Regenerate the complete extraction proposal. This advisory is not a blocking validation error.')
    return feedback


def _actor_fidelity_review(candidate):
    """Narrow lexical subject comparison, advisory only; not semantic proof.

    Compare explicit modal subjects only. Missing patterns, aliases and grammatical
    variations remain unverified; no actor is inferred, corrected or rejected.
    """
    diagnostics = []
    pattern = r'^\s*(.+?)\s+(?:can|cannot|must|may|shall)\b'
    for req in candidate.get('requirements', []):
        statement = re.match(pattern, req['statement'], re.I)
        evidence = re.match(pattern, req['source']['quote'], re.I)
        if statement and evidence and statement[1].strip().casefold() != evidence[1].strip().casefold():
            diagnostics.append({'code': 'ACTOR_FIDELITY_REVIEW', 'severity': 'warning',
                                'requirement_id': req['id'],
                                'message': f"{req['id']}: possible actor substitution: statement role {statement[1]!r}, source role {evidence[1]!r}. Review semantic relevance; lexical subject mismatch does not prove an unsupported actor. Preserve the exact source role; no correction was applied."})
    return diagnostics


def _retry_regression_review(previous, current):
    """Report lexical disappearance, not semantic equivalence or completeness."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return []
    current_items = current.get('requirements', [])
    if not isinstance(current_items, list):
        current_items = []
    statements = {item.get('statement') for item in current_items
                  if isinstance(item, dict) and isinstance(item.get('statement'), str)}
    missing = []
    for item in previous.get('requirements', []):
        if not isinstance(item, dict) or not isinstance(item.get('statement'), str):
            continue
        # Ignore category alone so a category-invalid but otherwise valid obligation
        # is retained for review; no category correction is performed here.
        check = deepcopy(item)
        check['category'] = 'functional'
        if _construct_canonical_extraction({'requirements': [check]})['valid'] and item['statement'] not in statements:
            missing.append(deepcopy(item))
    if not missing:
        return []
    return [{'code': 'RETRY_REGRESSION_REVIEW', 'severity': 'warning',
             'requirement_id': None, 'missing_previous_items': missing,
             'message': 'Retry no longer contains previous obligation statements: ' +
                        json.dumps([item['statement'] for item in missing], ensure_ascii=False) +
                        '. Review possible loss or paraphrasing; this replacement is not established to be equivalent. Earlier items remain in attempt history; none were restored automatically.'}]


def _unsupported_statement_review(candidate):
    """Conservative advisory: modal action text has no substantive lexical support.

    Disjoint wording can be a legitimate paraphrase. Shared words do not prove
    entailment. No vocabulary of domains/actions and no blocking policy is used.
    """
    diagnostics = []
    stop = {'a', 'an', 'the', 'and', 'or', 'to', 'for', 'of', 'in', 'on', 'at',
            'with', 'by', 'is', 'are', 'be', 'can', 'must', 'may', 'shall', 'cannot'}
    def tokens(text):
        return {word.casefold() for word in re.findall(r"[^\W_]+", text) if word.casefold() not in stop}
    for req in candidate.get('requirements', []):
        match = re.match(r'^.+?\s+(?:can|cannot|must|may|shall)\s+(.+)$', req['statement'], re.I)
        if not match:
            continue
        action = tokens(match[1])
        evidence = tokens(req['source']['quote'])
        if action and not action.intersection(evidence):
            diagnostics.append({'code': 'UNSUPPORTED_STATEMENT_REVIEW', 'severity': 'warning',
                                'requirement_id': req['id'],
                                'message': f"{req['id']}: action wording {match[1]!r} has no substantive lexical overlap with cited source {req['source']['quote']!r}. Review possible unsupported obligation or example contamination; disjoint wording does not prove hallucination, and lexical overlap would not prove entailment. No statement was changed."})
    return diagnostics


def _evidence_fidelity_review(candidate, source_text):
    """Flag only a large direct-token advantage elsewhere; never replace evidence."""
    stop = {'a', 'an', 'the', 'can', 'cannot', 'must', 'may', 'shall', 'and', 'or',
            'for', 'to', 'of', 'in', 'at', 'with', 'be', 'is', 'are'}
    def terms(text):
        return {w.casefold() for w in re.findall(r"[^\W_]+", text) if w.casefold() not in stop}
    units = source_clause_inventory(source_text)
    diagnostics = []
    for req in candidate.get('requirements', []):
        needed = terms(req['statement'])
        if len(needed) < 3:
            continue
        selected = req['source']
        current = len(needed & terms(selected['quote']))
        alternatives = []
        for unit in units:
            score = len(needed & terms(unit['exact_text']))
            if (not (unit['start'] <= selected['start'] and selected['end'] <= unit['end'])
                    and score >= 3 and score / len(needed) >= 0.8
                    and current / len(needed) <= 0.4 and score-current >= 2):
                alternatives.append({'source_unit_id': unit['unit_id'], 'text': unit['exact_text'], 'matching_terms': score})
        if alternatives:
            diagnostics.append({'code': 'EVIDENCE_FIDELITY_REVIEW', 'severity': 'warning',
                                'requirement_id': req['id'], 'alternatives': alternatives,
                                'message': f"{req['id']}: selected evidence has substantially weaker direct lexical support than source units " +
                                           ', '.join(u['source_unit_id'] for u in alternatives) +
                                           '. Review possible unsupported evidence selection. Lexical similarity does not prove entailment; no source ID or statement was changed.'})
    return diagnostics


def _summarize_optional_diagnostics(warnings, canonical_model, gate_results):
    """Presentation only: aggregate absent optional details; never alter gate verdicts.

    Full messages remain in universal/projection verdicts and attempt history.
    Explicit but incomplete structures keep their individual actionable warnings.
    """
    by_id = {r['id']: r for r in (canonical_model or {}).get('requirements', [])}
    aggregate = set()
    for gate in gate_results:
        for diagnostic in gate.get('diagnostics', []):
            req = by_id.get(diagnostic.get('requirement_id'))
            if req is None:
                continue
            code = diagnostic.get('code')
            absent = ((code == 'MISSING_VERIFICATION' and
                       req.get('attributes', {}).get('verification') is None) or
                      (code == 'INCOMPLETE_OBLIGATION' and req.get('obligation') is None))
            if absent:
                aggregate.add(diagnostic['message'])
    remaining = list(dict.fromkeys(w for w in warnings if w not in aggregate))
    count = len(set(warnings) & aggregate)
    if count:
        remaining.append(f'Optional detail review: {count} missing-verification/obligation notices consolidated. Optional structures were not supplied; do not invent them. Review any user-requested verification or conditions. Full per-requirement diagnostics remain in gate results and attempt history.')
    return remaining


def _canonical_defaults(mode):
    return {
        "requirement_analysis_mode_used": mode,
        "candidate_requirement_extraction": None,
        "requirement_source_inventory": [],
        "requirement_evidence_resolution": {},
        "candidate_requirement_model": None,
        "requirement_model_structured": None,
        "universal_requirement_governance": {},
        "requirement_legacy_projection": {},
        "requirement_analysis_attempts": [],
        "requirement_analysis_failure_phase": None,
    }


@observed_stage
def analyze_requirement(state: AgentState) -> AgentState:
    """Keep canonical approval separate from downstream legacy authorization."""
    mode = state.get("requirement_analysis_mode", "legacy")
    if mode == "legacy":
        return {**_canonical_defaults("legacy"), **_analyze_legacy_requirement(state)}

    update = {**_canonical_defaults(mode), "analysis": "",
              "analysis_structured": {}, "candidate_analysis_structured": {},
              "current_step": "analyze_requirement"}
    logs = state.get("logs", [])
    logs = logs if isinstance(logs, list) else []
    verdict = {"valid": False, "errors": [], "warnings": [],
               "traceability": [], "limitations": []}

    def fail(phase, errors, warnings=None):
        update["requirement_analysis_failure_phase"] = phase
        verdict.update(valid=False, errors=list(errors), warnings=list(warnings or []),
                       failure_phase=phase)

    def finish():
        verdict['warnings'] = _summarize_optional_diagnostics(
            verdict['warnings'], update.get('candidate_requirement_model'),
            [update.get('universal_requirement_governance', {}),
             update.get('requirement_legacy_projection', {})])
        # Keep the established embedded metadata consistent with the final summary.
        for key in ('analysis_structured', 'candidate_analysis_structured'):
            if isinstance(update.get(key), dict) and 'validation' in update[key]:
                update[key]['validation'] = deepcopy(verdict)
        update["requirement_governance"] = deepcopy(verdict)
        update["logs"] = logs + ["✓ Requirement analyzed and locally validated"
                                  if verdict["valid"] else "✗ Requirement analysis failed local governance"]
        return update

    if mode != "canonical_v1":
        fail("configuration", ["requirement_analysis_mode must be legacy or canonical_v1."])
        return finish()
    requirement = state.get("requirement")
    if not isinstance(requirement, str) or not requirement.strip():
        fail("input", ["Original user requirement is empty or not text."])
        return finish()
    try:
        llm = get_llama_model().bind(format="json")
    except Exception as error:
        log_exception(__name__)
        fail("llm_initialization", [f"Failed to initialize Llama model: {error}"])
        return finish()

    update["requirement_source_inventory"] = source_clause_inventory(requirement)
    previous_errors = []
    for number in range(1, MAX_ANALYZER_ATTEMPTS + 1):
        # No candidate, verdict or response from another attempt is authoritative.
        verdict = {"valid": False, "errors": [], "warnings": [],
                   "traceability": [], "limitations": []}
        update.update(analysis="", analysis_structured={}, candidate_analysis_structured={},
                      candidate_requirement_extraction=None, requirement_evidence_resolution={},
                      candidate_requirement_model=None, requirement_model_structured=None,
                      universal_requirement_governance={}, requirement_legacy_projection={})
        attempt = {"attempt": number, "mode": mode, "retry_feedback_supplied": bool(previous_errors),
                   "raw_response": "", "candidate": None, "invocation_completed": False,
                   "response_present": False, "parsed_type": None, "parsed_keys": [],
                   "gates": {key: {"status": "not_run"} for key in
                             ("extraction_schema", "anchoring", "canonical", "legacy_projection", "legacy_schema", "legacy_governance")},
                   "failure_phase": None, "errors": [], "warnings": []}
        phase = "llm_invocation"
        warnings = []
        try:
            feedback = list(previous_errors)
            if update['requirement_analysis_attempts']:
                prior = update['requirement_analysis_attempts'][-1]
                if prior.get('extraction') is not None:
                    feedback.append('PREVIOUS EXTRACTION AND DIAGNOSTICS (evidence for correction, not approved truth): ' +
                                    json.dumps({'extraction': prior['extraction'], 'errors': prior['errors'], 'warnings': prior['warnings']}, ensure_ascii=False))
                    if prior['errors'] and all('.category must be one of' in error for error in prior['errors']):
                        feedback.append('CATEGORY-ONLY CORRECTION: The previous extraction failed solely on category values. Change only invalid categories to allowed values. Retain every item, statement, evidence reference, modality and already valid category exactly. Return the complete proposal; do not substitute example requirements.')
            response = invoke_llm(llm, _build_canonical_prompt(requirement, feedback))
            attempt["invocation_completed"] = True
            text = _extract_response_text(response)
            attempt["raw_response"] = text
            attempt["response_present"] = bool(text.strip())
            update["analysis"] = text
            phase = "json_parsing"
            extraction = _parse_canonical_json(text)
            attempt.update(extraction=deepcopy(extraction), parsed_type="object", parsed_keys=list(extraction))
            update["candidate_requirement_extraction"] = deepcopy(extraction)
            prior = update['requirement_analysis_attempts'][-1].get('extraction') if update['requirement_analysis_attempts'] else None
            retry_review = _retry_regression_review(prior, extraction)
            attempt['retry_review'] = deepcopy(retry_review)
            warnings.extend(diagnostic['message'] for diagnostic in retry_review)
            phase = "extraction_schema"
            constructed = _construct_canonical_extraction(extraction)
            attempt["gates"]["extraction_schema"] = deepcopy(constructed)
            if constructed["valid"] is not True:
                fail(phase, constructed["errors"], warnings)
                attempt.update(failure_phase=phase, errors=deepcopy(verdict["errors"]), warnings=deepcopy(warnings))
                update["requirement_analysis_attempts"].append(deepcopy(attempt))
                previous_errors = _canonical_retry_feedback(verdict["errors"], {}, requirement)
                continue
            phase = "evidence_resolution"
            anchored = anchor_requirement_proposal(constructed["proposal"], requirement)
            update["requirement_evidence_resolution"] = deepcopy(anchored)
            attempt["gates"]["anchoring"] = deepcopy(anchored)
            warnings.extend(anchored["warnings"])
            if anchored["success"] is not True:
                fail(anchored["failure_phase"], anchored["errors"], warnings)
                attempt.update(failure_phase=update["requirement_analysis_failure_phase"],
                               errors=deepcopy(verdict["errors"]), warnings=deepcopy(verdict["warnings"]))
                update["requirement_analysis_attempts"].append(deepcopy(attempt))
                previous_errors = _canonical_retry_feedback(verdict["errors"], update["requirement_evidence_resolution"], requirement)
                continue
            candidate = anchored["canonical_model"]
            attempt["candidate"] = deepcopy(candidate)
            update["candidate_requirement_model"] = deepcopy(candidate)
            review = (_actor_fidelity_review(candidate) + _unsupported_statement_review(candidate)
                      + _evidence_fidelity_review(candidate, requirement))
            attempt["semantic_review"] = deepcopy(review)
            warnings.extend(diagnostic["message"] for diagnostic in review)
            phase = "canonical_governance"
            canonical = govern_universal_requirements(candidate, requirement)
            update["universal_requirement_governance"] = deepcopy(canonical)
            attempt["gates"]["canonical"] = deepcopy(canonical)
            warnings.extend(canonical["warnings"])
            if canonical["structural_valid"] is not True:
                phase = "canonical_schema"
                fail(phase, canonical["errors"], warnings)
            elif canonical["approved"] is not True:
                fail(phase, canonical["errors"], warnings)
            else:
                update["requirement_model_structured"] = deepcopy(candidate)
                phase = "legacy_projection"
                projection = adapt_requirements_to_legacy(candidate, requirement)
                update["requirement_legacy_projection"] = deepcopy(projection)
                attempt["gates"]["legacy_projection"] = deepcopy(projection)
                warnings = list(dict.fromkeys(warnings + projection["warnings"]))
                if projection["success"] is not True:
                    fail(phase, projection["errors"], warnings)
                else:
                    legacy = deepcopy(projection["legacy_analysis"])
                    update["candidate_analysis_structured"] = deepcopy(legacy)
                    phase = "legacy_schema"
                    schema = _validate_original_schema(legacy)
                    attempt["gates"]["legacy_schema"] = deepcopy(schema)
                    if schema["valid"] is not True:
                        fail(phase, schema["errors"], warnings + schema.get("warnings", []))
                    else:
                        phase = "legacy_governance"
                        governed = govern_requirements(requirement, legacy, schema)
                        attempt["gates"]["legacy_governance"] = deepcopy(governed)
                        verdict = deepcopy(governed)
                        verdict["warnings"] = list(dict.fromkeys(warnings + governed.get("warnings", [])))
                        if governed["valid"] is not True:
                            fail(phase, governed["errors"], verdict["warnings"])
                        else:
                            verdict["failure_phase"] = None
                            update["requirement_analysis_failure_phase"] = None
                            legacy["validation"] = deepcopy(verdict)
                            update["analysis_structured"] = deepcopy(legacy)
                            update["candidate_analysis_structured"] = deepcopy(legacy)
        except Exception as error:
            log_exception(__name__)
            # Gate implementation exceptions are not model validation failures.
            failure = phase if phase in ("llm_invocation", "json_parsing") else "internal_processing"
            fail(failure, [f"{phase} failed: {error}"], warnings)
        attempt.update(failure_phase=update["requirement_analysis_failure_phase"],
                       errors=deepcopy(verdict["errors"]), warnings=deepcopy(verdict["warnings"]))
        update["requirement_analysis_attempts"].append(deepcopy(attempt))
        if verdict["valid"] is True or attempt["failure_phase"] == "llm_invocation":
            break
        previous_errors = _canonical_retry_feedback(verdict["errors"], update["requirement_evidence_resolution"], requirement)
    return finish()
