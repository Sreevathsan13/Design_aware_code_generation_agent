"""
Constraint-Governed GoF Design Pattern Reasoner.

The LLM proposes zero to three GoF patterns. Local deterministic
governance decides whether the proposal is acceptable.

This module does not change the accepted architecture, create
project files, generate code, or execute tests.

Public LangGraph interface:
    select_pattern(state: AgentState) -> AgentState

State outputs:
    selected_pattern
    pattern_details
    current_step
    logs

Governance result:
    pattern_details["validation"]
"""
from agent.diagnostics import invoke_llm, log_exception, observed_stage

import json
import re
from typing import Any

from agent.state import AgentState
from agent.model.llama_llm import get_llama_model
from agent.patterns.catalog import DESIGN_PATTERNS, PATTERN_DEFINITIONS
from agent.nodes.pattern_governance import govern_patterns


MAX_SELECTED_PATTERNS = 3
MAX_REJECTED_CANDIDATES = 3
MAX_PATTERN_ATTEMPTS = 3

PATTERN_STRING_FIELDS = (
    "name",
    "application_area",
    "problem",
    "why_it_fits",
    "why_plain_design_is_insufficient",
    "integration",
)

PATTERN_LIST_FIELDS = (
    "evidence",
    "participants",
    "benefits",
    "tradeoffs",
)

PATTERN_FIELDS = PATTERN_STRING_FIELDS + PATTERN_LIST_FIELDS

TOP_LEVEL_FIELDS = (
    "patterns",
    "rejected_candidates",
    "overall_reason",
    "no_pattern_reason",
)


# ------------------------------------------------------------
# RESPONSE HANDLING
# ------------------------------------------------------------

def _extract_response_text(response: Any) -> str:
    content = getattr(response, "content", response)

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):
                value = item.get("text")

                if isinstance(value, str):
                    parts.append(value)

        return "\n".join(parts)

    return str(content)


def _extract_json(response_text: str) -> dict:
    if not isinstance(response_text, str):
        raise ValueError("Model response is not text.")

    text = response_text.strip()

    if not text:
        raise ValueError("Model returned an empty response.")

    try:
        result = json.loads(text)

        if isinstance(result, dict):
            return result

    except json.JSONDecodeError:
        pass

    fenced = re.search(
        r"```(?:json)?\s*(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if fenced:
        try:
            result = json.loads(fenced.group(1).strip())

            if isinstance(result, dict):
                return result

        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()

    for index, character in enumerate(text):
        if character != "{":
            continue

        try:
            result, _ = decoder.raw_decode(text[index:])

            if isinstance(result, dict):
                return result

        except json.JSONDecodeError:
            continue

    raise ValueError("No valid JSON object found in model response.")


# ------------------------------------------------------------
# CATALOG
# ------------------------------------------------------------

def _canonical_pattern_name(name: Any) -> str | None:
    if not isinstance(name, str):
        return None

    candidate = name.strip().casefold()

    for pattern in DESIGN_PATTERNS:
        if pattern.casefold() == candidate:
            return pattern

    return None


def _build_pattern_catalog() -> str:
    return "\n".join(
        f"- {name}: {PATTERN_DEFINITIONS.get(name, '')}"
        for name in DESIGN_PATTERNS
    )


# ------------------------------------------------------------
# NORMALIZATION
# ------------------------------------------------------------

def _clean_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []

    return [
        item.strip()
        for item in value
        if isinstance(item, str) and item.strip()
    ]


def _empty_pattern_decision() -> dict:
    return {
        "patterns": [],
        "rejected_candidates": [],
        "overall_reason": "",
        "no_pattern_reason": "",
    }


def _normalize_pattern_result(parsed: dict) -> dict:
    """
    Normalize types without inventing missing information.

    Original-response validation is performed separately,
    so normalization cannot hide omitted fields.
    """
    result = _empty_pattern_decision()

    if not isinstance(parsed, dict):
        return result

    for field in ("overall_reason", "no_pattern_reason"):
        value = parsed.get(field)

        if isinstance(value, str):
            result[field] = value.strip()

    rejected = parsed.get("rejected_candidates", [])

    if isinstance(rejected, list):
        for item in rejected:
            if not isinstance(item, dict):
                continue

            raw_name = item.get("name", "")
            canonical = _canonical_pattern_name(raw_name)
            reason = item.get("reason", "")

            result["rejected_candidates"].append({
                "name": canonical or (
                    raw_name.strip()
                    if isinstance(raw_name, str)
                    else ""
                ),
                "reason": (
                    reason.strip()
                    if isinstance(reason, str)
                    else ""
                ),
            })

    selected = parsed.get("patterns", [])

    if not isinstance(selected, list):
        return result

    for item in selected:
        if not isinstance(item, dict):
            continue

        raw_name = item.get("name", "")
        canonical = _canonical_pattern_name(raw_name)

        pattern = {}

        for field in PATTERN_STRING_FIELDS:
            value = item.get(field, "")

            pattern[field] = (
                value.strip()
                if isinstance(value, str)
                else ""
            )

        pattern["name"] = canonical or pattern["name"]

        for field in ("evidence", "benefits", "tradeoffs"):
            pattern[field] = _clean_string_list(
                item.get(field)
            )

        participants = []

        raw_participants = item.get("participants", [])

        if isinstance(raw_participants, list):
            for participant in raw_participants:
                if not isinstance(participant, dict):
                    continue

                normalized_participant = {}

                for field in (
                    "gof_role",
                    "application_participant",
                    "responsibility",
                ):
                    value = participant.get(field)

                    normalized_participant[field] = (
                        value.strip()
                        if isinstance(value, str)
                        else ""
                    )

                participants.append(normalized_participant)

        pattern["participants"] = participants

        result["patterns"].append(pattern)

    return result


# ------------------------------------------------------------
# ORIGINAL RESPONSE VALIDATION
# ------------------------------------------------------------

def _validate_original_schema(parsed: dict) -> dict:
    errors = []

    if not isinstance(parsed, dict):
        return {
            "valid": False,
            "errors": ["Pattern decision must be a JSON object."],
            "warnings": [],
        }

    for field in TOP_LEVEL_FIELDS:
        if field not in parsed:
            errors.append(
                f"Original response omitted '{field}'."
            )

    patterns = parsed.get("patterns")

    if not isinstance(patterns, list):
        errors.append("'patterns' must be a list.")
        patterns = []

    rejected = parsed.get("rejected_candidates")

    if not isinstance(rejected, list):
        errors.append("'rejected_candidates' must be a list.")
        rejected = []

    if len(patterns) > MAX_SELECTED_PATTERNS:
        errors.append(
            f"At most {MAX_SELECTED_PATTERNS} patterns are allowed."
        )

    if len(rejected) > MAX_REJECTED_CANDIDATES:
        errors.append(
            f"At most {MAX_REJECTED_CANDIDATES} rejected "
            "candidates are allowed."
        )

    for field in ("overall_reason", "no_pattern_reason"):
        if not isinstance(parsed.get(field), str):
            errors.append(f"'{field}' must be a string.")

    for index, pattern in enumerate(patterns):
        path = f"patterns[{index}]"

        if not isinstance(pattern, dict):
            errors.append(f"{path} must be an object.")
            continue

        for field in PATTERN_FIELDS:
            if field not in pattern:
                errors.append(f"{path} omitted '{field}'.")

        for field in PATTERN_STRING_FIELDS:
            value = pattern.get(field)

            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"{path}.{field} must be a non-empty string."
                )

        for field in PATTERN_LIST_FIELDS:
            if not isinstance(pattern.get(field), list):
                errors.append(f"{path}.{field} must be a list.")

        for field in ("evidence", "benefits", "tradeoffs"):
            values = pattern.get(field)

            if isinstance(values, list):
                for item_index, value in enumerate(values):
                    if (
                        not isinstance(value, str)
                        or not value.strip()
                    ):
                        errors.append(
                            f"{path}.{field}[{item_index}] "
                            "must be a non-empty string."
                        )

        participants = pattern.get("participants", [])

        if isinstance(participants, list):
            for participant_index, participant in enumerate(
                participants
            ):
                participant_path = (
                    f"{path}.participants[{participant_index}]"
                )

                if not isinstance(participant, dict):
                    errors.append(
                        f"{participant_path} must be an object."
                    )
                    continue

                for field in (
                    "gof_role",
                    "application_participant",
                    "responsibility",
                ):
                    value = participant.get(field)

                    if (
                        not isinstance(value, str)
                        or not value.strip()
                    ):
                        errors.append(
                            f"{participant_path}.{field} "
                            "must be a non-empty string."
                        )

    for index, item in enumerate(rejected):
        path = f"rejected_candidates[{index}]"

        if not isinstance(item, dict):
            errors.append(f"{path} must be an object.")
            continue

        for field in ("name", "reason"):
            value = item.get(field)

            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"{path}.{field} must be a non-empty string."
                )

    return {
        "valid": not errors,
        "errors": list(dict.fromkeys(errors)),
        "warnings": [],
    }


# ------------------------------------------------------------
# STRUCTURAL VALIDATION
# ------------------------------------------------------------

def _validate_pattern_result(details: dict) -> dict:
    errors = []

    if not isinstance(details, dict):
        return {
            "valid": False,
            "errors": ["Pattern details must be an object."],
            "warnings": [],
        }

    patterns = details.get("patterns", [])

    if not isinstance(patterns, list):
        patterns = []
        errors.append("patterns must be a list.")

    if len(patterns) > MAX_SELECTED_PATTERNS:
        errors.append("Too many patterns selected.")

    seen = set()

    for index, pattern in enumerate(patterns):
        path = f"patterns[{index}]"

        if not isinstance(pattern, dict):
            errors.append(f"{path} must be an object.")
            continue

        name = _canonical_pattern_name(
            pattern.get("name")
        )

        if name is None:
            errors.append(
                f"{path}.name is not in the GoF catalog."
            )

        elif name in seen:
            errors.append(
                f"Duplicate selected pattern: {name}."
            )

        else:
            seen.add(name)

        for field in PATTERN_STRING_FIELDS:
            value = pattern.get(field)

            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"{path}.{field} must be non-empty."
                )

        for field in (
            "evidence",
            "benefits",
            "tradeoffs",
            "participants",
        ):
            value = pattern.get(field)

            if not isinstance(value, list) or not value:
                errors.append(
                    f"{path}.{field} must be a non-empty list."
                )

    overall_reason = details.get("overall_reason")

    if (
        not isinstance(overall_reason, str)
        or not overall_reason.strip()
    ):
        errors.append(
            "overall_reason must be a non-empty string."
        )

    if not patterns:
        reason = details.get("no_pattern_reason")

        if not isinstance(reason, str) or not reason.strip():
            errors.append(
                "Zero-pattern decisions require a "
                "non-empty no_pattern_reason."
            )

    elif details.get("no_pattern_reason", ""):
        errors.append(
            "no_pattern_reason must be empty when "
            "patterns are selected."
        )

    return {
        "valid": not errors,
        "errors": list(dict.fromkeys(errors)),
        "warnings": [],
    }


# ------------------------------------------------------------
# PROMPT CONSTRUCTION
# ------------------------------------------------------------

def _build_prompt(
    requirement: str,
    analysis: dict,
    architecture: dict,
    pattern_catalog: str,
    repair_errors=None,
    previous_decision=None,
) -> str:
    """
    Build a requirement-grounded prompt without example
    values that could be copied as fabricated evidence.
    """
    # Validation audits are retained in state, not repeated as design input.
    analysis = {key: value for key, value in analysis.items() if key != "validation"}
    architecture = {key: value for key, value in architecture.items() if key != "validation"}

    repair_errors = repair_errors or []

    functional_requirements = analysis.get(
        "functional_reqs", []
    )

    business_rules = analysis.get(
        "business_rules", []
    )

    constraints = analysis.get(
        "constraints", []
    )

    components = architecture.get(
        "components", []
    )

    component_names = [
        item.get("name")
        for item in components
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
    ]

    repair_section = ""

    if repair_errors:
        repair_section = f"""
PREVIOUS PROPOSAL WAS REJECTED

Governance errors:
{json.dumps(repair_errors, indent=2, ensure_ascii=False)}

Previous proposal:
{json.dumps(previous_decision, indent=2, ensure_ascii=False)}

Correct the actual errors.

Important:
- Do not merely rephrase generic statements.
- Do not fabricate requirement evidence.
- Do not rename architecture components to hide mismatches.
- Do not automatically replace rejected patterns with new ones.
- Reconsider whether each selected pattern is necessary.
- You may remove all patterns when the requirement does not
  justify their complexity.
- Return a completely new JSON decision.
"""

    return f"""
You are a constraint-governed GoF Design Pattern Reasoner.

Your task is to decide whether the software requirements
justify using zero, one, two, or three Gang of Four patterns.

You must produce a truthful, application-specific decision.

You are NOT rewarded for selecting patterns.
A zero-pattern decision is a successful design decision
when ordinary Python modules and classes are sufficient.

============================================================
ORIGINAL USER REQUIREMENT — HIGHEST AUTHORITY
============================================================

{requirement}

============================================================
ACCEPTED REQUIREMENT ANALYSIS
============================================================

{json.dumps(analysis, indent=2, ensure_ascii=False)}

============================================================
EXPLICIT FUNCTIONAL REQUIREMENTS
============================================================

{json.dumps(functional_requirements, indent=2, ensure_ascii=False)}

============================================================
BUSINESS RULES
============================================================

{json.dumps(business_rules, indent=2, ensure_ascii=False)}

============================================================
CONSTRAINTS
============================================================

{json.dumps(constraints, indent=2, ensure_ascii=False)}

============================================================
ACCEPTED ARCHITECTURE
============================================================

{json.dumps(architecture, indent=2, ensure_ascii=False)}

Existing architectural component names:

{json.dumps(component_names, indent=2, ensure_ascii=False)}

These components are the accepted conceptual architecture.
Do not redesign or silently replace them.

============================================================
AVAILABLE GOF PATTERNS
============================================================

{pattern_catalog}

Only use exact pattern names from this catalog.

============================================================
PATTERN SELECTION POLICY
============================================================

Select a pattern ONLY if all of these are true:

1. The requirement creates a concrete design problem.
2. The problem genuinely benefits from that GoF pattern.
3. Ordinary functions, modules, classes, or direct calls
   would be meaningfully less suitable.
4. The improvement outweighs the abstraction cost.
5. The pattern fits the accepted architecture.
6. The pattern does not require invented functionality.
7. The pattern does not require unjustified components.
8. The pattern can be explained using actual requirements.

Select at most {MAX_SELECTED_PATTERNS} patterns.

Zero patterns is fully valid.

Do not select a pattern merely because its name sounds
related to the application's domain.

Examples of invalid reasoning:
- Selecting Command just because users perform actions.
- Selecting Observer just because the system stores changes.
- Selecting State just because an entity has a status.
- Selecting Factory Method just because objects are created.
- Selecting Singleton just because a service is shared.
- Selecting Strategy without interchangeable algorithms.
- Selecting Adapter without incompatible interfaces.
- Selecting Facade merely because several modules exist.

These examples are prohibitions, not suggestions.

============================================================
CONCRETE DESIGN PROBLEM CHECK

Do not reuse generic data-processing justifications across applications.
Name the actual domain operation, variation/event/concern, architectural owner,
and concrete requirement evidence for EACH selected pattern. Explain why direct
functions/classes are insufficient for that same operation, not for hypothetical
future extensibility. Ground both problem and why_plain_design_is_insufficient
in the input; evidence alone cannot excuse a generic problem statement.

For Strategy, identify the required interchangeable algorithms/policies and
selection point. For Observer, identify the required event, publisher and actual
subscribers. For Decorator, identify the required independently composable
behaviors and wrapping boundary. These are suitability questions, not domain
rules or instructions to select these patterns. If the inputs do not establish
the design pressure, reject the candidate. Zero patterns remains valid.

REQUIREMENT EVIDENCE RULES
============================================================

Every selected pattern MUST include at least one specific
piece of evidence from the original requirement.

For each evidence entry:

- Quote a relevant requirement sentence or clause.
- Preserve its actual meaning.
- Do not invent new features or business rules.
- Explain the design consequence elsewhere in the decision.

Prefer exact quotations from the original requirement.

Evidence must NOT be:
- A description of the pattern itself.
- A generic maintainability claim.
- A statement about the GoF catalog.
- An invented feature.
- A vague assertion that evidence exists.

If you cannot identify concrete requirement evidence,
DO NOT select that pattern.

============================================================
ARCHITECTURE PRESERVATION
============================================================

The accepted architecture is fixed for this stage.

You may explain how a justified pattern operates inside
existing architectural responsibilities.

You may NOT:
- Add a new architectural layer.
- Change the primary architecture style.
- Introduce an unsupported external service.
- Select a database or framework.
- Add product features.
- Invent a notification subsystem.
- Invent request queues or command histories.
- Invent plugin mechanisms.
- Invent event subscribers.

A selected pattern's application participants must map
to meaningful accepted architecture components or
abstractions directly justified by the requirement.

Prefer the exact names of accepted architecture components.

GoF roles must be correctly distinguished from the
application-specific participants fulfilling those roles.

============================================================
PLAIN DESIGN COMPARISON
============================================================

For each selected pattern, explain:

- What concrete problem exists.
- How the pattern solves it.
- What would be implemented without the pattern.
- Why that simpler implementation would be inadequate.
- What additional complexity the pattern introduces.

If a simpler implementation satisfies the requirement
without a meaningful disadvantage, reject the pattern.

============================================================
MULTIPLE PATTERNS
============================================================

Do not select multiple patterns to solve the same problem.

Every additional pattern must address a separate,
requirement-supported design problem.

============================================================
ZERO-PATTERN DECISION
============================================================

When ordinary modular design is sufficient:

- Set patterns to an empty array.
- Explain why no GoF pattern is required.
- Explain how the accepted architecture can satisfy
  the requested behavior without extra abstractions.
- Provide a non-empty overall_reason.
- Keep rejected_candidates to at most
  {MAX_REJECTED_CANDIDATES} meaningful candidates.

A zero-pattern decision must be an actual architectural
judgment, not a fallback to bypass governance.

============================================================
REQUIRED OUTPUT CONTRACT
============================================================

Return one valid JSON object.

The object must contain exactly these top-level fields:

patterns
rejected_candidates
overall_reason
no_pattern_reason

Field requirements:

patterns:
    JSON array containing 0 to {MAX_SELECTED_PATTERNS} objects.

Each selected pattern object must contain:

name:
    Exact catalog name, string.

application_area:
    Concrete application-specific responsibility, string.

problem:
    Concrete requirement-derived design problem, string.

evidence:
    Non-empty array of strings quoting actual requirement
    sentences or clauses.

why_it_fits:
    Specific explanation of how the GoF mechanism solves
    the identified problem, string.

why_plain_design_is_insufficient:
    Specific comparison against ordinary modular design,
    string.

participants:
    Non-empty array of objects, each containing:
        gof_role: non-empty string
        application_participant: non-empty string
        responsibility: non-empty string

integration:
    Explanation of how the pattern fits into the accepted
    architecture without changing it, string.

benefits:
    Non-empty array of application-specific strings.

tradeoffs:
    Non-empty array of application-specific strings.

rejected_candidates:
    Array of 0 to {MAX_REJECTED_CANDIDATES} objects.
    Each object must contain:
        name: exact GoF catalog name, string
        reason: specific rejection explanation, string

overall_reason:
    Non-empty string explaining the complete decision.

no_pattern_reason:
    Empty string when patterns are selected.
    Non-empty explanatory string when patterns is empty.

Do not use generic filler text for any field.

============================================================
FINAL INTERNAL CHECK
============================================================

Before responding, verify:

- All selected patterns are in the catalog.
- Every selected pattern is necessary.
- Every evidence item is grounded in the requirement.
- No evidence is fabricated.
- No architecture components are silently replaced.
- All participants have meaningful responsibilities.
- Plain modular design was genuinely considered.
- All benefits and costs are application-specific.
- A zero-pattern decision was genuinely considered.
- The JSON is complete and syntactically valid.

============================================================
OUTPUT FORMAT
============================================================

Return only one JSON object.

No Markdown.
No code fences.
No introductory text.
No trailing explanation.

{repair_section}
""".strip()


# ------------------------------------------------------------
# VERDICTS
# ------------------------------------------------------------

def _invalid_verdict(message: str) -> dict:
    return {
        "valid": False,
        "errors": [message],
        "warnings": [],
        "selected_patterns": [],
        "selected_pattern_count": 0,
        "no_pattern_selected": False,
        "grounding_audit": [],
        "participant_audit": [],
        "limitations": [],
    }


def _blocked_result(logs: list, reason: str) -> AgentState:
    details = _empty_pattern_decision()
    details["validation"] = _invalid_verdict(reason)

    return {
        "selected_pattern": (
            "Pattern reasoning blocked.\n\n"
            f"Reason: {reason}"
        ),
        "pattern_details": details,
        "current_step": "select_pattern",
        "logs": logs + [
            f"✗ Pattern reasoning blocked: {reason}"
        ],
    }


def _build_selected_pattern_summary(details: dict) -> str:
    patterns = details.get("patterns", [])

    if not patterns:
        return (
            "No GoF design pattern selected.\n\n"
            f"Reason: {details.get('no_pattern_reason', '')}"
        )

    sections = []

    for pattern in patterns:
        evidence = "\n".join(
            f"- {item}"
            for item in pattern.get("evidence", [])
        )

        participants = "\n".join(
            (
                f"- {item.get('gof_role', '')}: "
                f"{item.get('application_participant', '')} "
                f"— {item.get('responsibility', '')}"
            )
            for item in pattern.get("participants", [])
            if isinstance(item, dict)
        )

        sections.append(
            f"Pattern: {pattern.get('name', '')}\n"
            f"Application Area: "
            f"{pattern.get('application_area', '')}\n"
            f"Problem: {pattern.get('problem', '')}\n"
            f"Evidence:\n{evidence}\n"
            f"Why It Fits: "
            f"{pattern.get('why_it_fits', '')}\n"
            f"Why Plain Design Is Insufficient: "
            f"{pattern.get('why_plain_design_is_insufficient', '')}\n"
            f"Participants:\n{participants}\n"
            f"Integration: {pattern.get('integration', '')}"
        )

    return "\n\n".join(sections)


# ------------------------------------------------------------
# LANGGRAPH NODE
# ------------------------------------------------------------

@observed_stage
def select_pattern(state: AgentState) -> AgentState:
    """
    Generate, validate, and govern a GoF pattern decision.

    Rejected proposals are retried with concrete governance
    feedback. Only local governance can approve a decision.
    """
    raw_requirement = state.get("requirement", "")

    requirement = (
        raw_requirement.strip()
        if isinstance(raw_requirement, str)
        else ""
    )

    analysis = state.get("analysis_structured", {})
    architecture = state.get("architecture_structured", {})
    requirement_governance = state.get(
        "requirement_governance", {}
    )

    logs = state.get("logs", [])

    if not isinstance(logs, list):
        logs = []

    # Upstream governance gates

    if not requirement:
        return _blocked_result(
            logs,
            "Original user requirement is empty.",
        )

    if (
        not isinstance(requirement_governance, dict)
        or requirement_governance.get("valid") is not True
    ):
        return _blocked_result(
            logs,
            "Requirement governance has not passed.",
        )

    if not isinstance(analysis, dict) or not analysis:
        return _blocked_result(
            logs,
            "Accepted requirement analysis is missing.",
        )

    if not isinstance(architecture, dict) or not architecture:
        return _blocked_result(
            logs,
            "Accepted architecture is missing.",
        )

    architecture_validation = architecture.get(
        "validation", {}
    )

    if (
        not isinstance(architecture_validation, dict)
        or architecture_validation.get("valid") is not True
    ):
        return _blocked_result(
            logs,
            "Architecture governance has not passed.",
        )

    # Model initialization

    try:
        llm = get_llama_model()

    except Exception as error:
        log_exception(__name__)
        return _blocked_result(
            logs,
            f"Unable to initialize Llama: {error}",
        )

    catalog = _build_pattern_catalog()

    final_details = _empty_pattern_decision()
    final_validation = _invalid_verdict(
        "No pattern decision has been evaluated."
    )

    previous_decision = None
    invocation_error = None
    attempts_used = 0

    for attempt in range(1, MAX_PATTERN_ATTEMPTS + 1):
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
            pattern_catalog=catalog,
            repair_errors=repair_errors,
            previous_decision=previous_decision,
        )


        # LLM proposal

        try:
            response = invoke_llm(llm, prompt)
            response_text = _extract_response_text(response)

        except Exception as error:
            log_exception(__name__)
            invocation_error = str(error)

            final_validation = _invalid_verdict(
                f"Llama pattern invocation failed: {error}"
            )

            break

        # JSON parsing

        try:
            parsed = _extract_json(response_text)

        except Exception as error:
            log_exception(__name__)
            final_validation = _invalid_verdict(
                f"Pattern JSON parsing failed: {error}"
            )

            previous_decision = {
                "raw_response": response_text[:12000]
            }

            continue

        previous_decision = parsed

        # Validate the original response before normalization

        original_validation = _validate_original_schema(
            parsed
        )

        candidate = _normalize_pattern_result(parsed)

        structural_validation = _validate_pattern_result(
            candidate
        )

        errors = (
            original_validation.get("errors", [])
            + structural_validation.get("errors", [])
        )

        warnings = (
            original_validation.get("warnings", [])
            + structural_validation.get("warnings", [])
        )

        schema_validation = {
            "valid": (
                original_validation.get("valid") is True
                and structural_validation.get("valid") is True
            ),
            "errors": list(dict.fromkeys(errors)),
            "warnings": list(dict.fromkeys(warnings)),
        }

        # Deterministic governance is the final authority

        try:
            governance = govern_patterns(
                requirement=requirement,
                analysis=analysis,
                architecture=architecture,
                pattern_details=candidate,
                schema_validation=schema_validation,
            )

            if not isinstance(governance, dict):
                governance = _invalid_verdict(
                    "Pattern governance returned an invalid verdict."
                )

        except Exception as error:
            log_exception(__name__)
            governance = _invalid_verdict(
                f"Local pattern governance failed: {error}"
            )

        final_details = candidate
        final_validation = governance


        if governance.get("valid") is True:
            break


    final_details["validation"] = final_validation

    is_valid = final_validation.get("valid") is True

    if is_valid:
        selected_pattern = _build_selected_pattern_summary(
            final_details
        )

        count = len(final_details.get("patterns", []))

        log_message = (
            "✓ Pattern decision locally governed "
            f"({count} selected, {attempts_used} attempt(s))"
        )

    else:
        errors = final_validation.get("errors", [])

        selected_pattern = (
            "Pattern decision rejected by local governance.\n\n"
            + "\n".join(
                f"- {error}"
                for error in errors
            )
        )

        if invocation_error:
            log_message = (
                "✗ Pattern reasoning LLM invocation failed"
            )
        else:
            log_message = (
                "✗ Pattern decision failed local governance "
                f"after {attempts_used} attempt(s)"
            )


    return {
        "selected_pattern": selected_pattern,
        "pattern_details": final_details,
        "current_step": "select_pattern",
        "logs": logs + [log_message],
    }