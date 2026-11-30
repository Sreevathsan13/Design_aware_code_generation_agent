"""Pure exact evidence anchoring and advisory source coverage for E1.

Coverage describes source positions, not semantic entailment or completeness.
No text normalization, offset repair, or inferred obligations are performed.
"""
from copy import deepcopy
import re


def source_clause_inventory(source_text):
    """Conservative candidate boundaries; punctuation heuristics are not a parser."""
    if not isinstance(source_text, str):
        return []
    units = []
    start = 0
    boundaries = [m.end() for m in re.finditer(r'[;\n]|[.!?](?=\s|$)', source_text)]
    for end in dict.fromkeys([*boundaries, len(source_text)]):
        if source_text[start:end].strip():
            content_start = start
            content_end = end
            while content_start < content_end and source_text[content_start].isspace():
                content_start += 1
            while content_end > content_start and source_text[content_end-1].isspace():
                content_end -= 1
            units.append({'unit_id': f'S{len(units)+1}', 'start': content_start, 'end': content_end,
                          'exact_text': source_text[content_start:content_end], 'segmentation_reason': 'candidate punctuation/line boundary'})
        start = end
    return units


def resolve_quote(quote, source_text, source_unit_id=None):
    """Enumerate overlapping exact occurrences; never select an ambiguous first hit."""
    matches = []
    if not isinstance(quote, str) or not quote.strip():
        return {'success': False, 'code': 'INVALID_EVIDENCE_QUOTE', 'matches': []}
    offset = source_text.find(quote)
    while offset >= 0:
        matches.append({'start': offset, 'end': offset+len(quote), 'quote': quote})
        offset = source_text.find(quote, offset+1)
    if source_unit_id is not None:
        unit = next((u for u in source_clause_inventory(source_text) if u['unit_id'] == source_unit_id), None)
        if unit is None:
            return {'success': False, 'code': 'INVALID_SOURCE_UNIT_REFERENCE', 'matches': matches}
        matches = [m for m in matches if unit['start'] <= m['start'] and m['end'] <= unit['end']]
        if not matches:
            return {'success': False, 'code': 'INVALID_SOURCE_UNIT_REFERENCE', 'matches': []}
    if len(matches) != 1:
        return {'success': False, 'code': 'EVIDENCE_NOT_FOUND' if not matches else 'EVIDENCE_AMBIGUOUS', 'matches': matches}
    return {'success': True, 'code': 'EVIDENCE_RESOLVED', 'matches': matches, 'source': matches[0]}


def anchor_requirement_proposal(proposal, source_text):
    """Validate extraction-only evidence, construct spans, retain all other fields.

    Canonical field validation remains the unchanged universal governance's job.
    A partial canonical artifact is never returned on extraction/anchoring error.
    """
    diagnostics = []
    inventory = source_clause_inventory(source_text)

    def emit(code, severity, message, rid=None, **extra):
        diagnostics.append(dict(code=code, severity=severity, message=message,
                                requirement_id=rid, **extra))

    def result(candidate=None):
        errors = [d['message'] for d in diagnostics if d['severity'] == 'error']
        return {'success': not errors, 'canonical_model': candidate if not errors else None,
                'failure_phase': ('extraction_schema' if any(d['code'] == 'EXTRACTION_SCHEMA' for d in diagnostics) else 'evidence_resolution') if errors else None,
                'inventory': inventory, 'diagnostics': diagnostics, 'errors': errors,
                'warnings': [d['message'] for d in diagnostics if d['severity'] == 'warning']}

    if (not isinstance(source_text, str) or not source_text.strip()
            or not isinstance(proposal, dict)
            or not isinstance(proposal.get('requirements'), list) or not proposal['requirements']):
        emit('EXTRACTION_SCHEMA', 'error', 'Extraction requires original source text and a nonempty requirements array.')
        return result()
    candidate = deepcopy(proposal)
    spans = []
    for index, req in enumerate(candidate['requirements']):
        path = f'requirements[{index}]'
        if not isinstance(req, dict):
            emit('EXTRACTION_SCHEMA', 'error', f'{path} must be an object.')
            continue
        rid = req.get('id') if isinstance(req.get('id'), str) else None
        evidence = req.get('evidence')
        if ('source' in req or not isinstance(evidence, dict)
                or not evidence or set(evidence) - {'quote', 'source_unit_id'}
                or any(not isinstance(value, str) or not value.strip() for value in evidence.values())):
            emit('EXTRACTION_SCHEMA', 'error', f'{path}: use evidence.source_unit_id or evidence.quote only; model-generated source offsets are forbidden.', rid)
            continue
        if 'source_unit_id' in evidence:
            matches = [unit for unit in inventory if unit['unit_id'] == evidence['source_unit_id']]
            if len(matches) != 1:
                resolved = {'success': False, 'code': 'INVALID_SOURCE_UNIT_REFERENCE', 'matches': matches}
            elif 'quote' in evidence and evidence['quote'] != matches[0]['exact_text']:
                resolved = {'success': False, 'code': 'CONFLICTING_SOURCE_EVIDENCE', 'matches': matches}
            else:
                unit = matches[0]
                resolved = {'success': True, 'source': {'start': unit['start'], 'end': unit['end'], 'quote': unit['exact_text']}}
        else:
            resolved = resolve_quote(evidence['quote'], source_text)
        if not resolved['success']:
            emit(resolved['code'], 'error', f'{path}.evidence: {resolved["code"]}; evidence={evidence!r}; candidates={resolved["matches"]!r}', rid)
            continue
        req.pop('evidence')
        req['source'] = deepcopy(resolved['source'])
        spans.append(req['source'])
        emit('EVIDENCE_RESOLVED', 'info', f'{path}: exact source resolved.', rid, source=deepcopy(req['source']))
        covered = [u for u in inventory if req['source']['start'] < u['end'] and req['source']['end'] > u['start']]
        if len(covered) > 1:
            emit('BROAD_QUOTATION', 'warning', f'{rid}: evidence overlaps multiple candidate clauses; review atomicity and relevance.', rid)
        statement = req.get('statement')
        if isinstance(statement, str) and re.search(r'\b(?:and|or)\b|[;\n]', statement, re.I):
            emit('POSSIBLE_MERGED_OBLIGATIONS', 'warning', f'{rid}: coordination may combine obligations; review applicability without splitting essential meaning.', rid)
    for unit in inventory:
        relevant = [span for span in spans if span['start'] < unit['end'] and span['end'] > unit['start']]
        if not relevant:
            emit('POTENTIALLY_UNCOVERED_SOURCE', 'warning', f'{unit["unit_id"]}: no resolved quotation overlaps {unit["exact_text"]!r}; review source coverage.', source_unit_id=unit['unit_id'])
    emit('DECOMPOSITION_REVIEW', 'warning', 'Source overlap does not prove obligation coverage, atomic decomposition or semantic completeness. Review conditions, quantities, prohibitions, modalities and coordinated actions independently.')
    return result(candidate)
