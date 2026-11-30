"""Concise backend diagnostics. Artifacts remain in state for the UI.

Only the ``agent`` logger owns a handler; root/application handlers are untouched.
No prompts, responses, source, subprocess output or traceback locals are logged.
"""
import contextvars
import functools
import logging
import os
import re
import sys
import time
import traceback
import threading

_configuration_lock = threading.RLock()

_stage = contextvars.ContextVar('diagnostic_stage', default='BACKEND')
_attempt = contextvars.ContextVar('llm_attempt', default=0)
_private = contextvars.ContextVar('private_artifacts', default=())
_verdicts = contextvars.ContextVar('logged_verdicts', default=())
_reasons = contextvars.ContextVar('logged_reasons', default=frozenset())


def protect(value):
    strings = []
    def walk(item):
        if isinstance(item, str):
            strings.extend(line.strip() for line in item.splitlines() if len(line.strip()) >= 12)
        elif isinstance(item, dict):
            for child in item.values():
                walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child)
    walk(value)
    _private.set(tuple(dict.fromkeys((*_private.get(), *strings))))


def safe_text(value):
    text = str(value)
    for secret in sorted(_private.get(), key=len, reverse=True):
        text = text.replace(secret, '[artifact omitted]')
    text = re.sub(r'\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b', '[JWT redacted]', text)
    text = re.sub(r'(?i)(bearer\s+|(?:password|secret|api[_-]?key|token)\s*[:=]\s*)[^\s,;]+', r'\1[redacted]', text)
    text = re.sub(r'(?i)(--(?:password|secret|token|api-key)\s+)[^\s]+', r'\1[redacted]', text)
    text = re.sub(r'(?i)(://[^:/\s]+:)[^@\s]+@', r'\1[redacted]@', text)
    text = re.sub(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}', '[email redacted]', text)
    return ' '.join(text.split())[:400]


class DiagnosticFormatter(logging.Formatter):
    def format(self, record):
        # Work on a copy so other handlers do not receive mutated records.
        import copy
        item = copy.copy(record)
        item.msg, item.args = safe_text(item.getMessage()), ()
        return super().format(item)


def get_logger(stage):
    parent = logging.getLogger('agent')
    with _configuration_lock:
        if not any(getattr(h, '_agent_diagnostics', False) for h in parent.handlers):
            handler = logging.StreamHandler(sys.stderr)
            handler._agent_diagnostics = True
            handler.setFormatter(DiagnosticFormatter('%(asctime)s | %(levelname)-7s | %(name)s | %(message)s', '%H:%M:%S'))
            parent.addHandler(handler)
    parent.setLevel(logging.DEBUG if os.getenv('AGENT_LOG_LEVEL', 'INFO').upper() == 'DEBUG' else logging.INFO)
    parent.propagate = False
    return logging.getLogger('agent.' + stage.upper())


def log_exception(stage):
    """Preserve traceback frames and exception types, without locals or payloads."""
    exc = sys.exc_info()[1]
    if exc is None:
        return
    logger = get_logger(stage)
    # Walk the cause/context chain. Do not format SyntaxError source payloads.
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        logger.error('Exception %s: %s', type(exc).__name__, safe_text(exc))
        for frame in traceback.extract_tb(exc.__traceback__):
            logger.error('Traceback: %s:%s in %s', frame.filename, frame.lineno, frame.name)
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)


def log_verdict(stage, verdict):
    if not isinstance(verdict, dict):
        get_logger(stage).error('FAIL | non-object governance result')
        return
    if _stage.get() != 'BACKEND':
        _verdicts.set((*_verdicts.get(), id(verdict)))
    errors = verdict.get('errors', [])
    warnings = verdict.get('warnings', [])
    errors = errors if isinstance(errors, list) else []
    warnings = warnings if isinstance(warnings, list) else []
    passed = verdict.get('valid') is True
    logger = get_logger(stage)
    logger.log(logging.INFO if passed else logging.WARNING,
               '%s | errors=%d | warnings=%d', 'PASS' if passed else 'FAIL', len(errors), len(warnings))
    if 'selected_pattern_count' in verdict:
        logger.info('selected_patterns=%s', verdict['selected_pattern_count'])
    if 'changed_files' in verdict:
        logger.info('Changed_files=%d | requires_retest=%s', len(verdict['changed_files']), verdict.get('requires_retest'))
    for reason in errors:
        logger.warning('Rejected: %s', safe_text(reason))
        if _stage.get() != 'BACKEND':
            _reasons.set(_reasons.get() | {str(reason)})
    for reason in warnings[:5]:
        logger.warning('%s', safe_text(reason))


def observed_governance(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        import inspect
        token = _private.set(_private.get())
        try:
            bound = inspect.signature(function).bind(*args, **kwargs)
            for key in ('requirement', 'generated_files', 'content', 'code', 'file_content', 'original_files', 'repaired_files'):
                protect(bound.arguments.get(key))
            verdict = function(*args, **kwargs)
            log_verdict(function.__name__, verdict)
            return verdict
        finally:
            _private.reset(token)
    return wrapped


def invoke_llm(llm, prompt):
    number = _attempt.get() + 1
    _attempt.set(number)
    logger = get_logger(_stage.get())
    logger.info('LLM invocation | attempt=%d', number)
    protect(prompt)
    started = time.monotonic()
    try:
        response = llm.invoke(prompt)
        protect(getattr(response, 'content', response))
        return response
    finally:
        logger.info('LLM invocation completed | duration=%.3fs', time.monotonic() - started)
        logger.debug('Prompt/response artifacts retained privately; payload logging disabled')


def observed_stage(function):
    @functools.wraps(function)
    def wrapped(state, *args, **kwargs):
        stage_token = _stage.set(function.__name__)
        attempt_token = _attempt.set(0)
        private_token = _private.set(())
        verdict_token = _verdicts.set(())
        reasons_token = _reasons.set(frozenset())
        for key in ('requirement', 'analysis', 'architecture', 'project_design', 'generated_files', 'generated_code'):
            protect(state.get(key))
        logger = get_logger(function.__name__)
        logger.info('Started')
        started = time.monotonic()
        try:
            result = function(state, *args, **kwargs)
            for key, field in (('requirement_governance', 'requirement'), ('architecture_structured', 'architecture'),
                               ('pattern_details', 'patterns'), ('project_design_validation', 'project_design')):
                verdict = result.get(key)
                if isinstance(verdict, dict):
                    if key.endswith('structured') or key == 'pattern_details':
                        verdict = verdict.get('validation')
                    if isinstance(verdict, dict) and id(verdict) not in _verdicts.get():
                        log_verdict(field + '_stage', verdict)
            if 'generation_diagnostics' in result:
                diag = result['generation_diagnostics']
                logger.info('Files=%d | missing_files=%d | complete=%s',
                            len(result.get('generated_files', {})), len(diag.get('missing_files', [])), diag.get('complete'))
            if 'test_details' in result:
                details = result['test_details']
                logger.info('Test result=%s | fingerprint_verified=%s | revision_unchanged=%s',
                            details.get('status'), details.get('source_revision_verified'), details.get('source_revision_unchanged'))
            if 'review_structured' in result:
                review = result['review_structured']
                logger.info('Repair | attempt=%s | changed_files=%s | requires_retest=%s',
                            result.get('refinement_attempts', state.get('refinement_attempts', 0)),
                            review.get('files_refined', 0), review.get('requires_retest'))
                repair = result.get('generation_diagnostics', {}).get('repair_governance', {})
                from agent.nodes.tester import compute_project_fingerprint
                approved = repair.get('approved_project_fingerprint')
                matches = bool(approved) and approved == compute_project_fingerprint(result.get('generated_files', {}))
                logger.info('Repair approved_revision_matches_current=%s | approved_revision_present=%s', matches, bool(approved))
            if 'evaluation_structured' in result:
                evaluation = result['evaluation_structured']
                logger.info('final_accepted=%s', evaluation.get('final_accepted'))
                if id(evaluation) not in _verdicts.get():
                    for reason in evaluation.get('errors', []):
                        if str(reason) not in _reasons.get():
                            logger.warning('Rejected: %s', safe_text(reason))
                if evaluation.get('final_accepted') is not True:
                    logger.warning('Final rejection: %s', safe_text(evaluation.get('final_acceptance', {}).get('reason', 'Evidence not accepted')))
            return result
        except Exception:
            log_exception(function.__name__)
            raise
        finally:
            logger.info('Completed | duration=%.3fs', time.monotonic() - started)
            _stage.reset(stage_token)
            _attempt.reset(attempt_token)
            _private.reset(private_token)
            _verdicts.reset(verdict_token)
            _reasons.reset(reasons_token)
    return wrapped


def observed_command(function):
    @functools.wraps(function)
    def wrapped(command, *args, **kwargs):
        record = function(command, *args, **kwargs)
        logger = get_logger('TEST_EXECUTION')
        logger.info('command=%s | executed=%s | exit_code=%s | duration=%.3fs | result=%s',
                    safe_text(command), record['executed'], record['return_code'], record['duration_seconds'],
                    'passed' if record['passed'] else 'failed' if record['executed'] else 'blocked')
        if record.get('error'):
            logger.warning('%s', safe_text(record['error']))
        return record
    return wrapped


def observed_router(function):
    @functools.wraps(function)
    def wrapped(state, *args, **kwargs):
        token = _private.set(())
        for key in ('requirement', 'analysis', 'architecture', 'project_design', 'generated_files', 'generated_code'):
            protect(state.get(key))
        try:
            return function(state, *args, **kwargs)
        finally:
            _private.reset(token)
    return wrapped
