"""External evaluation harness for Inkwell.

The harness treats Inkwell as a black box: it drives the production CLI/HTTP
surfaces, measures time with its own monotonic clock, and validates generated
HTML edits in an isolated browser.
"""

SCHEMA_VERSION = 1
EVALUATOR_VERSION = "1.0.0"

KIND_OFFICIAL = "inkwell-eval-official"
KIND_DIAGNOSTIC = "inkwell-eval-diagnostic"
KIND_MANIFEST = "inkwell-eval-manifest"
KIND_ANCHOR = "inkwell-eval-trust-anchor"
KIND_QUALIFICATION = "inkwell-eval-qualification"
KIND_REPLAY = "inkwell-eval-replay"

TASK_SUITE_NAME = "html-edit-v1"

_RUNNER_EXPORTS = (
    "OfficialRun", "DiagnosticRun", "ParityRun", "EvaluationError",
    "run_evaluation", "run_official", "run_diagnostic",
)


def __getattr__(name: str):
    if name in _RUNNER_EXPORTS:
        from . import runner

        value = getattr(runner, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
