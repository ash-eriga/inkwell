"""External evaluation harness for Inkwell.

The harness treats Inkwell as a black box: it drives the production CLI/HTTP
surfaces, measures time with its own monotonic clock, and validates generated
HTML edits in an isolated browser.
"""

SCHEMA_VERSION = 1
EVALUATOR_VERSION = "1.0.0"
WARMUP_TIMEOUT_S = 60
CANONICAL_STARTUP_CAP_S = 240

KIND_OFFICIAL = "inkwell-eval-official"
KIND_DIAGNOSTIC = "inkwell-eval-diagnostic"
KIND_MANIFEST = "inkwell-eval-manifest"
KIND_ANCHOR = "inkwell-eval-trust-anchor"
KIND_QUALIFICATION = "inkwell-eval-qualification"
KIND_REPLAY = "inkwell-eval-replay"

TASK_SUITE_NAME = "html-edit-v1"

LEGACY_SUITE_FAMILIES = ("filter_state", "form_validation", "accordion_nav")

CANONICAL_SUITE_FAMILIES = {
    "pi-html-v1": ("pi_html",),
    "decode-turn-v1": ("decode",),
    "prefill-turn-v1": ("prefill",),
}
CANONICAL_FAMILIES = ("pi_html", "decode", "prefill")

SUITE_FAMILIES = {
    TASK_SUITE_NAME: LEGACY_SUITE_FAMILIES,
    **CANONICAL_SUITE_FAMILIES,
}
SUITE_NAMES = tuple(SUITE_FAMILIES)
ALL_FAMILIES = LEGACY_SUITE_FAMILIES + CANONICAL_FAMILIES

_CANONICAL_FAMILY_TO_SUITE = {
    family: suite_name
    for suite_name, families in CANONICAL_SUITE_FAMILIES.items()
    for family in families
}


def get_suite_name(families) -> str:
    """Derive the unique suite identity for a family list.

    Legacy HTML suites may combine the three HTML families. Canonical suites
    are single-family cohorts; mixing canonical workloads or pooling a
    canonical workload with legacy HTML tasks is rejected.
    """
    if isinstance(families, str) or not isinstance(families, (list, tuple)):
        raise ValueError("suite families must be a list or tuple of family names")
    fams = list(families)
    if not fams or any(not isinstance(family, str) or not family for family in fams):
        raise ValueError("suite families must be a non-empty list of family names")
    if len(set(fams)) != len(fams):
        raise ValueError("suite families must not contain duplicates")
    if len(fams) == 1 and fams[0] in _CANONICAL_FAMILY_TO_SUITE:
        return _CANONICAL_FAMILY_TO_SUITE[fams[0]]
    if all(family in LEGACY_SUITE_FAMILIES for family in fams):
        return TASK_SUITE_NAME
    unknown = [family for family in fams if family not in ALL_FAMILIES]
    if unknown:
        raise ValueError(f"unknown suite families: {unknown}")
    raise ValueError(
        f"suite families {fams!r} mix canonical workload types or pool canonical "
        "and legacy families"
    )


def is_canonical_suite(suite_name) -> bool:
    return suite_name in CANONICAL_SUITE_FAMILIES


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
