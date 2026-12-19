"""Grounded prefill workload for text benchmarking.

One deterministic, self-contained case family:

* ``prefill`` - read a dispatch document and extract three case IDs, one
  from each of the early, middle and late sections.

Cases are generated fresh from a seed.  The prompt is the only model input;
the reference answer and grading specification stay in the harness process.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field
from typing import Any

KINDS = ("prefill",)
PREFILL_RECORDS_PER_SECTION = 10

_ALNUM = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


@dataclass(frozen=True)
class TextCase:
    """One generated text workload case."""

    prompt: str
    reference: str
    _spec: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def evaluate(self, answer: str) -> dict[str, Any]:
        """Grade an answer against the private specification."""
        if self._spec.get("kind") == "prefill":
            return _evaluate_prefill(self._spec, answer)
        raise ValueError("TextCase has no grading specification")


def make_case(kind: str, seed: int) -> TextCase:
    """Return a deterministic case of ``kind`` for ``seed``."""
    if kind not in KINDS:
        raise ValueError(f"unknown text workload kind: {kind!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    material = f"inkwell-text-workload-v1:{kind}:{seed}".encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(material).digest()[:16], "big"))
    return _make_prefill(rng)


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "detail": detail, "passed": bool(passed)}


def _result(checks: list[dict[str, Any]]) -> dict[str, Any]:
    failed = [dict(c) for c in checks if not c["passed"]]
    return {
        "passed": not failed,
        "checks": [dict(c) for c in checks],
        "failed_checks": failed,
    }


def _as_text(answer: Any) -> str:
    return answer if isinstance(answer, str) else ""


def _code(rng: random.Random, prefix: str, length: int) -> str:
    return prefix + "-" + "".join(rng.choice(_ALNUM) for _ in range(length))


# ---------------------------------------------------------------------------
# Prefill workload
# ---------------------------------------------------------------------------

_PREFILL_SITES = (
    "North Quay", "Elm Street", "Harbor Gate", "Mill Yard", "Cedar Row",
    "Union Depot", "Lantern Hill", "West Basin", "Orchard Lane", "Mason Yard",
    "Riverside Arcade", "Kestrel Park",
)
_PREFILL_CATEGORIES = (
    "bakery", "pharmacy", "laundry", "print shop", "florist", "clinic",
    "garage", "library", "tailor", "cafe", "foundry", "market",
)
_PREFILL_STATUSES = (
    "escalated", "resolved", "reopened", "pending", "referred", "closed",
)
_PREFILL_NAMES = (
    "Mira Solano", "Tomas Reidy", "Priya Nandakumar", "Elias Brandt",
    "Noor Haddad", "Katarina Voss", "Samuel Okafor", "Leah Marchetti",
    "Devon Pike", "Ines Carvalho", "Rowan Whitfield", "Amara Diallo",
)
_PREFILL_OBSERVATIONS = (
    "found a loose floor tile behind the service counter",
    "recorded a slow drain beside the rear washbasin",
    "noted a cracked seal on the storeroom door",
    "cleared lint from the ventilation grille",
    "flagged two missing entries in the temperature log",
    "tested the emergency light and replaced its backup battery",
    "documented an unlabeled box beside the heating unit",
    "measured a faint vibration in the delivery bay fan",
    "confirmed the handwash sink had running hot water",
    "observed a damaged cable cover near the checkout desk",
    "verified the extinguisher tag and updated the register",
    "found the rear exit sign flickering after dusk",
    "checked the cold room thermometer against a handheld probe",
    "noted water staining on the ceiling panel above the aisle",
    "reviewed the staff rota and confirmed the opening checklist",
    "cleared a blocked drain cover in the yard entrance",
    "tightened a loose hinge on the stockroom cabinet",
    "found spare packaging stacked too close to an electrical panel",
    "tested the alarm bell and confirmed a clear audible signal",
    "recorded a minor leak beneath the hand dryer pipework",
    "confirmed the delivery schedule was posted beside the loading door",
    "checked the mop sink trap and found it clear",
    "noted a torn weather strip along the rear door frame",
    "verified the first aid box contents against the checklist",
    "found the bin store gate latch closing unevenly",
    "tested the hot water tap at the prep sink",
    "recorded a low reading on the wall-mounted humidity meter",
    "observed a trailing cable across the walkway near the till",
    "confirmed the chilled display thermometer matched the probe",
    "found the staff noticeboard missing the current safety card",
    "checked the roof hatch and confirmed it was secured",
    "noted a squeaking wheel on the delivery trolley",
    "reviewed the cleaning schedule and found two unsigned rows",
    "verified the gas shut-off label was legible",
    "found a worn brush seal at the loading shutter",
    "checked the outdoor step and marked a chipped edge",
)
_PREFILL_CONTEXTS = (
    "the morning round", "a scheduled midday check", "the evening walkthrough",
    "a complaint follow-up", "an unannounced spot check", "the weekly safety sweep",
    "a post-repair review", "the closing inspection", "a routine licensing visit",
    "the weekend handover", "a stockroom audit", "a tenant follow-up",
)
_PREFILL_FOLLOWUPS = (
    "a repair visit was scheduled for the next cycle",
    "the item was logged for the maintenance queue",
    "the manager signed the correction note on site",
    "a replacement part was ordered from the depot",
    "the finding was shared with the site supervisor",
    "a second check was arranged for later in the week",
    "the area was cleared and marked for review",
    "the contractor confirmed receipt of the request",
    "the register was updated with the corrective step",
    "a reminder was left for the opening shift",
    "the equipment was cleaned and returned to service",
    "the documents were filed with the inspection pack",
    "the detail was added to the handover board",
    "a short note was sent to the regional coordinator",
)
_SECTIONS = ("Early", "Middle", "Late")
_SECTION_HEADERS = {
    "Early": "EARLY RECORDS",
    "Middle": "MIDDLE RECORDS",
    "Late": "LATE RECORDS",
}
_CASE_ID_RE = re.compile(r"CSE-[A-Z0-9]{4}", re.IGNORECASE)


def _make_prefill(rng: random.Random) -> TextCase:
    used_ids: set[str] = set()
    used_notes: set[str] = set()
    used_observations: set[str] = set()
    used_target_triples: set[tuple[str, str, str]] = set()
    records: dict[str, list[dict[str, str]]] = {}
    targets: dict[str, dict[str, str]] = {}

    for section in _SECTIONS:
        section_records: list[dict[str, str]] = []
        triples: set[tuple[str, str, str]] = set()
        # Target triple is distinct across sections as well as within its section.
        while True:
            triple = (
                rng.choice(_PREFILL_SITES),
                rng.choice(_PREFILL_CATEGORIES),
                rng.choice(_PREFILL_STATUSES),
            )
            if triple not in used_target_triples:
                used_target_triples.add(triple)
                break
        site, category, status = triple
        target = _prefill_record(
            rng, site, category, status, used_ids, used_notes, used_observations
        )
        triples.add(triple)
        section_records.append(target)
        targets[section] = target

        # Near distractors: each shares two of the three target fields.
        other_statuses = [s for s in _PREFILL_STATUSES if s != status]
        other_categories = [c for c in _PREFILL_CATEGORIES if c != category]
        other_sites = [s for s in _PREFILL_SITES if s != site]
        distractors = [
            (site, category, rng.choice(other_statuses)),
            (site, rng.choice(other_categories), status),
            (rng.choice(other_sites), category, status),
        ]
        for d_site, d_category, d_status in distractors:
            if (d_site, d_category, d_status) in triples:
                continue
            triples.add((d_site, d_category, d_status))
            section_records.append(
                _prefill_record(
                    rng, d_site, d_category, d_status,
                    used_ids, used_notes, used_observations,
                )
            )

        while len(section_records) < PREFILL_RECORDS_PER_SECTION:
            d_triple = (
                rng.choice(_PREFILL_SITES),
                rng.choice(_PREFILL_CATEGORIES),
                rng.choice(_PREFILL_STATUSES),
            )
            if d_triple in triples:
                continue
            triples.add(d_triple)
            section_records.append(
                _prefill_record(
                    rng, *d_triple, used_ids, used_notes, used_observations
                )
            )
        rng.shuffle(section_records)
        records[section] = section_records

    lines = [
        "Read the dispatch records below and answer the three questions at the end.",
        "Each record lists: case id | site | category | status | note.",
        "",
    ]
    for section in _SECTIONS:
        lines.append(_SECTION_HEADERS[section])
        for record in records[section]:
            lines.append(
                f"{record['id']} | {record['site']} | {record['category']} | "
                f"{record['status']} | {record['note']}"
            )
        lines.append("")
    lines.append("Questions:")
    for section in _SECTIONS:
        target = targets[section]
        lines.append(
            f"- {section}: Which case in {_SECTION_HEADERS[section]} has site "
            f"{target['site']}, category {target['category']}, and status {target['status']}?"
        )
    lines.extend((
        "",
        "Reply with exactly these three lines and nothing else:",
        "Early: <case id>",
        "Middle: <case id>",
        "Late: <case id>",
    ))
    prompt = "\n".join(lines)
    reference = "\n".join(
        f"{section}: {targets[section]['id']}" for section in _SECTIONS
    )
    all_ids = tuple(
        record["id"]
        for section in _SECTIONS
        for record in records[section]
    )
    spec = {
        "kind": "prefill",
        "prompt": prompt,
        "expected": {section: targets[section]["id"] for section in _SECTIONS},
        "all_case_ids": all_ids,
    }
    return TextCase(prompt=prompt, reference=reference, _spec=spec)


def _prefill_record(
    rng: random.Random,
    site: str,
    category: str,
    status: str,
    used_ids: set[str],
    used_notes: set[str],
    used_observations: set[str],
) -> dict[str, str]:
    while True:
        case_id = _code(rng, "CSE", 4)
        if case_id not in used_ids:
            used_ids.add(case_id)
            break
    while True:
        observation = rng.choice(_PREFILL_OBSERVATIONS)
        if observation in used_observations:
            continue
        note = (
            f"{rng.choice(_PREFILL_NAMES)} {observation} "
            f"during {rng.choice(_PREFILL_CONTEXTS)}; {rng.choice(_PREFILL_FOLLOWUPS)}."
        )
        if note not in used_notes:
            used_observations.add(observation)
            used_notes.add(note)
            break
    return {
        "id": case_id,
        "site": site,
        "category": category,
        "status": status,
        "note": note,
    }


def _evaluate_prefill(spec: dict[str, Any], raw_answer: Any) -> dict[str, Any]:
    answer = _as_text(raw_answer)
    checks: list[dict[str, Any]] = []
    checks.append(_check("non_empty", bool(answer.strip()), "answer must be non-empty text"))

    nonblank = [line.strip() for line in answer.replace("\r\n", "\n").replace("\r", "\n").split("\n") if line.strip()]
    lines_by_label: dict[str, str] = {}
    format_problems: list[str] = []
    if len(nonblank) != 3:
        format_problems.append(f"expected 3 non-empty lines, found {len(nonblank)}")
    for index, line in enumerate(nonblank):
        match = re.match(r"^\s*(?:\*\*)?(Early|Middle|Late)\s*:\s*(.*)$", line, re.IGNORECASE)
        if not match:
            format_problems.append(f"line {index + 1} lacks Early/Middle/Late label")
            continue
        label = match.group(1).capitalize()
        if label in lines_by_label:
            format_problems.append(f"duplicate label {label}")
            continue
        if len(nonblank) == 3 and label != _SECTIONS[index]:
            format_problems.append(f"line {index + 1} should be {_SECTIONS[index]}, found {label}")
        lines_by_label[label] = match.group(2).strip()
    for section in _SECTIONS:
        if section not in lines_by_label:
            format_problems.append(f"missing line for {section}")
    checks.append(_check(
        "format",
        not format_problems,
        "three labelled lines in order" if not format_problems else "; ".join(format_problems),
    ))

    expected = spec["expected"]
    all_ids = set(spec["all_case_ids"])
    expected_ids = set(expected.values())
    found_ids = [m.group(0).upper() for m in _CASE_ID_RE.finditer(answer)]
    found_set = set(found_ids)
    no_extra = bool(found_ids) and found_set == expected_ids and found_set <= all_ids
    extra = sorted(found_set - expected_ids)
    checks.append(_check(
        "no_extra_ids",
        no_extra,
        "exactly the three expected IDs"
        if no_extra else f"unexpected or missing IDs: {', '.join(extra) or 'missing expected ID'}",
    ))

    for section in _SECTIONS:
        line = lines_by_label.get(section, "")
        wanted = expected[section]
        section_ok = line.upper() == wanted
        checks.append(_check(
            f"extract:{section.lower()}",
            section_ok,
            f"{section} expects the ID {wanted}",
        ))
    return _result(checks)
