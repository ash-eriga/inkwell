"""Grounded text workloads for decode and prefill benchmarking.

Two deterministic, self-contained case families:

* ``decode``  - rewrite an incident digest as a 110-140 word structured brief
  that preserves 5-8 seeded exact facts.
* ``prefill`` - read a 1200-1600 Qwen-token dispatch document and extract three
  case IDs, one from each of the early, middle and late sections.

Cases are generated fresh from a seed.  The prompt is the only model input;
the reference answer and grading specification stay in the harness process.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field
from typing import Any

KINDS = ("decode", "prefill")
DECODE_WORDS_MIN = 110
DECODE_WORDS_MAX = 140
PREFILL_ANSWER_WORDS_MAX = 30
PREFILL_RECORDS_PER_SECTION = 10

_ALNUM = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90",
}


@dataclass(frozen=True)
class TextCase:
    """One generated text workload case."""

    prompt: str
    reference: str
    _spec: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def evaluate(self, answer: str) -> dict[str, Any]:
        """Grade an answer against the private specification."""
        if self._spec.get("kind") == "decode":
            return _evaluate_decode(self._spec, answer)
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
    if kind == "decode":
        return _make_decode(rng)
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


def _words(text: str) -> list[str]:
    return text.split()


def _alnum_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _match_tokens(text: str) -> list[str]:
    return [_NUMBER_WORDS.get(t, t) for t in _alnum_tokens(text)]


def _normalize_for_match(text: str) -> str:
    return " " + " ".join(_match_tokens(text)) + " "


def _fact_present(value: str, answer: str) -> bool:
    fact_tokens = _match_tokens(value)
    answer_tokens = _match_tokens(answer)
    if not fact_tokens:
        return False
    if f" {' '.join(fact_tokens)} " in f" {' '.join(answer_tokens)} ":
        return True
    return "".join(fact_tokens) in "".join(answer_tokens)


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def _sentence_key(sentence: str) -> str:
    return " ".join(_alnum_tokens(sentence))


# ---------------------------------------------------------------------------
# Decode workload
# ---------------------------------------------------------------------------

_FACT_SLOTS = (
    "incident_id", "facility", "system", "fault_code", "location",
    "sensor", "quantity", "owner", "vendor", "work_order",
)

_DOMAINS = (
    {
        "facilities": (
            "Cedar Hollow Waterworks", "Marrow Ridge Waterworks",
            "Alder Creek Treatment Plant", "Kestrel Basin Waterworks",
            "Bramble Ford Filtration Works", "Sable Point Pumping Station",
        ),
        "systems": (
            "North Intake Pumps", "Chlorine Dosing Manifold",
            "Secondary Clarifier Drive", "Lime Feed Conveyor",
            "Backwash Blower Pair", "Clearwell Transfer Valve",
        ),
        "locations": (
            "Pump Hall B", "Filter Gallery Two", "East Basin Walk",
            "Chemical Room C", "Clarifier Deck One", "Intake Screen Pit",
        ),
        "owners": (
            "Grid Response Team", "Plant Reliability Crew", "Night Operations Desk",
            "Maintenance Coordination", "Process Support Group", "Duty Engineering Team",
        ),
        "quantities": (
            "six valves", "four seals", "nine sensors", "two blowers",
            "five meters", "three couplings",
        ),
        "actions": (
            "inspect the coupling and replace the worn gasket",
            "flush the manifold and recalibrate the pressure switch",
            "verify the bypass line and test the standby pump",
            "tighten the mounting bolts and renew the coupling sleeve",
            "clear the intake screen and confirm the backup drive",
            "service the blower mounts and repeat the vibration check",
        ),
    },
    {
        "facilities": (
            "Harbor Point Cold Store", "Juniper Vale Depot",
            "North Quay Freezer", "Alder Dock Chiller",
            "Saltmarsh Packing House", "Quarry Lane Cold Store",
        ),
        "systems": (
            "Evaporator Loop Two", "Compressor Rack Alpha",
            "Dock Refrigeration Panel", "Blast Freezer Coil Bank",
            "Chill Room Return Fan", "Condenser Water Pump",
        ),
        "locations": (
            "Loading Bay Four", "Roof Condenser Row", "Chill Room C",
            "Dock Vestibule", "Machine Room B", "Packing Line One",
        ),
        "owners": (
            "Facilities Response Team", "Refrigeration Crew", "Duty Engineering Desk",
            "Cold Chain Operations", "Site Services Group", "Plant Support Team",
        ),
        "quantities": (
            "five compressors", "three door seals", "eight sensors", "two evaporators",
            "four condenser fans", "six probes",
        ),
        "actions": (
            "defrost the coil bank and replace the door gasket",
            "reset the rack controller and test the low-pressure cutout",
            "inspect the refrigerant charge and verify the alarm relay",
            "replace the fan bearing and balance the condenser airflow",
            "clear the drain line and confirm the defrost timer",
            "tighten the pump coupling and check the pressure relief valve",
        ),
    },
    {
        "facilities": (
            "Kingsmere Rail Depot", "Eastfield Maintenance Yard",
            "Larkspur Junction Shed", "Ravenhill Train Depot",
            "Barrow Street Station", "Howell Bridge Yard",
        ),
        "systems": (
            "Turnout Heater Bank", "Signal Relay Cabinet",
            "Platform Lighting Circuit", "Depot Ventilation Fan",
            "Siding Access Gate", "Junction Power Inverter",
        ),
        "locations": (
            "Track Bay Three", "Platform Two Canopy", "Relay Room A",
            "Maintenance Siding", "Underpass Service Corridor", "Signal Hut Four",
        ),
        "owners": (
            "Track Response Team", "Signalling Crew", "Depot Operations Desk",
            "Infrastructure Duty Team", "Station Services Group", "Engineering Support",
        ),
        "quantities": (
            "four point motors", "six lamps", "three relays", "two fans",
            "five sensors", "seven insulators",
        ),
        "actions": (
            "isolate the circuit and replace the faulty relay",
            "clear the obstruction and test the point movement",
            "swap the drive unit and verify the warning lamp",
            "tighten the terminal links and test the inverter output",
            "clean the fan housing and renew the access gate spring",
            "replace the photocell and confirm the canopy lighting",
        ),
    },
)

_VENDORS = (
    "Halden Controls", "Vesper Instruments", "Northline Automation",
    "Bramwell Systems", "Larkspur Engineering", "Marlowe Technical",
)

_DOMAIN_INDEPENDENT_EXTRAS = (
    "Nearby circuits stayed within normal limits, and no service interruption was reported to customers.",
    "Supervisors confirmed that adjacent equipment held steady and that normal service continued without interruption.",
    "The remaining equipment in the area continued running normally while the investigation proceeded.",
    "No other alarms appeared in the area, and the site maintained normal service throughout the response.",
    "Operators documented the readings and kept the surrounding area clear while the repair was arranged.",
    "The site supervisor reviewed the alarm history and asked the next shift to watch the trend closely.",
    "All affected readings were recorded in the operations log for the follow-up review.",
    "The control desk confirmed that the backup arrangement held steady throughout the response.",
    "A short briefing was passed to the incoming shift so the repair could proceed without delay.",
    "The area log was updated with the readings, and the isolation steps were checked twice.",
)

_REFERENCE_SUFFIXES = {
    "SUMMARY": (
        " Nearby circuits remained stable.",
        " No customers lost service.",
        " Other equipment stayed steady.",
        " The site stayed in service.",
    ),
    "IMPACT": (
        " Neighboring equipment stayed within normal range.",
        " No public disruption was reported.",
        " The surrounding area remained stable.",
        " Backup systems held through the event.",
    ),
    "CAUSE": (
        " The part had passed earlier routine checks.",
        " Normal duty cycles accelerated the wear.",
        " The coupling had been checked last quarter.",
        " Vibration built up during regular service.",
    ),
    "NEXT STEP": (
        " A follow-up reading is scheduled after restart.",
        " The supervisor will review the trend later.",
        " A stability check will follow the repair.",
        " The next shift will confirm normal operation.",
    ),
}


def _code(rng: random.Random, prefix: str, length: int) -> str:
    return prefix + "-" + "".join(rng.choice(_ALNUM) for _ in range(length))


def _make_decode(rng: random.Random) -> TextCase:
    domain = rng.choice(_DOMAINS)
    incident_id = _code(rng, "INC", 4)
    fault_code = _code(rng, "FLT", 4)
    work_order = _code(rng, "WO", 4)
    sensor = f"Sensor {rng.choice('ABCDEFGHJKLMNPQRSTUVWXY')}-{rng.randint(10, 99)}"
    facts = {
        "incident_id": incident_id,
        "facility": rng.choice(domain["facilities"]),
        "system": rng.choice(domain["systems"]),
        "fault_code": fault_code,
        "location": rng.choice(domain["locations"]),
        "sensor": sensor,
        "quantity": rng.choice(domain["quantities"]),
        "owner": rng.choice(domain["owners"]),
        "vendor": rng.choice(_VENDORS),
        "work_order": work_order,
    }
    action = rng.choice(domain["actions"])
    shift = rng.choice(("overnight", "early morning", "midday", "evening"))
    digest = _build_decode_digest(rng, facts, action, shift)

    count = rng.randint(5, 8)
    rest = [slot for slot in _FACT_SLOTS if slot != "incident_id"]
    chosen = set(rng.sample(rest, count - 1))
    chosen.add("incident_id")
    required = [(slot, facts[slot]) for slot in _FACT_SLOTS if slot in chosen]

    reference = _build_decode_reference(rng, facts, action)

    details = ", ".join(value for _, value in required)
    prompt = (
        "Rewrite the incident digest below as a short structured handover brief.\n\n"
        "Requirements:\n"
        f"- Use between {DECODE_WORDS_MIN} and {DECODE_WORDS_MAX} words in total.\n"
        "- Write exactly four labelled lines in this order:\n"
        "  SUMMARY: ...\n"
        "  IMPACT: ...\n"
        "  CAUSE: ...\n"
        "  NEXT STEP: ...\n"
        "- Each label must start its own line, and every section must contain at least one complete sentence.\n"
        f"- Include every one of these exact details: {details}.\n"
        "- Use only information from the digest; do not invent facts.\n"
        "- Write original sentences instead of copying sentences from the digest, and do not repeat yourself.\n"
        "- Return only the brief, with no title, preamble, bullets, or markdown.\n\n"
        "INCIDENT DIGEST:\n"
        f"{digest}"
    )
    spec = {
        "kind": "decode",
        "digest": digest,
        "prompt": prompt,
        "required_facts": required,
    }
    return TextCase(prompt=prompt, reference=reference, _spec=spec)


def _build_decode_digest(
    rng: random.Random, facts: dict[str, str], action: str, shift: str
) -> str:
    opening = rng.choice((
        "During the {shift} check at {facility}, {system} in {location} raised alarm {fault_code}, opening incident {incident_id}.",
        "{facility} opened incident {incident_id} after {system} in {location} triggered alarm {fault_code} during the {shift} round.",
        "An alarm {fault_code} from {system} in {location} prompted {facility} to log incident {incident_id} during the {shift} check.",
    ))
    sensing = rng.choice((
        "Operators noticed drifting readings on {sensor} and isolated {quantity} before moving the affected circuit to manual control.",
        "{sensor} reported unstable output across {quantity}, so the control desk held the affected circuit in manual mode.",
        "Readings from {sensor} fluctuated while {quantity} were checked, and the operator switched the affected circuit to manual control.",
    ))
    ownership = rng.choice((
        "{owner} took charge of the response and kept the neighboring equipment under close observation.",
        "{owner} assumed control of the response while neighboring equipment remained under close watch.",
        "{owner} coordinated the immediate response and asked staff to monitor nearby equipment closely.",
    ))
    investigation = rng.choice((
        "A technician from {vendor} reviewed the trend log and found a worn coupling that had allowed vibration to loosen the mounting bolts.",
        "{vendor} inspected the assembly and traced the alarm to a worn coupling loosened by steady vibration.",
        "After reviewing the trend log, {vendor} concluded that vibration from a worn coupling had shifted the mounting bolts.",
    ))
    remediation = rng.choice((
        "The team opened work order {work_order} to {action}, with automatic control to resume after a verification run.",
        "Work order {work_order} was issued to {action}; the team plans a verification run before restoring automatic control.",
        "To {action}, staff created work order {work_order} and scheduled a verification run before returning the circuit to automatic control.",
    ))
    values = dict(facts)
    values["shift"] = shift
    values["action"] = action
    sentences = [
        opening.format(**values),
        sensing.format(**values),
        ownership.format(**values),
        investigation.format(**values),
        remediation.format(**values),
        *rng.sample(_DOMAIN_INDEPENDENT_EXTRAS, 5),
    ]
    return " ".join(sentences)


def _build_decode_reference(
    rng: random.Random, facts: dict[str, str], action: str
) -> str:
    values = dict(facts)
    values["action"] = action
    summary = rng.choice((
        "Incident {incident_id} began at {facility} when {system} in {location} triggered alarm {fault_code}.",
        "{facility} recorded incident {incident_id} after {system} in {location} raised alarm {fault_code}.",
        "At {facility}, {system} in {location} raised alarm {fault_code}, logged as incident {incident_id}.",
    )).format(**values)
    impact = rng.choice((
        "{sensor} tracked unstable readings across {quantity}, so operators held the surrounding area on manual backup and limited normal service.",
        "Unstable readings from {sensor} affected {quantity}; operators switched the surrounding area to manual backup and paused routine service.",
        "{sensor} showed drift across {quantity}, forcing a manual backup and brief limits on normal service.",
    )).format(**values)
    cause = rng.choice((
        "{vendor} traced the alarm to a worn coupling whose vibration loosened the mounting bolts during normal operation.",
        "An inspection by {vendor} found that a worn coupling had let vibration loosen the mounting bolts.",
        "{vendor} determined that vibration from a worn coupling had loosened the mounting bolts.",
    )).format(**values)
    next_step = rng.choice((
        "{owner} will complete work order {work_order} to {action}, then confirm stable automatic operation before closing the incident.",
        "Under work order {work_order}, {owner} will {action} and verify stable automatic operation before closing the incident.",
        "{owner} has assigned work order {work_order} to {action}; automatic control will resume after a stability check.",
    )).format(**values)
    sections = {
        "SUMMARY": summary,
        "IMPACT": impact,
        "CAUSE": cause,
        "NEXT STEP": next_step,
    }
    order = ("SUMMARY", "IMPACT", "CAUSE", "NEXT STEP")
    rendered = "\n".join(f"{label}: {sections[label]}" for label in order)
    suffix_used: dict[str, set[str]] = {label: set() for label in order}
    while len(_words(rendered)) < DECODE_WORDS_MIN:
        available = [
            label for label in order
            if any(s not in suffix_used[label] for s in _REFERENCE_SUFFIXES[label])
        ]
        if not available:
            break
        label = rng.choice(available)
        choices = [s for s in _REFERENCE_SUFFIXES[label] if s not in suffix_used[label]]
        suffix = rng.choice(choices)
        suffix_used[label].add(suffix)
        sections[label] = sections[label].rstrip() + suffix
        rendered = "\n".join(f"{l}: {sections[l]}" for l in order)
    if len(_words(rendered)) > DECODE_WORDS_MAX:
        # Templates are sized to stay under the cap; trim optional trailing clauses.
        for label in ("NEXT STEP", "IMPACT", "SUMMARY", "CAUSE"):
            if len(_words(rendered)) <= DECODE_WORDS_MAX:
                break
            text = sections[label]
            cut = text.rfind(";")
            if cut > 0:
                sections[label] = text[:cut].rstrip() + "."
                rendered = "\n".join(f"{l}: {sections[l]}" for l in order)
    return rendered


_DECODE_LABEL_RE = re.compile(
    r"^\s*(?:\*\*)?(SUMMARY|IMPACT|CAUSE|NEXT STEP)\s*:\s*(?:\*\*)?\s*(.*)$",
    re.IGNORECASE,
)
_DECODE_LABELS = ("SUMMARY", "IMPACT", "CAUSE", "NEXT STEP")


def _parse_decode_sections(answer: str) -> tuple[dict[str, str], list[str]]:
    sections: dict[str, str] = {}
    problems: list[str] = []
    current: str | None = None
    for raw in answer.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        if not line:
            continue
        match = _DECODE_LABEL_RE.match(line)
        if match:
            label = match.group(1).upper()
            if label == "NEXT STEP":
                label = "NEXT STEP"
            if label in sections:
                problems.append(f"duplicate section {label}")
            else:
                expected_label = _DECODE_LABELS[len(sections)] if len(sections) < len(_DECODE_LABELS) else None
                if label != expected_label:
                    problems.append(f"unexpected section order at {label}")
            current = label
            sections.setdefault(label, match.group(2).strip())
        else:
            if current is None:
                problems.append("text before SUMMARY")
            elif current in sections:
                sections[current] = (sections[current] + " " + line).strip()
    for label in _DECODE_LABELS:
        if label not in sections:
            problems.append(f"missing section {label}")
    return sections, problems


def _evaluate_decode(spec: dict[str, Any], raw_answer: Any) -> dict[str, Any]:
    answer = _as_text(raw_answer)
    checks: list[dict[str, Any]] = []
    checks.append(_check("non_empty", bool(answer.strip()), "answer must be non-empty text"))

    word_count = len(_words(answer))
    checks.append(_check(
        "word_count",
        DECODE_WORDS_MIN <= word_count <= DECODE_WORDS_MAX,
        f"{word_count} words; required {DECODE_WORDS_MIN}-{DECODE_WORDS_MAX}",
    ))

    sections, parse_problems = _parse_decode_sections(answer)
    weak_sections = [
        label for label in _DECODE_LABELS
        if len(_words(sections.get(label, ""))) < 6
    ]
    structure_ok = not parse_problems and not weak_sections
    detail = "four labelled sections in order"
    if parse_problems:
        detail = "; ".join(parse_problems)
    elif weak_sections:
        detail = "sections too short: " + ", ".join(weak_sections)
    checks.append(_check("structure", structure_ok, detail))

    for slot, value in spec["required_facts"]:
        found = _fact_present(value, answer)
        checks.append(_check(
            f"fact:{slot}",
            found,
            f"required detail {value!r} {'present' if found else 'missing'}",
        ))

    sentences: list[str] = []
    for label in _DECODE_LABELS:
        sentences.extend(_sentences(sections.get(label, "")))
    keys = [_sentence_key(s) for s in sentences]
    nonempty_keys = [k for k in keys if k]
    duplicate = len(set(nonempty_keys)) != len(nonempty_keys)
    near_duplicate = False
    for i in range(len(nonempty_keys)):
        a = set(nonempty_keys[i].split())
        if len(a) < 3:
            continue
        for j in range(i + 1, len(nonempty_keys)):
            b = set(nonempty_keys[j].split())
            if len(b) < 3:
                continue
            union = len(a | b)
            if union and len(a & b) / union >= 0.8:
                near_duplicate = True
                break
        if near_duplicate:
            break
    distinct_ok = len(nonempty_keys) >= len(_DECODE_LABELS) and not duplicate and not near_duplicate
    checks.append(_check(
        "distinct_sentences",
        distinct_ok,
        f"{len(nonempty_keys)} sentences; duplicate={duplicate}, near_duplicate={near_duplicate}",
    ))

    tokens = _alnum_tokens(answer)
    unique_ratio = len(set(tokens)) / len(tokens) if tokens else 0.0
    shingles = [tuple(tokens[i:i + 6]) for i in range(max(0, len(tokens) - 5))]
    repeated_shingles = len(shingles) - len(set(shingles))
    repetition_ok = bool(tokens) and unique_ratio >= 0.42 and repeated_shingles == 0
    checks.append(_check(
        "no_repetition",
        repetition_ok,
        f"unique token ratio {unique_ratio:.2f}; repeated 6-grams {repeated_shingles}",
    ))

    non_space = [c for c in answer if not c.isspace()]
    letter_ratio = sum(c.isalpha() for c in non_space) / len(non_space) if non_space else 0.0
    alpha_tokens = re.findall(r"[A-Za-z]+", answer)
    vowel_tokens = sum(1 for t in alpha_tokens if re.search(r"[aeiouyAEIOUY]", t))
    vowel_ratio = vowel_tokens / len(alpha_tokens) if alpha_tokens else 0.0
    readable_ok = bool(non_space) and letter_ratio >= 0.75 and vowel_ratio >= 0.8
    checks.append(_check(
        "readable_text",
        readable_ok,
        f"letter ratio {letter_ratio:.2f}; vowel-bearing words {vowel_ratio:.2f}",
    ))

    echo_problems: list[str] = []
    norm_answer = " ".join(tokens)
    norm_digest_tokens = _alnum_tokens(spec["digest"])
    norm_digest = " ".join(norm_digest_tokens)
    norm_prompt = " ".join(_alnum_tokens(spec["prompt"]))
    if not norm_answer:
        echo_problems.append("empty answer")
    if norm_answer and norm_answer in (norm_digest, norm_prompt):
        echo_problems.append("answer equals source text")
    if norm_answer and f" {norm_answer} " in f" {norm_digest} ":
        echo_problems.append("answer copies a contiguous span of the digest")
    answer_set = set(tokens)
    digest_set = set(norm_digest_tokens)
    if answer_set and digest_set:
        jaccard = len(answer_set & digest_set) / len(answer_set | digest_set)
        if jaccard >= 0.88:
            echo_problems.append(f"too close to digest (jaccard {jaccard:.2f})")
    for digest_sentence in _sentences(spec["digest"]):
        digest_key = _sentence_key(digest_sentence)
        if len(digest_key.split()) >= 8 and f" {digest_key} " in f" {norm_answer} ":
            echo_problems.append("contains a digest sentence verbatim")
            break
    checks.append(_check(
        "not_echo",
        not echo_problems,
        "original brief" if not echo_problems else "; ".join(echo_problems),
    ))
    return _result(checks)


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

    word_count = len(_words(answer))
    checks.append(_check(
        "short_response",
        bool(answer.strip()) and word_count <= PREFILL_ANSWER_WORDS_MAX,
        f"{word_count} words; maximum {PREFILL_ANSWER_WORDS_MAX}",
    ))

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
        line_ids = {m.group(0).upper() for m in _CASE_ID_RE.finditer(line)}
        wanted = expected[section]
        section_ok = line_ids == {wanted}
        checks.append(_check(
            f"extract:{section.lower()}",
            section_ok,
            f"{section} expects {wanted}; line contains {', '.join(sorted(line_ids)) or 'no case id'}",
        ))

    echo_problems: list[str] = []
    norm_answer = " ".join(_alnum_tokens(answer))
    norm_prompt = " ".join(_alnum_tokens(spec["prompt"]))
    if not norm_answer:
        echo_problems.append("empty answer")
    if norm_answer and norm_answer in norm_prompt:
        echo_problems.append("answer is copied from prompt text")
    if norm_answer and norm_answer == norm_prompt:
        echo_problems.append("answer equals prompt")
    if word_count > len(_words(spec["prompt"])) // 3:
        echo_problems.append("answer is not a short extraction")
    checks.append(_check(
        "not_echo",
        not echo_problems,
        "short original extraction" if not echo_problems else "; ".join(echo_problems),
    ))
    return _result(checks)
