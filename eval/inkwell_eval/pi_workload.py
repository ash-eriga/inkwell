"""PI HTML-edit workload: one focused selector fix in a small static site.

The workspace contains a single self-contained ``index.html`` file.  Its inline
script sits at the top of the document, so an agent can read the first 15 lines
(``read`` with ``limit: 15``) and make one focused edit without loading or
rewriting the medium-sized HTML/CSS page below it.  Each seed picks a different
short CSS class for the plan buttons and puts its wrong variant in the one-line
button selector; the correct class is directly visible in the active-plan query
within the same read limit, so no fixed literal patch generalises across seeds.
The oracle compares the edited document against the reference in a real browser
on desktop and mobile.

Fixture interface used by the runner:

* ``WORKSPACE_FILE`` - the workspace entry file name (``index.html``).
* ``workspace_files(task)`` - mapping of workspace file name to initial bytes.
* ``extract_artifact(files)`` - final HTML string from a workspace snapshot.
* ``make_case(index, seed)`` - deterministic ``tasks.Task`` with family
  ``pi_html``; wired into ``tasks.generate_task``.
"""

from __future__ import annotations

import hashlib
import html
import random
from typing import Any

from .tasks import DEFAULT_VIEWPORTS, Task

FAMILY = "pi_html"
WORKSPACE_FILE = "index.html"

_SITES = [
    "Ridgeline Workshop",
    "Harbor & Pine",
    "Cedar Trail Co.",
    "North Loop Studio",
    "Juniper Works",
    "Quiet Field Supply",
]

_TAGLINES = [
    "Small-batch tools for people who make things.",
    "Good gear, simple plans, no surprises.",
    "Thoughtful equipment for everyday work.",
    "Practical kits built to last.",
    "Honest tools for busy studios.",
]

_CARD_TITLES = [
    "Every plan includes",
    "What comes standard",
    "Included with every plan",
]

_PERKS = [
    "Unlimited revisions",
    "Priority email support",
    "Shared component library",
    "Monthly design review",
    "Fast 48-hour turnaround",
    "Accessible color tokens",
    "Reusable layout blocks",
    "Clear usage notes",
]

_PLAN_KEYS = ("starter", "studio", "pro")

_PLAN_LABELS = {
    "starter": ("Starter", "Seedling", "Basecamp"),
    "studio": ("Studio", "Workshop", "Momentum"),
    "pro": ("Pro", "Summit", "Atelier"),
}

_PLAN_PRICES = {
    "starter": (12, 24),
    "studio": (28, 44),
    "pro": (48, 72),
}

# Correct class selector paired with a pronounceable one-line wrong variant.
# No pair contains the legacy ".plan"/".plans" literal, so a memorised patch
# from an earlier fixture or seed cannot fix another seed's page.
_CLASS_PAIRS = [
    ("chip", "chips"),
    ("pill", "pills"),
    ("tile", "tiles"),
    ("tab", "tabs"),
    ("card", "cards"),
    ("tag", "tags"),
    ("badge", "badges"),
    ("block", "blocks"),
    ("option", "options"),
    ("choice", "choices"),
    ("toggle", "toggles"),
    ("plate", "plates"),
]

_PALETTES = [
    ("#1d3b2f", "#f5f2ea", "#d9d4c5"),
    ("#243b53", "#f3f4f6", "#d5dce5"),
    ("#3d2c4e", "#f7f3ed", "#ddd3e0"),
    ("#4a2c1f", "#f7f3ed", "#e0d3c8"),
    ("#1f3a4d", "#eef2f1", "#cfdad8"),
]

_STYLE_TEMPLATE = (
    "*{box-sizing:border-box}"
    "body{margin:0;font:16px/1.5 system-ui,sans-serif;background:@BG@;color:#1d2721;"
    "min-height:100vh;display:flex;flex-direction:column}"
    "#site-header{padding:24px 20px;background:@PRIMARY@;color:@BG@}"
    "#site-header h1{margin:0 0 4px;font-size:24px}"
    "#site-tagline{margin:0;font-size:14px;opacity:.85}"
    "#quote-app{flex:1;display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);"
    "gap:20px;padding:20px;max-width:1000px;width:100%;margin:0 auto;align-items:start}"
    "#quote-controls,#quote-card{background:#fff;border:1px solid @BORDER@;border-radius:10px;"
    "padding:18px;min-width:0}"
    "#quote-controls h2,#quote-card h2{margin:0 0 10px;font-size:18px}"
    "#plan-group{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 14px}"
    ".@CLASS@{padding:8px 12px;font:inherit;font-size:14px;border:1px solid @BORDER@;"
    "border-radius:6px;background:#fff;color:inherit;cursor:pointer}"
    ".@CLASS@[aria-pressed='true']{background:@PRIMARY@;color:@BG@;border-color:@PRIMARY@}"
    "label{display:block;font-size:14px;font-weight:600;margin-bottom:4px}"
    "#qty{width:100%;max-width:100%;padding:8px;font:inherit;border:1px solid @BORDER@;"
    "border-radius:6px;margin-bottom:12px}"
    "#quote-total{display:block;font-size:24px;font-weight:700;margin:4px 0}"
    "#quote-detail{margin:0;color:#4b554d;font-size:14px}"
    "#perks{margin:8px 0 0;padding-left:20px}"
    "#perks li{margin:4px 0}"
    "#site-footer{padding:14px 20px;text-align:center;font-size:13px;color:#5a645d}"
    "@media (max-width:640px){"
    "#quote-app{grid-template-columns:1fr;padding:14px;gap:14px}"
    "#site-header{padding:18px 14px}"
    "#quote-controls,#quote-card{padding:14px}}"
)

_SELECTOR_LINE = '  const buttons = document.querySelectorAll(".@@BUTTON_SELECTOR@@");'

_SCRIPT_TEMPLATE = """<script>
window.addEventListener("DOMContentLoaded", function () {
  const qty = document.getElementById("qty");
  const total = document.getElementById("quote-total");
  const detail = document.getElementById("quote-detail");
@@SELECTOR_LINE@@
  const render = () => {
    const active = document.querySelector(".@@CLASS@@[aria-pressed='true']");
    const seats = Math.max(1, Math.min(9, Number(qty.value) || 1));
    total.textContent = "$" + Number(active.dataset.price) * seats + "/mo";
    detail.textContent = seats + " seats - " + active.textContent;
  };
  buttons.forEach((button) => button.addEventListener("click", () => {
    document.querySelectorAll(".@@CLASS@@").forEach((other) => other.setAttribute("aria-pressed", String(other === button)));
    render();
  }));
  qty.addEventListener("input", render);
  render();
});
</script>"""

_PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@SITE@@ - Quote Builder</title>
@@SCRIPT@@
<style>@@STYLE@@</style>
</head>
<body>
<header id="site-header">
<h1 id="site-title">@@SITE@@</h1>
<p id="site-tagline">@@TAGLINE@@</p>
</header>
<main id="quote-app">
<section id="quote-controls" aria-labelledby="controls-title">
<h2 id="controls-title">Build your quote</h2>
<div id="plan-group" role="group" aria-labelledby="controls-title">
@@PLAN_BUTTONS@@
</div>
<label for="qty">Seats</label>
<input id="qty" type="number" min="1" max="9" step="1" value="@@INITIAL_QTY@@">
<output id="quote-total" role="status" aria-live="polite"></output>
<p id="quote-detail"></p>
</section>
<aside id="quote-card">
<h2 id="card-title">@@CARD_TITLE@@</h2>
<ul id="perks">
@@PERKS@@
</ul>
</aside>
</main>
<footer id="site-footer">@@SITE@@ - built for clear quotes and calm projects.</footer>
</body>
</html>"""

_PRESERVE_SELECTORS = [
    "#site-header",
    "#site-title",
    "#site-tagline",
    "#controls-title",
    "#quote-card",
    "#card-title",
    "#perks",
    "#site-footer",
]


def _escape(value: str) -> str:
    return html.escape(value, quote=True)


def _token_material(seed: int, index: int) -> bytes:
    return f"inkwell-pi-workload-v1:{seed}:{index}".encode("utf-8")


def _script(button_class: str, selector_class: str) -> str:
    line = _SELECTOR_LINE.replace("@@BUTTON_SELECTOR@@", selector_class)
    return (
        _SCRIPT_TEMPLATE
        .replace("@@SELECTOR_LINE@@", line)
        .replace("@@CLASS@@", button_class)
    )


def _page(
    *,
    site: str,
    tagline: str,
    card_title: str,
    perks: list[str],
    style: str,
    script: str,
    plans: list[dict[str, str]],
    initial_plan: str,
    initial_qty: int,
    button_class: str,
) -> str:
    buttons = []
    for plan in plans:
        pressed = "true" if plan["plan"] == initial_plan else "false"
        buttons.append(
            f'<button type="button" class="{button_class}" id="{plan["id"]}" '
            f'data-plan="{plan["plan"]}" data-price="{plan["price"]}" '
            f'aria-pressed="{pressed}">{_escape(plan["label"])}</button>'
        )
    perk_items = "\n".join(f"<li>{_escape(perk)}</li>" for perk in perks)
    return (
        _PAGE_TEMPLATE
        .replace("@@SITE@@", _escape(site))
        .replace("@@TAGLINE@@", _escape(tagline))
        .replace("@@CARD_TITLE@@", _escape(card_title))
        .replace("@@PERKS@@", perk_items)
        .replace("@@STYLE@@", style)
        .replace("@@SCRIPT@@", script)
        .replace("@@PLAN_BUTTONS@@", "\n".join(buttons))
        .replace("@@INITIAL_QTY@@", str(initial_qty))
    )


def _expected(spec_plan: dict[str, Any], qty: int) -> dict[str, str]:
    return {
        "total": f"${int(spec_plan['price']) * int(qty)}/mo",
        "detail": f"{qty} seats - {spec_plan['label']}",
    }


def _build_prompt(request: str) -> str:
    return (
        f"{request}\n\n"
        "Use read once on /workspace/index.html with limit: 15. Those lines contain both "
        "the wrong selector and the matching class used by the working selector. "
        "Correct only the wrong selector with one edit call, then report the fix in one sentence. "
        "Leave all other source unchanged.\n"
    )


def make_case(index: int, seed: int) -> Task:
    """Return a deterministic ``pi_html`` task for ``(index, seed)``."""
    if not isinstance(index, int) or isinstance(index, bool):
        raise TypeError("index must be an integer")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    material = _token_material(seed, index)
    rng = random.Random(int.from_bytes(hashlib.sha256(material).digest()[:16], "big"))

    site = rng.choice(_SITES)
    tagline = rng.choice(_TAGLINES)
    card_title = rng.choice(_CARD_TITLES)
    perks = rng.sample(_PERKS, 3)
    primary, background, border = rng.choice(_PALETTES)
    button_class, wrong_class = rng.choice(_CLASS_PAIRS)
    style = (
        _STYLE_TEMPLATE
        .replace("@PRIMARY@", primary)
        .replace("@BG@", background)
        .replace("@BORDER@", border)
        .replace("@CLASS@", button_class)
    )

    plans: list[dict[str, Any]] = []
    for key in _PLAN_KEYS:
        low, high = _PLAN_PRICES[key]
        price = rng.randint(low, high)
        label = rng.choice(_PLAN_LABELS[key])
        plans.append({
            "id": f"plan-{key}",
            "plan": key,
            "label": label,
            "price": price,
        })

    initial_plan = rng.choice(_PLAN_KEYS)
    initial_qty = rng.randint(1, 5)
    target_plan = rng.choice([key for key in _PLAN_KEYS if key != initial_plan])
    keyboard_plan = rng.choice([key for key in _PLAN_KEYS if key not in (initial_plan, target_plan)])
    target_qty = rng.choice([qty for qty in range(2, 10) if qty != initial_qty])
    keyboard_qty = rng.choice([qty for qty in range(1, 10) if qty != target_qty])

    reference_html = _page(
        site=site,
        tagline=tagline,
        card_title=card_title,
        perks=perks,
        style=style,
        script=_script(button_class, button_class),
        plans=plans,
        initial_plan=initial_plan,
        initial_qty=initial_qty,
        button_class=button_class,
    )
    broken_html = _page(
        site=site,
        tagline=tagline,
        card_title=card_title,
        perks=perks,
        style=style,
        script=_script(button_class, wrong_class),
        plans=plans,
        initial_plan=initial_plan,
        initial_qty=initial_qty,
        button_class=button_class,
    )

    initial_spec_plan = next(plan for plan in plans if plan["plan"] == initial_plan)
    request = (
        f"On the {site} quote builder, clicking a plan button does nothing. "
        f"The page opens on the {initial_spec_plan['label']} plan with {initial_qty} seats, "
        "but choosing another plan never changes which button is pressed and the quote never updates. "
        "Fix plan selection so clicking a plan updates aria-pressed and refreshes the total and detail."
    )
    prompt = _build_prompt(request)
    spec: dict[str, Any] = {
        "workspace_file": WORKSPACE_FILE,
        "viewports": [dict(viewport) for viewport in DEFAULT_VIEWPORTS],
        "preserve_selectors": list(_PRESERVE_SELECTORS),
        "preserve_tolerance_px": 4,
        "plans": plans,
        "selector_class": button_class,
        "wrong_selector_class": wrong_class,
        "button_selector": f".{button_class}",
        "broken_button_selector": f".{wrong_class}",
        "initial_plan": initial_plan,
        "initial_qty": initial_qty,
        "click_initial_plan": initial_plan,
        "target_plan": target_plan,
        "target_qty": target_qty,
        "keyboard_plan": keyboard_plan,
        "keyboard_qty": keyboard_qty,
        "expected": {
            "initial": _expected(initial_spec_plan, initial_qty),
        },
    }
    return Task(
        id=f"pi_html-{index:04d}-{(seed & 0xFFFFFFFFFFFFFFFF):016x}",
        family=FAMILY,
        index=index,
        seed=seed,
        prompt=prompt,
        broken_html=broken_html,
        reference_html=reference_html,
        request=request,
        spec=spec,
    )


def workspace_files(task: Task) -> dict[str, str]:
    """Initial workspace files for a ``pi_html`` task."""
    if task.family != FAMILY:
        raise ValueError(f"workspace_files expects a {FAMILY} task, got {task.family!r}")
    return {WORKSPACE_FILE: task.broken_html}


def extract_artifact(files: dict[str, str]) -> str:
    """Return the edited entry file from a workspace snapshot (or empty)."""
    value = files.get(WORKSPACE_FILE, "")
    return value if isinstance(value, str) else ""
