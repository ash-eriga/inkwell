"""Generated HTML-editing tasks.

Each task is generated fresh from a suite seed.  A task carries the page the
model sees, the user request, a private reference solution, and the oracle
specification used by the browser oracle.  The model only ever receives
``prompt``; the reference solution and oracle spec stay in the harness process.

Three families cover distinct edit types:

* ``filter_state``    - catalog filter state, count, empty state, keyboard
* ``form_validation`` - form validation, error accessibility, success state
* ``accordion_nav``   - disclosure state and roving/arrow keyboard navigation
"""

from __future__ import annotations

import hashlib
import html
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import ALL_FAMILIES, CANONICAL_FAMILIES, LEGACY_SUITE_FAMILIES

if TYPE_CHECKING:
    from .code_workload import CodeCase
    from .text_workloads import TextCase

FAMILIES = LEGACY_SUITE_FAMILIES

DEFAULT_VIEWPORTS = (
    {"name": "desktop", "width": 1280, "height": 800},
    {"name": "mobile", "width": 480, "height": 900},
)

CONTRACT_INSTRUCTIONS = (
    "You are editing one self-contained HTML page.\n"
    "Edit the page to satisfy the request. Return ONLY the complete corrected HTML "
    "document: start with `<!DOCTYPE html>` and end with `</html>`. "
    "Do not use Markdown fences. Do not add commentary before or after the document."
)


@dataclass(frozen=True)
class Task:
    """One generated evaluation task."""

    id: str
    family: str
    index: int
    seed: int
    prompt: str
    broken_html: str
    reference_html: str
    request: str
    spec: dict[str, Any] = field(default_factory=dict)
    text_case: TextCase | CodeCase | None = None

    def prompt_sha256(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()

    def public_dict(self) -> dict[str, Any]:
        """Fields that are safe to record in a receipt (no reference/oracle)."""
        return {
            "id": self.id,
            "family": self.family,
            "index": self.index,
            "seed": self.seed,
            "prompt_sha256": self.prompt_sha256(),
            "broken_sha256": hashlib.sha256(self.broken_html.encode("utf-8")).hexdigest(),
            "request_sha256": hashlib.sha256(self.request.encode("utf-8")).hexdigest(),
        }


def _escape(value: str) -> str:
    return html.escape(value, quote=True)


def _render(template: str, values: dict[str, Any]) -> str:
    out = template
    for key, value in values.items():
        out = out.replace(f"@@{key}@@", str(value))
    return out


def _seed_for(suite_seed: int, index: int, family: str) -> int:
    if family == "decode":
        domain = "inkwell-code-turn-v1"
    else:
        domain = "inkwell-real-turn-v1" if family in CANONICAL_FAMILIES else "inkwell-html-edit-v1"
    material = f"{domain}:{suite_seed}:{index}:{family}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def build_prompt(request: str, broken_html: str) -> str:
    return (
        f"{CONTRACT_INSTRUCTIONS}\n\n"
        f"REQUEST:\n{request}\n\n"
        f"CURRENT PAGE:\n{broken_html}"
    )


# ---------------------------------------------------------------------------
# Family 1: catalog filter state
# ---------------------------------------------------------------------------

_CATEGORY_POOL = [
    ("outdoors", "Outdoors"),
    ("books", "Books"),
    ("kitchen", "Kitchen"),
    ("audio", "Audio"),
    ("tools", "Tools"),
    ("games", "Games"),
    ("apparel", "Apparel"),
    ("lighting", "Lighting"),
]

_ADJECTIVES = [
    "Aurora", "Breeze", "Cedar", "Drift", "Ember", "Frost", "Grove", "Harbor",
    "Ivory", "Juniper", "Kestrel", "Lumen", "Maple", "Nimbus", "Opal", "Pebble",
    "Quartz", "Ripple", "Sable", "Thistle", "Umber", "Vesper", "Willow", "Zephyr",
]

_NOUNS = [
    "Lantern", "Backpack", "Kettle", "Headset", "Hammer", "Compass", "Journal",
    "Mug", "Speaker", "Trowel", "Mitt", "Puzzle", "Scarf", "Flashlight", "Notebook",
    "Bottle", "Level", "Tuner", "Planner", "Gloves", "Dice", "Candle", "Mat", "Case",
]

_EMPTY_TEXTS = [
    "No products match your filters.",
    "Nothing matches those filters yet.",
    "No items found for the current filters.",
]

_SITES = ["Northwind Supply", "Harbor Goods", "Maple & Co.", "Summit Outfitters", "Juniper Market"]


def _filter_html(
    *,
    token: str,
    site: str,
    categories: list[dict[str, str]],
    items: list[dict[str, str]],
    list_tag: str,
    layout: str,
    empty_text: str,
    script: str,
) -> str:
    item_tag = "li" if list_tag == "ul" else "div"
    role_attr = "" if list_tag == "ul" else ' role="list"'
    item_role = "" if list_tag == "ul" else ' role="listitem"'
    if layout == "grid":
        list_css = (
            "display:grid; grid-template-columns:repeat(auto-fill, minmax(180px, 1fr)); "
            "gap:14px; list-style:none; padding:0; margin:0;"
        )
    else:
        list_css = (
            "display:flex; flex-wrap:wrap; gap:14px; list-style:none; padding:0; margin:0;"
        )
    card_css = (
        "flex:1 1 180px; border:1px solid #d6d3cb; border-radius:10px; "
        "padding:12px; background:#fffdf8;"
        if layout == "flex"
        else "border:1px solid #d6d3cb; border-radius:10px; padding:12px; background:#fffdf8;"
    )
    options = ['<option value="all">All categories</option>'] + [
        f'<option value="{_escape(cat["slug"])}">{_escape(cat["label"])}</option>'
        for cat in categories
    ]
    cards = []
    for index, item in enumerate(items):
        cards.append(
            f'<{item_tag} id="{item["id"]}" class="product-card" data-name="{_escape(item["name"].lower())}" '
            f'data-category="{_escape(item["category"])}"{item_role}>'
            f'<h3>{_escape(item["name"])}</h3>'
            f'<p class="desc">A dependable {_escape(item["category"])} pick for everyday use.</p>'
            f'<span class="price">${item["price"]}</span>'
            f"</{item_tag}>"
        )
    total = len(items)
    return _render(
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@SITE@@ - Catalog</title>
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; color: #23211c; background: #f4f1e9; line-height: 1.45; }
  [hidden] { display: none !important; }
  #page-header { background: #26332b; color: #f7f4ec; padding: 14px 20px; }
  #page-header h1 { margin: 0 0 8px; font-size: 1.35rem; }
  #page-header nav { display: flex; flex-wrap: wrap; gap: 14px; }
  #page-header a { color: #d9e6d6; text-decoration: none; }
  #trust-banner { background: #e7dcc3; border-bottom: 1px solid #cdbf9f; padding: 9px 20px; font-size: 0.92rem; }
  .catalog-layout { display: flex; gap: 22px; max-width: 1120px; margin: 0 auto; padding: 18px 20px; align-items: flex-start; }
  .filters { width: 230px; flex: 0 0 230px; background: #fffdf8; border: 1px solid #d6d3cb; border-radius: 10px; padding: 14px; }
  .filters label { display: block; font-weight: 600; margin: 10px 0 4px; }
  .filters input, .filters select { width: 100%; padding: 8px; border: 1px solid #b9b3a6; border-radius: 6px; font: inherit; }
  #@@COUNT_ID@@ { margin: 12px 0; font-weight: 600; }
  #@@RESET_ID@@ { width: 100%; padding: 8px 10px; border: 1px solid #26332b; border-radius: 6px; background: #26332b; color: #fff; font: inherit; cursor: pointer; }
  #@@CATALOG_ID@@ { flex: 1 1 auto; min-width: 0; }
  #@@LIST_ID@@ { @@LIST_CSS@@ }
  .product-card { @@CARD_CSS@@ }
  .product-card h3 { margin: 0 0 6px; font-size: 1rem; }
  .product-card .desc { margin: 0 0 8px; font-size: 0.88rem; color: #55514a; }
  .product-card .price { font-weight: 700; }
  .empty-state { padding: 24px; text-align: center; border: 1px dashed #b9b3a6; border-radius: 10px; background: #fffdf8; }
  #page-footer { background: #26332b; color: #e7e4dc; padding: 14px 20px; font-size: 0.86rem; }
  @media (max-width: 700px) {
    .catalog-layout { display: block; padding: 14px; }
    .filters { width: 100%; flex: none; margin-bottom: 16px; }
  }
</style>
</head>
<body>
<header id="page-header">
  <h1>@@SITE@@</h1>
  <nav aria-label="Primary">
    <a href="#catalog">Catalog</a>
    <a href="#deals">Deals</a>
    <a href="#support">Support</a>
  </nav>
</header>
<div id="trust-banner">Free shipping on orders over $40. Spring catalog.</div>
<main class="catalog-layout">
  <aside class="filters" aria-label="Catalog filters">
    <label for="@@SEARCH_ID@@">Search products</label>
    <input id="@@SEARCH_ID@@" type="search" placeholder="Search by product name" autocomplete="off">
    <label for="@@CATEGORY_ID@@">Category</label>
    <select id="@@CATEGORY_ID@@">@@OPTIONS@@</select>
    <p id="@@COUNT_ID@@" role="status" aria-live="polite">Showing @@TOTAL@@ of @@TOTAL@@ items</p>
    <button id="@@RESET_ID@@" type="button">Clear filters</button>
  </aside>
  <section id="@@CATALOG_ID@@" aria-label="Products">
    <@@LIST_TAG@@ id="@@LIST_ID@@"@@ROLE_ATTR@@>
@@CARDS@@
    </@@LIST_TAG@@>
    <p id="@@EMPTY_ID@@" class="empty-state" hidden>@@EMPTY_TEXT@@</p>
  </section>
</main>
<footer id="page-footer">@@SITE@@ &middot; Questions? Visit the support desk.</footer>
<script>
@@SCRIPT@@
</script>
</body>
</html>
""",
        {
            "SITE": _escape(site),
            "LIST_CSS": list_css,
            "CARD_CSS": card_css,
            "SEARCH_ID": token + "-search",
            "CATEGORY_ID": token + "-category",
            "COUNT_ID": token + "-count",
            "RESET_ID": token + "-reset",
            "CATALOG_ID": token + "-catalog",
            "LIST_ID": token + "-list",
            "EMPTY_ID": token + "-empty",
            "TOTAL": total,
            "OPTIONS": "".join(options),
            "LIST_TAG": list_tag,
            "ROLE_ATTR": role_attr,
            "CARDS": "\n".join(cards),
            "EMPTY_TEXT": _escape(empty_text),
            "SCRIPT": script,
        },
    )


def _gen_filter(rng: random.Random, index: int, task_seed: int) -> Task:
    token = "t" + f"{rng.randrange(16**6):06x}"
    site = rng.choice(_SITES)
    categories = [dict(slug=s, label=label) for s, label in rng.sample(_CATEGORY_POOL, 3)]
    cat_slugs = [c["slug"] for c in categories]
    n_items = rng.randint(5, 9)
    nouns = rng.sample(_NOUNS, n_items)
    adjectives = rng.sample(_ADJECTIVES, n_items)
    items: list[dict[str, str]] = []
    for i in range(n_items):
        name = f"{adjectives[i]} {nouns[i]}"
        items.append(
            {
                "id": f"{token}-item-{i}",
                "name": name,
                "category": cat_slugs[i % len(cat_slugs)],
                "price": str(rng.choice([12, 15, 18, 24, 29, 35, 42, 48, 55, 67, 79])),
            }
        )
    list_tag = rng.choice(["ul", "div"])
    layout = rng.choice(["grid", "flex"])
    variant = rng.randrange(3)
    empty_text = _EMPTY_TEXTS[variant % len(_EMPTY_TEXTS)]

    search_id = f"{token}-search"
    category_id = f"{token}-category"
    count_id = f"{token}-count"
    reset_id = f"{token}-reset"
    empty_id = f"{token}-empty"
    list_id = f"{token}-list"

    def expected(query: str, cat: str) -> list[str]:
        q = query.strip().lower()
        out = []
        for item in items:
            if (cat == "all" or item["category"] == cat) and (q == "" or q in item["name"].lower()):
                out.append(item["id"])
        return out

    chosen = items[rng.randrange(len(items))]
    noun = chosen["name"].split()[1]
    search_query = "  " + (noun.lower() if rng.random() < 0.5 else noun.upper()) + "  "
    search_expected = expected(search_query, "all")
    if not search_expected:
        raise AssertionError("generator produced an empty search expectation")

    cat_counts = {slug: sum(1 for it in items if it["category"] == slug) for slug in cat_slugs}
    cat_value = max(cat_slugs, key=lambda s: (cat_counts[s], rng.random()))
    category_expected = expected("", cat_value)

    in_cat = [it for it in items if it["category"] == cat_value]
    combined_item = in_cat[0]
    combined_noun = combined_item["name"].split()[1]
    combined_query = combined_noun.swapcase()
    combined_expected = expected(combined_query, cat_value)

    nomatch_query = f"zz-no-such-product-{token}"

    vars_map = {
        "SEARCH_ID": search_id,
        "CATEGORY_ID": category_id,
        "COUNT_ID": count_id,
        "RESET_ID": reset_id,
        "EMPTY_ID": empty_id,
        "LIST_ID": list_id,
    }
    reference_script = _render(
        """(function () {
  var search = document.getElementById("@@SEARCH_ID@@");
  var category = document.getElementById("@@CATEGORY_ID@@");
  var count = document.getElementById("@@COUNT_ID@@");
  var empty = document.getElementById("@@EMPTY_ID@@");
  var reset = document.getElementById("@@RESET_ID@@");
  var list = document.getElementById("@@LIST_ID@@");
  var items = Array.prototype.slice.call(list.children);
  function applyFilters() {
    var query = search.value.trim().toLowerCase();
    var categoryValue = category.value;
    var visible = 0;
    items.forEach(function (item) {
      var name = item.getAttribute("data-name").toLowerCase();
      var matches = (categoryValue === "all" || item.getAttribute("data-category") === categoryValue)
        && (query === "" || name.indexOf(query) !== -1);
      item.hidden = !matches;
      item.style.display = matches ? "" : "none";
      if (matches) { visible += 1; }
    });
    count.textContent = "Showing " + visible + " of " + items.length + " items";
    empty.hidden = visible !== 0;
  }
  search.addEventListener("input", applyFilters);
  category.addEventListener("change", applyFilters);
  search.addEventListener("keydown", function (event) {
    if (event.key === "Escape") {
      search.value = "";
      applyFilters();
      event.preventDefault();
    }
  });
  reset.addEventListener("click", function () {
    search.value = "";
    category.value = "all";
    applyFilters();
    search.focus();
  });
  applyFilters();
})();""",
        vars_map,
    )

    if variant == 0:
        broken_script = _render(
            """(function () {
  var search = document.getElementById("@@SEARCH_ID@@");
  var category = document.getElementById("@@CATEGORY_ID@@");
  var count = document.getElementById("@@COUNT_ID@@");
  var empty = document.getElementById("@@EMPTY_ID@@");
  var reset = document.getElementById("@@RESET_ID@@");
  var list = document.getElementById("@@LIST_ID@@");
  var items = Array.prototype.slice.call(list.children);
  function applyFilters() {
    items.forEach(function (item) {
      var matches = category.value === "all" || item.getAttribute("data-category") === category.value;
      item.hidden = !matches;
      item.style.display = matches ? "" : "none";
    });
  }
  category.addEventListener("change", applyFilters);
  reset.addEventListener("click", function () {
    category.value = "all";
    applyFilters();
  });
  applyFilters();
})();""",
            vars_map,
        )
    elif variant == 1:
        broken_script = _render(
            """(function () {
  var search = document.getElementById("@@SEARCH_ID@@");
  var category = document.getElementById("@@CATEGORY_ID@@");
  var count = document.getElementById("@@COUNT_ID@@");
  var empty = document.getElementById("@@EMPTY_ID@@");
  var reset = document.getElementById("@@RESET_ID@@");
  var list = document.getElementById("@@LIST_ID@@");
  var items = Array.prototype.slice.call(list.children);
  function applyFilters() {
    var query = search.value.toLowerCase();
    items.forEach(function (item) {
      var matches = query === "" || item.getAttribute("data-name").toLowerCase().indexOf(query) !== -1;
      item.hidden = !matches;
      item.style.display = matches ? "" : "none";
    });
  }
  search.addEventListener("input", applyFilters);
  reset.addEventListener("click", function () {
    search.value = "";
    applyFilters();
  });
  applyFilters();
})();""",
            vars_map,
        )
    else:
        broken_script = _render(
            """(function () {
  var search = document.getElementById("@@SEARCH_ID@@");
  var category = document.getElementById("@@CATEGORY_ID@@");
  var count = document.getElementById("@@COUNT_ID@@");
  var empty = document.getElementById("@@EMPTY_ID@@");
  var reset = document.getElementById("@@RESET_ID@@");
  var list = document.getElementById("@@LIST_ID@@");
  var items = Array.prototype.slice.call(list.children);
  function applyFilters() {
    var query = search.value;
    items.forEach(function (item) {
      var categoryMatch = category.value === "all" || item.getAttribute("data-category") === category.value;
      var queryMatch = query === "" || item.getAttribute("data-name").indexOf(query) !== -1;
      var matches = categoryMatch && queryMatch;
      item.hidden = !matches;
      item.style.display = matches ? "" : "none";
    });
    count.textContent = "Showing " + items.length + " of " + items.length + " items";
  }
  search.addEventListener("input", applyFilters);
  category.addEventListener("change", applyFilters);
  reset.addEventListener("click", function () {
    search.value = "";
    category.value = "all";
    applyFilters();
  });
  applyFilters();
})();""",
            vars_map,
        )

    def make_html(script: str) -> str:
        return _filter_html(
            token=token,
            site=site,
            categories=categories,
            items=items,
            list_tag=list_tag,
            layout=layout,
            empty_text=empty_text,
            script=script,
        )

    broken_html = make_html(broken_script)
    reference_html = make_html(reference_script)
    request = (
        f"This catalog page's product filter is broken. Fix it with JavaScript so that:\n"
        f"- Products are filtered by a case-insensitive, trimmed substring match on the product name "
        f"AND by the selected category (the \"All categories\" option shows every category).\n"
        f"- Every change recomputes which products are visible, updates the status text to exactly "
        f"\"Showing V of T items\" (V visible, T total), and shows the empty-state paragraph exactly "
        f"when V is 0 (with its existing message text), hiding it otherwise.\n"
        f"- The \"Clear filters\" button clears both controls and restores all products.\n"
        f"- Pressing Escape while the search box is focused clears the search text and restores the "
        f"list while keeping focus in the search box.\n"
        f"- Keyboard navigation is preserved: Tab from the search box reaches the category select, "
        f"then the Clear filters button; the status stays a polite live region.\n"
        f"- Preserve all other content, styling, and layout."
    )
    prompt = build_prompt(request, broken_html)
    spec = {
        "family": "filter_state",
        "token": token,
        "viewports": [dict(v) for v in DEFAULT_VIEWPORTS],
        "preserve_selectors": ["#page-header", "#trust-banner", "#page-footer"],
        "preserve_tolerance_px": 4,
        "items": [
            {"id": it["id"], "name": it["name"], "category": it["category"]} for it in items
        ],
        "total": n_items,
        "empty_text": empty_text,
        "search_id": search_id,
        "category_id": category_id,
        "count_id": count_id,
        "reset_id": reset_id,
        "empty_id": empty_id,
        "list_id": list_id,
        "search_query": search_query,
        "search_expected": search_expected,
        "category_value": cat_value,
        "category_expected": category_expected,
        "combined_query": combined_query,
        "combined_category": cat_value,
        "combined_expected": combined_expected,
        "nomatch_query": nomatch_query,
    }
    return Task(
        id=f"html-edit-{index:03d}-filter_state-{task_seed & 0xFFFFFFFF:08x}",
        family="filter_state",
        index=index,
        seed=task_seed,
        prompt=prompt,
        broken_html=broken_html,
        reference_html=reference_html,
        request=request,
        spec=spec,
    )


# ---------------------------------------------------------------------------
# Family 2: form validation
# ---------------------------------------------------------------------------

_FORM_FIELD_META = {
    "name": {"label": "Full name", "type": "text", "autocomplete": "name"},
    "email": {"label": "Email address", "type": "email", "autocomplete": "email"},
    "age": {"label": "Age", "type": "number", "autocomplete": "off"},
}

_VALID_NAMES = [
    "Ada Lovelace", "Grace Hopper", "Alan Turing", "Katherine Johnson", "Linus Torvalds",
]


def _form_html(
    *,
    token: str,
    site: str,
    field_order: list[str],
    layout: str,
    min_age: int,
    script: str,
) -> str:
    field_html = []
    for key in field_order:
        meta = _FORM_FIELD_META[key]
        fid = f"{key}-{token}"
        err = f"{key}-error-{token}"
        attrs = f'type="{meta["type"]}" autocomplete="{meta["autocomplete"]}"'
        if key == "age":
            attrs += f' min="{min_age}" max="120"'
        field_html.append(
            f'<div class="field" data-field="{key}">'
            f'<label for="{fid}">{_escape(meta["label"])}</label>'
            f'<input id="{fid}" name="{key}" {attrs}>'
            f'<p class="error" id="{err}" role="alert" hidden></p>'
            f"</div>"
        )
    form_css = (
        ".form-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px; }"
        if layout == "two-column"
        else ".form-grid { display: block; }"
    )
    mobile_css = (
        "@media (max-width: 700px) { .form-grid { display: block; } .field { margin-bottom: 12px; } }"
    )
    return _render(
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@SITE@@ - Sign up</title>
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; color: #22201d; background: #f3f0e8; line-height: 1.45; }
  [hidden] { display: none !important; }
  #page-header { background: #2d2b42; color: #f4f2ff; padding: 14px 20px; }
  #page-header h1 { margin: 0 0 8px; font-size: 1.35rem; }
  #page-header nav { display: flex; flex-wrap: wrap; gap: 14px; }
  #page-header a { color: #cfc9ff; text-decoration: none; }
  #trust-banner { background: #e5e0f4; border-bottom: 1px solid #c7bfe4; padding: 9px 20px; font-size: 0.92rem; }
  main { max-width: 760px; margin: 0 auto; padding: 20px; }
  .panel { background: #fffdf9; border: 1px solid #d6d1c4; border-radius: 12px; padding: 20px; }
  h2 { margin-top: 0; font-size: 1.25rem; }
  @@FORM_CSS@@
  .field { margin-bottom: 14px; }
  .field label { display: block; font-weight: 600; margin-bottom: 4px; }
  .field input { width: 100%; padding: 9px; border: 1px solid #b8b1a3; border-radius: 6px; font: inherit; }
  .field input[aria-invalid="true"] { border-color: #a12a1f; }
  .error { color: #a12a1f; margin: 5px 0 0; font-size: 0.88rem; }
  button { padding: 10px 16px; border: 1px solid #2d2b42; border-radius: 6px; background: #2d2b42; color: #fff; font: inherit; cursor: pointer; }
  #@@STATUS_ID@@ { margin: 14px 0 0; min-height: 1.3em; font-weight: 600; }
  #page-footer { margin-top: 22px; background: #2d2b42; color: #e8e5f5; padding: 14px 20px; font-size: 0.86rem; }
  @@MOBILE_CSS@@
</style>
</head>
<body>
<header id="page-header">
  <h1>@@SITE@@</h1>
  <nav aria-label="Primary">
    <a href="#signup">Sign up</a>
    <a href="#faq">FAQ</a>
    <a href="#contact">Contact</a>
  </nav>
</header>
<div id="trust-banner">We only send one helpful update each month.</div>
<main>
  <section class="panel" aria-labelledby="signup-title">
    <h2 id="signup-title">Join the mailing list</h2>
    <form id="@@FORM_ID@@" novalidate>
      <div class="form-grid">
@@FIELDS@@
      </div>
      <button id="@@SUBMIT_ID@@" type="submit">Sign up</button>
      <p id="@@STATUS_ID@@" role="status" aria-live="polite"></p>
    </form>
  </section>
</main>
<footer id="page-footer">@@SITE@@ &middot; You can leave the list at any time.</footer>
<script>
@@SCRIPT@@
</script>
</body>
</html>
""",
        {
            "SITE": _escape(site),
            "FORM_CSS": form_css,
            "MOBILE_CSS": mobile_css,
            "FORM_ID": f"form-{token}",
            "SUBMIT_ID": f"submit-{token}",
            "STATUS_ID": f"status-{token}",
            "FIELDS": "\n".join(field_html),
            "SCRIPT": script,
        },
    )


def _gen_form(rng: random.Random, index: int, task_seed: int) -> Task:
    token = "t" + f"{rng.randrange(16**6):06x}"
    site = rng.choice(["Cedar Letter", "Moss & Ink", "Quiet Dispatch", "Harbor Notes", "Paper Finch"])
    field_order = ["name", "email", "age"]
    rng.shuffle(field_order)
    layout = rng.choice(["single", "two-column"])
    min_name = rng.choice([3, 4])
    min_age = rng.choice([16, 18, 21])
    valid_name = rng.choice(_VALID_NAMES)
    slug = valid_name.lower().replace(" ", ".")
    valid_email = f"{slug}@example.test"
    valid_age = min_age + rng.randint(1, 20)
    form_id = f"form-{token}"
    submit_id = f"submit-{token}"
    status_id = f"status-{token}"
    ids = {key: f"{key}-{token}" for key in ("name", "email", "age")}
    error_ids = {key: f"{key}-error-{token}" for key in ("name", "email", "age")}
    vars_map: dict[str, Any] = {
        "FORM_ID": form_id,
        "SUBMIT_ID": submit_id,
        "STATUS_ID": status_id,
        "NAME_ID": ids["name"],
        "EMAIL_ID": ids["email"],
        "AGE_ID": ids["age"],
        "NAME_ERROR": error_ids["name"],
        "EMAIL_ERROR": error_ids["email"],
        "AGE_ERROR": error_ids["age"],
        "MIN_NAME": min_name,
        "MIN_AGE": min_age,
        "ORDER_JS": ",\n    ".join(
            f'{{ key: "{key}", input: {key}Input, error: {key}Error }}'
            for key in field_order
        ),
    }
    reference_script = _render(
        """(function () {
  var form = document.getElementById("@@FORM_ID@@");
  var nameInput = document.getElementById("@@NAME_ID@@");
  var emailInput = document.getElementById("@@EMAIL_ID@@");
  var ageInput = document.getElementById("@@AGE_ID@@");
  var nameError = document.getElementById("@@NAME_ERROR@@");
  var emailError = document.getElementById("@@EMAIL_ERROR@@");
  var ageError = document.getElementById("@@AGE_ERROR@@");
  var status = document.getElementById("@@STATUS_ID@@");
  var order = [
    @@ORDER_JS@@
  ];
  function setError(field, message) {
    field.error.textContent = message || "";
    field.error.hidden = !message;
    if (message) {
      field.input.setAttribute("aria-invalid", "true");
      field.input.setAttribute("aria-describedby", field.error.id);
    } else {
      field.input.removeAttribute("aria-invalid");
      field.input.removeAttribute("aria-describedby");
    }
  }
  form.addEventListener("submit", function (event) {
    event.preventDefault();
    var name = nameInput.value.trim();
    var email = emailInput.value.trim();
    var ageRaw = ageInput.value.trim();
    var errors = {};
    if (name.length < @@MIN_NAME@@) {
      errors.name = "Name must be at least @@MIN_NAME@@ characters.";
    }
    if (!/^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$/.test(email)) {
      errors.email = "Enter an email address with a local part, @, and a domain with a dot.";
    }
    if (!/^\\d+$/.test(ageRaw) || Number(ageRaw) < @@MIN_AGE@@ || Number(ageRaw) > 120) {
      errors.age = "Age must be a whole number from @@MIN_AGE@@ through 120.";
    }
    var firstInvalid = null;
    order.forEach(function (field) {
      var message = errors[field.key];
      setError(field, message);
      if (message && !firstInvalid) {
        firstInvalid = field;
      }
    });
    status.textContent = "";
    if (firstInvalid) {
      firstInvalid.input.focus();
      return;
    }
    status.textContent = "Thank you, " + name + "!";
    form.reset();
  });
})();""",
        vars_map,
    )
    variant = rng.randrange(3)
    if variant == 0:
        broken_script = _render(
            """(function () {
  var form = document.getElementById("@@FORM_ID@@");
  var nameInput = document.getElementById("@@NAME_ID@@");
  var status = document.getElementById("@@STATUS_ID@@");
  form.addEventListener("submit", function (event) {
    event.preventDefault();
    status.textContent = "Thank you, " + nameInput.value.trim() + "!";
  });
})();""",
            vars_map,
        )
    elif variant == 1:
        broken_script = _render(
            """(function () {
  var form = document.getElementById("@@FORM_ID@@");
  var nameInput = document.getElementById("@@NAME_ID@@");
  var emailInput = document.getElementById("@@EMAIL_ID@@");
  var nameError = document.getElementById("@@NAME_ERROR@@");
  var emailError = document.getElementById("@@EMAIL_ERROR@@");
  var status = document.getElementById("@@STATUS_ID@@");
  form.addEventListener("submit", function (event) {
    event.preventDefault();
    var name = nameInput.value.trim();
    var email = emailInput.value.trim();
    nameError.hidden = name.length >= @@MIN_NAME@@;
    nameError.textContent = nameError.hidden ? "" : "Required.";
    emailError.hidden = email.indexOf("@") !== -1;
    emailError.textContent = emailError.hidden ? "" : "Bad email.";
    var ageError = null;
    if (!nameError.hidden || !emailError.hidden) {
      return;
    }
    status.textContent = "Thank you, " + name + "!";
    form.reset();
  });
})();""",
            vars_map,
        )
    else:
        broken_script = _render(
            """(function () {
  var form = document.getElementById("@@FORM_ID@@");
  var nameInput = document.getElementById("@@NAME_ID@@");
  var emailInput = document.getElementById("@@EMAIL_ID@@");
  var ageInput = document.getElementById("@@AGE_ID@@");
  var nameError = document.getElementById("@@NAME_ERROR@@");
  var emailError = document.getElementById("@@EMAIL_ERROR@@");
  var ageError = document.getElementById("@@AGE_ERROR@@");
  var status = document.getElementById("@@STATUS_ID@@");
  form.addEventListener("submit", function (event) {
    event.preventDefault();
    var name = nameInput.value.trim();
    var email = emailInput.value.trim();
    var ageRaw = ageInput.value.trim();
    nameError.hidden = name.length >= @@MIN_NAME@@;
    emailError.hidden = email.indexOf("@") !== -1;
    ageError.hidden = ageRaw !== "" && Number(ageRaw) >= @@MIN_AGE@@;
    if (!nameError.hidden || !emailError.hidden || !ageError.hidden) {
      status.textContent = "Please fix the errors.";
      return;
    }
    status.textContent = "Thank you, " + name + "!";
    form.reset();
  });
})();""",
            vars_map,
        )

    def make_html(script: str) -> str:
        return _form_html(
            token=token,
            site=site,
            field_order=field_order,
            layout=layout,
            min_age=min_age,
            script=script,
        )

    broken_html = make_html(broken_script)
    reference_html = make_html(reference_script)
    request = (
        f"This page has a mailing-list sign-up form whose validation is broken. Fix the form's "
        f"submit behavior in JavaScript so that:\n"
        f"- Name is valid when its trimmed value has at least {min_name} characters.\n"
        f"- Email is valid when its trimmed value matches a simple address with a local part, an "
        f"\"@\", and a domain containing a dot (no spaces).\n"
        f"- Age is valid when its trimmed value is a whole number from {min_age} through 120 inclusive.\n"
        f"- On submit, when one or more fields are invalid: block submission, show a non-empty error "
        f"message in each invalid field's existing error element, set aria-invalid=\"true\" and "
        f"aria-describedby to that error element's id on each invalid field, hide/clear the error "
        f"element and remove aria-invalid and aria-describedby on valid fields, move focus to the "
        f"first invalid field in document order, and do not show a success message.\n"
        f"- When every field is valid: hide/clear all errors, remove aria-invalid and "
        f"aria-describedby, clear the inputs, and show exactly \"Thank you, NAME!\" in the status "
        f"element, where NAME is the trimmed name value.\n"
        f"- Keep mouse and keyboard submission working: the submit button is reachable by Tab, and "
        f"Enter activates the focused submit button.\n"
        f"- Preserve all other content, styling, and layout."
    )
    prompt = build_prompt(request, broken_html)

    def dom_order(keys: list[str]) -> list[str]:
        return [k for k in field_order if k in keys]

    spec = {
        "family": "form_validation",
        "token": token,
        "viewports": [dict(v) for v in DEFAULT_VIEWPORTS],
        "preserve_selectors": ["#page-header", "#trust-banner", "#page-footer"],
        "preserve_tolerance_px": 4,
        "form_id": form_id,
        "submit_id": submit_id,
        "status_id": status_id,
        "min_name": min_name,
        "min_age": min_age,
        "fields": [
            {
                "key": key,
                "id": ids[key],
                "error_id": error_ids[key],
                "label": _FORM_FIELD_META[key]["label"],
            }
            for key in field_order
        ],
        "valid": {"name": valid_name, "email": valid_email, "age": str(valid_age)},
        "success_text": f"Thank you, {valid_name}!",
        "scenarios": {
            "all_invalid": {
                "values": {"name": "", "email": "", "age": ""},
                "expected_invalid": dom_order(["name", "email", "age"]),
                "first_invalid": dom_order(["name", "email", "age"])[0],
            },
            "partial_email": {
                "values": {"name": valid_name, "email": "not-an-email", "age": str(valid_age)},
                "expected_invalid": ["email"],
                "first_invalid": "email",
            },
            "two_invalid": {
                "values": {"name": "Al", "email": valid_email, "age": str(min_age - 1)},
                "expected_invalid": dom_order(["name", "age"]),
                "first_invalid": dom_order(["name", "age"])[0],
            },
        },
    }
    return Task(
        id=f"html-edit-{index:03d}-form_validation-{task_seed & 0xFFFFFFFF:08x}",
        family="form_validation",
        index=index,
        seed=task_seed,
        prompt=prompt,
        broken_html=broken_html,
        reference_html=reference_html,
        request=request,
        spec=spec,
    )


# ---------------------------------------------------------------------------
# Family 3: accordion state and keyboard navigation
# ---------------------------------------------------------------------------

_QUESTIONS = [
    ("How do returns work?", "Start a return from the order page within 30 days."),
    ("When will my order ship?", "Orders placed before noon ship the same business day."),
    ("Do you ship internationally?", "Yes, to most countries; duties are calculated at checkout."),
    ("How do I change my password?", "Open account settings and choose Change password."),
    ("Where can I find my invoice?", "Invoices are available in the order history panel."),
    ("Can I pause a subscription?", "Yes, pause any time from the subscription overview."),
]


def _accordion_html(
    *,
    token: str,
    site: str,
    items: list[dict[str, Any]],
    initial_open: int,
    theme: str,
    script: str,
) -> str:
    rows = []
    for i, item in enumerate(items):
        expanded = "true" if i == initial_open else "false"
        hidden = "" if i == initial_open else " hidden"
        rows.append(
            '<div class="accordion-item">'
            f'<h3 class="accordion-heading"><button type="button" id="{item["trigger_id"]}" '
            f'class="accordion-trigger" aria-expanded="{expanded}" aria-controls="{item["panel_id"]}">'
            f'{_escape(item["question"])}</button></h3>'
            f'<div id="{item["panel_id"]}" class="accordion-panel" role="region" '
            f'aria-labelledby="{item["trigger_id"]}"{hidden}><p>{_escape(item["answer"])}</p></div>'
            "</div>"
        )
    palette = {
        "warm": ("#f5efe2", "#2f2a22", "#fffaf0", "#c9b79a"),
        "cool": ("#eef2f7", "#1f2a36", "#ffffff", "#b7c4d3"),
        "green": ("#eef3ec", "#203025", "#fbfdf9", "#b3c5b5"),
    }[theme]
    bg, fg, card, border = palette
    return _render(
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@@SITE@@ - FAQ</title>
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; color: @@FG@@; background: @@BG@@; line-height: 1.45; }
  [hidden] { display: none !important; }
  #page-header { background: @@FG@@; color: @@BG@@; padding: 14px 20px; }
  #page-header h1 { margin: 0 0 8px; font-size: 1.35rem; }
  #page-header nav { display: flex; flex-wrap: wrap; gap: 14px; }
  #page-header a { color: @@BG@@; text-decoration: none; }
  #trust-banner { background: @@CARD@@; border-bottom: 1px solid @@BORDER@@; padding: 9px 20px; font-size: 0.92rem; }
  main { max-width: 820px; margin: 0 auto; padding: 20px; }
  #help-note-@@TOKEN@@ { color: #5a554c; font-size: 0.92rem; margin-bottom: 14px; }
  .accordion { border: 1px solid @@BORDER@@; border-radius: 12px; overflow: hidden; background: @@CARD@@; }
  .accordion-item + .accordion-item { border-top: 1px solid @@BORDER@@; }
  .accordion-heading { margin: 0; }
  .accordion-trigger { width: 100%; text-align: left; padding: 14px 16px; border: 0; background: transparent; font: inherit; font-weight: 600; cursor: pointer; color: inherit; }
  .accordion-trigger:focus-visible { outline: 3px solid #6b7fd7; outline-offset: -3px; }
  .accordion-panel { padding: 0 16px 14px; }
  .accordion-panel p { margin: 0; }
  #page-footer { margin-top: 22px; background: @@FG@@; color: @@BG@@; padding: 14px 20px; font-size: 0.86rem; }
  @media (max-width: 700px) { main { padding: 14px; } }
</style>
</head>
<body>
<header id="page-header">
  <h1>@@SITE@@</h1>
  <nav aria-label="Primary">
    <a href="#faq">FAQ</a>
    <a href="#orders">Orders</a>
    <a href="#contact">Contact</a>
  </nav>
</header>
<div id="trust-banner">Answers to the questions we hear most often.</div>
<main>
  <section id="faq-@@TOKEN@@" aria-labelledby="faq-title">
    <h2 id="faq-title">Frequently asked questions</h2>
    <p id="help-note-@@TOKEN@@">Use the questions below to find quick answers.</p>
    <div class="accordion" id="accordion-@@TOKEN@@">
@@ROWS@@
    </div>
  </section>
</main>
<footer id="page-footer">@@SITE@@ &middot; Still stuck? Contact support.</footer>
<script>
@@SCRIPT@@
</script>
</body>
</html>
""",
        {
            "SITE": _escape(site),
            "BG": bg,
            "FG": fg,
            "CARD": card,
            "BORDER": border,
            "TOKEN": token,
            "ROWS": "\n".join(rows),
            "SCRIPT": script,
        },
    )


def _gen_accordion(rng: random.Random, index: int, task_seed: int) -> Task:
    token = "t" + f"{rng.randrange(16**6):06x}"
    site = rng.choice(["Harbor Help", "Cedar Support", "Juniper Desk", "Maple Answers", "Northwind FAQ"])
    n = rng.randint(3, 5)
    chosen = rng.sample(_QUESTIONS, n)
    initial_open = rng.randrange(n)
    theme = rng.choice(["warm", "cool", "green"])
    items = []
    for i, (question, answer) in enumerate(chosen):
        items.append(
            {
                "trigger_id": f"trigger-{i}-{token}",
                "panel_id": f"panel-{i}-{token}",
                "question": question,
                "answer": answer,
            }
        )
    vars_map: dict[str, Any] = {
        "TRIGGER_IDS": json_dumps([it["trigger_id"] for it in items]),
        "PANEL_IDS": json_dumps([it["panel_id"] for it in items]),
        "INITIAL_OPEN": initial_open,
    }
    reference_script = _render(
        """(function () {
  var triggers = @@TRIGGER_IDS@@.map(function (id) { return document.getElementById(id); });
  var panels = @@PANEL_IDS@@.map(function (id) { return document.getElementById(id); });
  function setOpen(openIndex) {
    triggers.forEach(function (trigger, i) {
      var open = i === openIndex;
      trigger.setAttribute("aria-expanded", open ? "true" : "false");
      panels[i].hidden = !open;
    });
  }
  triggers.forEach(function (trigger, i) {
    trigger.addEventListener("click", function () {
      var isOpen = trigger.getAttribute("aria-expanded") === "true";
      setOpen(isOpen ? -1 : i);
    });
    trigger.addEventListener("keydown", function (event) {
      var count = triggers.length;
      if (event.key === "ArrowDown") {
        event.preventDefault();
        triggers[(i + 1) % count].focus();
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        triggers[(i - 1 + count) % count].focus();
      } else if (event.key === "Home") {
        event.preventDefault();
        triggers[0].focus();
      } else if (event.key === "End") {
        event.preventDefault();
        triggers[count - 1].focus();
      }
    });
  });
  setOpen(@@INITIAL_OPEN@@);
})();""",
        vars_map,
    )
    broken_script = _render(
        """(function () {
  var triggers = @@TRIGGER_IDS@@.map(function (id) { return document.getElementById(id); });
  var panels = @@PANEL_IDS@@.map(function (id) { return document.getElementById(id); });
  triggers.forEach(function (trigger, i) {
    trigger.addEventListener("click", function () {
      panels[i].hidden = !panels[i].hidden;
    });
    trigger.addEventListener("keydown", function (event) {
      if (event.key === " ") {
        panels[i].hidden = !panels[i].hidden;
      }
    });
  });
})();""",
        vars_map,
    )

    broken_html = _accordion_html(
        token=token,
        site=site,
        items=items,
        initial_open=-1,
        theme=theme,
        script=broken_script,
    )
    reference_html = _accordion_html(
        token=token,
        site=site,
        items=items,
        initial_open=initial_open,
        theme=theme,
        script=reference_script,
    )
    initial_question = items[initial_open]["question"]
    request = (
        f"Fix the FAQ accordion's disclosure state and keyboard navigation:\n"
        f"- At most one panel may be open at a time. Initially the panel for \"{initial_question}\" "
        f"must be open with its trigger aria-expanded=\"true\" and its panel visible; every other "
        f"trigger must have aria-expanded=\"false\" and its panel hidden/not visible.\n"
        f"- Clicking or activating a collapsed trigger (Enter or Space) opens its panel and closes "
        f"any other open panel. Activating an already open trigger closes it, leaving all panels "
        f"closed. Collapsed panels must not be visible.\n"
        f"- While focus is on a trigger: ArrowDown moves focus to the next trigger (wrapping from "
        f"last to first), ArrowUp moves focus to the previous trigger (wrapping from first to last), "
        f"Home moves focus to the first trigger, and End moves focus to the last trigger; these "
        f"navigation keys must not change which panel is open. Enter and Space toggle the focused "
        f"trigger exactly once.\n"
        f"- Keep triggers as real buttons reachable by Tab, and preserve all other content, "
        f"styling, and layout."
    )
    prompt = build_prompt(request, broken_html)
    spec = {
        "family": "accordion_nav",
        "token": token,
        "viewports": [dict(v) for v in DEFAULT_VIEWPORTS],
        "preserve_selectors": [
            "#page-header",
            "#trust-banner",
            f"#help-note-{token}",
            "#page-footer",
        ],
        "preserve_tolerance_px": 4,
        "triggers": [it["trigger_id"] for it in items],
        "panels": [it["panel_id"] for it in items],
        "initial_open": initial_open,
    }
    return Task(
        id=f"html-edit-{index:03d}-accordion_nav-{task_seed & 0xFFFFFFFF:08x}",
        family="accordion_nav",
        index=index,
        seed=task_seed,
        prompt=prompt,
        broken_html=broken_html,
        reference_html=reference_html,
        request=request,
        spec=spec,
    )


def json_dumps(value: Any) -> str:
    import json

    return json.dumps(value)


def generate_task(suite_seed: int, index: int, family: str | None = None,
                  families: list[str] | None = None) -> Task:
    """Generate one task deterministically from the suite seed and index."""
    fam_list = list(families) if families else list(FAMILIES)
    if family is None:
        family = fam_list[index % len(fam_list)]
    if family not in ALL_FAMILIES:
        raise ValueError(f"unknown task family: {family}")
    task_seed = _seed_for(suite_seed, index, family)
    if family == "pi_html":
        from .pi_workload import make_case

        return make_case(index, task_seed)
    if family in ("decode", "prefill"):
        if family == "decode":
            from .code_workload import make_case as make_code_case

            case = make_code_case(task_seed)
        else:
            from .text_workloads import make_case as make_text_case

            case = make_text_case(family, task_seed)
        return Task(f"{family}-{index:04d}-{task_seed:016x}", family, index, task_seed,
                    case.prompt, "", "", case.prompt, text_case=case)
    rng = random.Random(task_seed)
    if family == "filter_state":
        return _gen_filter(rng, index, task_seed)
    if family == "form_validation":
        return _gen_form(rng, index, task_seed)
    if family == "accordion_nav":
        return _gen_accordion(rng, index, task_seed)
    raise ValueError(f"unhandled family: {family}")


def generate_tasks(suite_seed: int, count: int, families: list[str] | None = None) -> list[Task]:
    """Generate a deterministic suite covering the requested families in order."""
    fam_list = list(families) if families else list(FAMILIES)
    if not fam_list:
        raise ValueError("families must not be empty")
    if count <= 0:
        raise ValueError("count must be positive")
    for fam in fam_list:
        if fam not in ALL_FAMILIES:
            raise ValueError(f"unknown task family: {fam}")
    return [
        generate_task(suite_seed, index, family=fam_list[index % len(fam_list)], families=fam_list)
        for index in range(count)
    ]
