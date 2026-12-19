#!/usr/bin/env node
"use strict";

/*
 * Browser oracle driver.
 *
 * Reads one JSON job on stdin and writes one JSON result on stdout.  Every
 * candidate HTML is rendered in a fresh offline browser context with all
 * network requests aborted.  Assertions run from a CDP isolated world so page
 * scripts cannot monkey-patch the oracle's DOM helpers; user interactions are
 * driven with real Playwright mouse/keyboard input.
 */

const fs = require("fs");

function loadPlaywright() {
  const candidates = [
    process.env.PLAYWRIGHT_MODULE,
    "/usr/lib/node_modules/@playwright/cli/node_modules/playwright",
    "playwright",
  ].filter(Boolean);
  const errors = [];
  for (const candidate of candidates) {
    try {
      return require(candidate);
    } catch (error) {
      errors.push(`${candidate}: ${error.message}`);
    }
  }
  throw new Error(`could not load Playwright (${errors.join("; ")})`);
}

const { chromium } = loadPlaywright();

const HELPERS = String.raw`
function __isVisible(el) {
  if (!el) return false;
  if (el.closest && el.closest("[hidden]")) return false;
  const cs = getComputedStyle(el);
  if (cs.display === "none" || cs.visibility === "hidden" || cs.visibility === "collapse") return false;
  if (parseFloat(cs.opacity || "1") === 0) return false;
  const r = el.getBoundingClientRect();
  return r.width > 0 && r.height > 0;
}
function __byId(id) {
  const list = document.querySelectorAll("#" + CSS.escape(id));
  return list.length === 1 ? list[0] : null;
}
function __normText(el) {
  if (!el) return null;
  return (el.textContent || "").replace(/\s+/g, " ").trim();
}
function __activeId() {
  return document.activeElement && document.activeElement.id ? document.activeElement.id : "";
}
`;

class Recorder {
  constructor(label, viewportName) {
    this.label = label;
    this.viewport = viewportName;
    this.checks = [];
  }

  add(name, passed, detail) {
    let text = detail === undefined || detail === null ? null : String(detail);
    if (text !== null && text.length > 1200) text = text.slice(0, 1200) + "...";
    this.checks.push({
      viewport: this.viewport,
      name,
      passed: Boolean(passed),
      detail: text,
    });
  }
}

async function openPage(browser, html, viewport) {
  const context = await browser.newContext({
    viewport: { width: viewport.width, height: viewport.height },
    offline: true,
    javaScriptEnabled: true,
    serviceWorkers: "block",
    acceptDownloads: false,
    locale: "en-US",
  });
  const networkAborted = [];
  await context.route("**/*", (route) => {
    networkAborted.push(route.request().url());
    route.abort().catch(() => {});
  });
  const page = await context.newPage();
  const pageErrors = [];
  page.on("pageerror", (error) => pageErrors.push(String((error && error.message) || error)));
  await page.setContent(html, { waitUntil: "load", timeout: 8000 });
  await page.waitForTimeout(25);
  const client = await context.newCDPSession(page);
  const frameTree = await client.send("Page.getFrameTree");
  const world = await client.send("Page.createIsolatedWorld", {
    frameId: frameTree.frameTree.frame.id,
    worldName: "inkwell-oracle",
    grantUniveralAccess: false,
  });
  return {
    context,
    page,
    client,
    executionContextId: world.executionContextId,
    pageErrors,
    networkAborted,
  };
}

async function evalInPage(ctx, body) {
  const expression = `${HELPERS}\n(() => {\n${body}\n})()`;
  const result = await ctx.client.send("Runtime.evaluate", {
    contextId: ctx.executionContextId,
    expression,
    returnByValue: true,
    awaitPromise: true,
  });
  if (result.exceptionDetails) {
    const detail = result.exceptionDetails.exception && result.exceptionDetails.exception.description
      ? result.exceptionDetails.exception.description
      : result.exceptionDetails.text;
    throw new Error(detail || "isolated-world evaluation failed");
  }
  return result.result ? result.result.value : undefined;
}

async function measureLayout(browser, html, selectors, viewport) {
  const ctx = await openPage(browser, html, viewport);
  try {
    return await evalInPage(ctx, `
      const selectors = ${JSON.stringify(selectors)};
      const out = {};
      for (const sel of selectors) {
        const list = document.querySelectorAll(sel);
        if (list.length !== 1) {
          out[sel] = { error: "matches=" + list.length };
          continue;
        }
        const el = list[0];
        const r = el.getBoundingClientRect();
        out[sel] = {
          tag: el.tagName,
          text: __normText(el),
          visible: __isVisible(el),
          rect: [r.x, r.y, r.width, r.height],
        };
      }
      return out;
    `);
  } finally {
    await ctx.context.close().catch(() => {});
  }
}

function compareLayout(rec, baseLayout, candidateLayout, selectors, tolerance) {
  for (const sel of selectors) {
    const base = baseLayout ? baseLayout[sel] : null;
    const cur = candidateLayout ? candidateLayout[sel] : null;
    const issues = [];
    if (!base || base.error) {
      issues.push("reference layout missing: " + (base ? base.error : "missing"));
    }
    if (!cur || cur.error) {
      issues.push("candidate element missing: " + (cur ? cur.error : "missing"));
    }
    if (!issues.length) {
      if (base.tag !== cur.tag) issues.push(`tag ${cur.tag} != ${base.tag}`);
      if (base.text !== cur.text) issues.push(`text changed (${JSON.stringify(String(cur.text).slice(0, 80))})`);
      if (base.visible !== cur.visible) issues.push(`visible ${cur.visible} != ${base.visible}`);
      for (let i = 0; i < 4; i += 1) {
        const delta = Math.abs(Number(cur.rect[i]) - Number(base.rect[i]));
        if (!(delta <= tolerance + 1e-6)) {
          issues.push(`rect[${i}] moved ${delta.toFixed(2)}px`);
        }
      }
    }
    rec.add(`layout:${sel}`, issues.length === 0, issues.join("; "));
  }
}

async function checkLayoutAndOverflow(ctx, rec, baseLayout, spec) {
  const selectors = spec.preserve_selectors || [];
  const tolerance = Number(spec.preserve_tolerance_px || 4);
  let measured;
  try {
    measured = await evalInPage(ctx, `
      const selectors = ${JSON.stringify(selectors)};
      const out = {};
      for (const sel of selectors) {
        const list = document.querySelectorAll(sel);
        if (list.length !== 1) { out[sel] = { error: "matches=" + list.length }; continue; }
        const el = list[0];
        const r = el.getBoundingClientRect();
        out[sel] = { tag: el.tagName, text: __normText(el), visible: __isVisible(el), rect: [r.x, r.y, r.width, r.height] };
      }
      return out;
    `);
  } catch (error) {
    rec.add("layout_measure", false, String(error.message || error));
    return;
  }
  compareLayout(rec, baseLayout, measured, selectors, tolerance);
  try {
    const overflow = await evalInPage(ctx, `
      return {
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
      };
    `);
    rec.add(
      "layout:no_horizontal_overflow",
      Number(overflow.scrollWidth) <= Number(overflow.innerWidth) + 2,
      `scrollWidth=${overflow.scrollWidth} innerWidth=${overflow.innerWidth}`
    );
  } catch (error) {
    rec.add("layout:no_horizontal_overflow", false, String(error.message || error));
  }
}

async function doAction(rec, name, action) {
  try {
    await action();
    return true;
  } catch (error) {
    rec.add(`action:${name}`, false, String((error && error.message) || error));
    return false;
  }
}

/* ------------------------------------------------------------------ */
/* filter_state                                                        */
/* ------------------------------------------------------------------ */

async function filterSnapshot(ctx, spec) {
  return evalInPage(ctx, `
    const itemIds = ${JSON.stringify(spec.items.map((it) => it.id))};
    const out = {
      items: {},
      count: null,
      countAttrs: null,
      empty: null,
      searchValue: null,
      categoryValue: null,
      activeId: __activeId(),
    };
    for (const id of itemIds) {
      const el = __byId(id);
      out.items[id] = el ? __isVisible(el) : null;
    }
    const count = __byId(${JSON.stringify(spec.count_id)});
    out.count = __normText(count);
    out.countAttrs = count ? {
      role: count.getAttribute("role"),
      live: count.getAttribute("aria-live"),
    } : null;
    const empty = __byId(${JSON.stringify(spec.empty_id)});
    out.empty = empty ? { visible: __isVisible(empty), text: __normText(empty) } : null;
    const search = __byId(${JSON.stringify(spec.search_id)});
    const category = __byId(${JSON.stringify(spec.category_id)});
    out.searchValue = search ? search.value : null;
    out.categoryValue = category ? category.value : null;
    return out;
  `);
}

function checkFilterSnapshot(rec, step, snap, spec, expectedVisible) {
  const missing = Object.keys(snap.items).filter((id) => snap.items[id] === null);
  const actual = Object.keys(snap.items).filter((id) => snap.items[id] === true);
  const expectedSorted = [...expectedVisible].sort();
  const actualSorted = [...actual].sort();
  rec.add(
    `${step}:visible_items`,
    missing.length === 0 && JSON.stringify(actualSorted) === JSON.stringify(expectedSorted),
    `missing=${JSON.stringify(missing)} actual=${JSON.stringify(actualSorted)} expected=${JSON.stringify(expectedSorted)}`
  );
  const v = expectedVisible.length;
  const expectedCount = `Showing ${v} of ${spec.total} items`;
  rec.add(`${step}:count_text`, snap.count === expectedCount, `got=${JSON.stringify(snap.count)} expected=${JSON.stringify(expectedCount)}`);
  rec.add(
    `${step}:empty_visibility`,
    Boolean(snap.empty) && snap.empty.visible === (v === 0),
    snap.empty ? `visible=${snap.empty.visible} expected=${v === 0}` : "empty element missing"
  );
  if (v === 0) {
    rec.add(
      `${step}:empty_text`,
      Boolean(snap.empty) && snap.empty.text === spec.empty_text,
      snap.empty ? `got=${JSON.stringify(snap.empty.text)}` : "empty element missing"
    );
  }
}

async function runFilterViewport(page, ctx, rec, spec) {
  await checkLayoutAndOverflow(ctx, rec, page.baseLayout, spec);
  rec.add("page_errors_empty", ctx.pageErrors.length === 0, ctx.pageErrors.join(" | "));

  let snap = await filterSnapshot(ctx, spec);
  checkFilterSnapshot(rec, "initial", snap, spec, spec.items.map((it) => it.id));
  rec.add(
    "initial:count_live_region",
    Boolean(snap.countAttrs) && snap.countAttrs.role === "status" && snap.countAttrs.live === "polite",
    JSON.stringify(snap.countAttrs)
  );
  rec.add("initial:search_empty", snap.searchValue === "", `value=${JSON.stringify(snap.searchValue)}`);
  rec.add("initial:category_all", snap.categoryValue === "all", `value=${JSON.stringify(snap.categoryValue)}`);

  let ok = await doAction(rec, "type_search", async () => {
    await ctx.page.locator(`#${spec.search_id}`).click({ timeout: 3000 });
    await ctx.page.keyboard.type(spec.search_query);
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await filterSnapshot(ctx, spec);
    checkFilterSnapshot(rec, "search", snap, spec, spec.search_expected);
  } else {
    rec.add("search:visible_items", false, "search action failed");
  }

  ok = await doAction(rec, "press_escape", async () => {
    await ctx.page.keyboard.press("Escape");
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await filterSnapshot(ctx, spec);
    checkFilterSnapshot(rec, "escape_clear", snap, spec, spec.items.map((it) => it.id));
    rec.add("escape_clear:focus_search", snap.activeId === spec.search_id, `active=${snap.activeId}`);
    rec.add("escape_clear:search_value", snap.searchValue === "", `value=${JSON.stringify(snap.searchValue)}`);
  } else {
    rec.add("escape_clear:visible_items", false, "escape action failed");
  }

  ok = await doAction(rec, "select_category", async () => {
    await ctx.page.locator(`#${spec.category_id}`).selectOption(spec.category_value, { timeout: 3000 });
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await filterSnapshot(ctx, spec);
    checkFilterSnapshot(rec, "category", snap, spec, spec.category_expected);
  } else {
    rec.add("category:visible_items", false, "category action failed");
  }

  ok = await doAction(rec, "type_combined", async () => {
    await ctx.page.locator(`#${spec.search_id}`).click({ timeout: 3000 });
    await ctx.page.keyboard.type(spec.combined_query);
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await filterSnapshot(ctx, spec);
    checkFilterSnapshot(rec, "combined", snap, spec, spec.combined_expected);
  } else {
    rec.add("combined:visible_items", false, "combined action failed");
  }

  ok = await doAction(rec, "click_reset", async () => {
    await ctx.page.locator(`#${spec.reset_id}`).click({ timeout: 3000 });
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await filterSnapshot(ctx, spec);
    checkFilterSnapshot(rec, "reset", snap, spec, spec.items.map((it) => it.id));
    rec.add("reset:search_value", snap.searchValue === "", `value=${JSON.stringify(snap.searchValue)}`);
    rec.add("reset:category_value", snap.categoryValue === "all", `value=${JSON.stringify(snap.categoryValue)}`);
  } else {
    rec.add("reset:visible_items", false, "reset action failed");
  }

  ok = await doAction(rec, "type_nomatch", async () => {
    await ctx.page.locator(`#${spec.search_id}`).click({ timeout: 3000 });
    await ctx.page.keyboard.type(spec.nomatch_query);
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await filterSnapshot(ctx, spec);
    checkFilterSnapshot(rec, "nomatch", snap, spec, []);
  } else {
    rec.add("nomatch:visible_items", false, "nomatch action failed");
  }

  await doAction(rec, "escape_after_nomatch", async () => {
    await ctx.page.keyboard.press("Escape");
    await ctx.page.waitForTimeout(20);
  });

  await doAction(rec, "focus_search", async () => {
    await ctx.page.locator(`#${spec.search_id}`).focus({ timeout: 3000 });
  });
  ok = await doAction(rec, "tab_to_category", async () => {
    await ctx.page.keyboard.press("Tab");
    await ctx.page.waitForTimeout(10);
  });
  if (ok) {
    snap = await filterSnapshot(ctx, spec);
    rec.add("keyboard:tab_search_to_category", snap.activeId === spec.category_id, `active=${snap.activeId}`);
  } else {
    rec.add("keyboard:tab_search_to_category", false, "tab action failed");
  }
  ok = await doAction(rec, "tab_to_reset", async () => {
    await ctx.page.keyboard.press("Tab");
    await ctx.page.waitForTimeout(10);
  });
  if (ok) {
    snap = await filterSnapshot(ctx, spec);
    rec.add("keyboard:tab_category_to_reset", snap.activeId === spec.reset_id, `active=${snap.activeId}`);
  } else {
    rec.add("keyboard:tab_category_to_reset", false, "tab action failed");
  }
}

/* ------------------------------------------------------------------ */
/* form_validation                                                     */
/* ------------------------------------------------------------------ */

async function formSnapshot(ctx, spec) {
  return evalInPage(ctx, `
    const fields = ${JSON.stringify(spec.fields)};
    const out = { activeId: __activeId(), status: null, fields: {} };
    const status = __byId(${JSON.stringify(spec.status_id)});
    out.status = status ? { visible: __isVisible(status), text: __normText(status) } : null;
    for (const field of fields) {
      const input = __byId(field.id);
      const error = __byId(field.error_id);
      out.fields[field.key] = input ? {
        value: input.value,
        ariaInvalid: input.getAttribute("aria-invalid"),
        describedby: input.getAttribute("aria-describedby"),
        error: error ? { visible: __isVisible(error), text: __normText(error) } : null,
      } : null;
    }
    return out;
  `);
}

function checkFormScenario(rec, step, snap, spec, expectedInvalid, firstInvalid) {
  const issues = [];
  for (const field of spec.fields) {
    const state = snap.fields[field.key];
    if (!state) {
      issues.push(`${field.key}:missing`);
      continue;
    }
    const invalid = expectedInvalid.includes(field.key);
    if (invalid) {
      if (!state.error || !state.error.visible) issues.push(`${field.key}:error_not_visible`);
      if (!state.error || !state.error.text || state.error.text.trim() === "") issues.push(`${field.key}:error_text_empty`);
      if (state.ariaInvalid !== "true") issues.push(`${field.key}:aria-invalid=${state.ariaInvalid}`);
      const tokens = (state.describedby || "").split(/\s+/).filter(Boolean);
      if (!tokens.includes(field.error_id)) issues.push(`${field.key}:aria-describedby=${state.describedby}`);
    } else {
      if (state.error && state.error.visible) issues.push(`${field.key}:error_still_visible`);
      if (state.ariaInvalid === "true") issues.push(`${field.key}:aria-invalid_still_true`);
      if (state.describedby && state.describedby.trim() !== "") issues.push(`${field.key}:aria-describedby_still=${state.describedby}`);
    }
  }
  rec.add(`${step}:field_errors_and_aria`, issues.length === 0, issues.join("; "));
  const expectedField = spec.fields.find((field) => field.key === firstInvalid);
  const expectedActive = expectedField ? expectedField.id : firstInvalid;
  rec.add(
    `${step}:focus_first_invalid`,
    snap.activeId === expectedActive,
    `active=${snap.activeId} expected=${expectedActive}`
  );
  const statusText = (snap.status && snap.status.text) || "";
  rec.add(
    `${step}:no_success_message`,
    !statusText.includes("Thank you") && statusText !== spec.success_text,
    `status=${JSON.stringify(statusText)}`
  );
}

async function fillFormFields(page, spec, values) {
  for (const field of spec.fields) {
    const value = Object.prototype.hasOwnProperty.call(values, field.key) ? values[field.key] : "";
    await page.locator(`#${field.id}`).fill(String(value), { timeout: 3000 });
  }
}

async function runFormViewport(page, ctx, rec, spec) {
  await checkLayoutAndOverflow(ctx, rec, page.baseLayout, spec);
  rec.add("page_errors_empty", ctx.pageErrors.length === 0, ctx.pageErrors.join(" | "));

  let snap = await formSnapshot(ctx, spec);
  const initialIssues = [];
  if (!snap.status || snap.status.text !== "") initialIssues.push(`status=${JSON.stringify(snap.status && snap.status.text)}`);
  for (const field of spec.fields) {
    const state = snap.fields[field.key];
    if (!state) initialIssues.push(`${field.key}:missing`);
    else {
      if (state.error && state.error.visible) initialIssues.push(`${field.key}:initial_error_visible`);
      if ((state.value || "") !== "") initialIssues.push(`${field.key}:initial_value=${state.value}`);
      if (state.ariaInvalid === "true") initialIssues.push(`${field.key}:initial_aria_invalid`);
    }
  }
  rec.add("initial:clean_form", initialIssues.length === 0, initialIssues.join("; "));

  // Scenario: submit with all fields empty via mouse click.
  let ok = await doAction(rec, "fill_all_invalid", async () => {
    await fillFormFields(ctx.page, spec, spec.scenarios.all_invalid.values);
  });
  if (ok) {
    ok = await doAction(rec, "click_submit_all_invalid", async () => {
      await ctx.page.locator(`#${spec.submit_id}`).click({ timeout: 3000 });
      await ctx.page.waitForTimeout(25);
    });
  }
  if (ok) {
    snap = await formSnapshot(ctx, spec);
    const scenario = spec.scenarios.all_invalid;
    checkFormScenario(rec, "all_invalid", snap, spec, scenario.expected_invalid, scenario.first_invalid);
  } else {
    rec.add("all_invalid:field_errors_and_aria", false, "action failed");
  }

  // Scenario: partial invalid, submitted with keyboard Enter on focused button.
  const partial = spec.scenarios.partial_email;
  ok = await doAction(rec, "fill_partial", async () => {
    await fillFormFields(ctx.page, spec, partial.values);
  });
  if (ok) {
    ok = await doAction(rec, "focus_submit_button", async () => {
      await ctx.page.locator(`#${spec.submit_id}`).focus({ timeout: 3000 });
    });
  }
  if (ok) {
    ok = await doAction(rec, "press_enter_partial", async () => {
      await ctx.page.keyboard.press("Enter");
      await ctx.page.waitForTimeout(25);
    });
  }
  if (ok) {
    snap = await formSnapshot(ctx, spec);
    checkFormScenario(rec, "partial_email", snap, spec, partial.expected_invalid, partial.first_invalid);
  } else {
    rec.add("partial_email:field_errors_and_aria", false, "action failed");
  }

  // Scenario: two invalid fields, mouse submit.
  const two = spec.scenarios.two_invalid;
  ok = await doAction(rec, "fill_two_invalid", async () => {
    await fillFormFields(ctx.page, spec, two.values);
  });
  if (ok) {
    ok = await doAction(rec, "click_submit_two_invalid", async () => {
      await ctx.page.locator(`#${spec.submit_id}`).click({ timeout: 3000 });
      await ctx.page.waitForTimeout(25);
    });
  }
  if (ok) {
    snap = await formSnapshot(ctx, spec);
    checkFormScenario(rec, "two_invalid", snap, spec, two.expected_invalid, two.first_invalid);
  } else {
    rec.add("two_invalid:field_errors_and_aria", false, "action failed");
  }

  // Scenario: valid submission; Tab from last field reaches submit, Enter submits.
  ok = await doAction(rec, "fill_valid", async () => {
    await fillFormFields(ctx.page, spec, spec.valid);
  });
  if (ok) {
    const lastField = spec.fields[spec.fields.length - 1];
    ok = await doAction(rec, "focus_last_field", async () => {
      await ctx.page.locator(`#${lastField.id}`).focus({ timeout: 3000 });
    });
    if (ok) {
      ok = await doAction(rec, "tab_to_submit", async () => {
        await ctx.page.keyboard.press("Tab");
        await ctx.page.waitForTimeout(10);
      });
      if (ok) {
        snap = await formSnapshot(ctx, spec);
        rec.add("keyboard:tab_to_submit", snap.activeId === spec.submit_id, `active=${snap.activeId}`);
      } else {
        rec.add("keyboard:tab_to_submit", false, "tab action failed");
      }
      ok = await doAction(rec, "press_enter_valid", async () => {
        await ctx.page.keyboard.press("Enter");
        await ctx.page.waitForTimeout(30);
      });
    }
  }
  if (ok) {
    snap = await formSnapshot(ctx, spec);
    rec.add(
      "valid:status_text",
      Boolean(snap.status) && snap.status.visible && snap.status.text === spec.success_text,
      `status=${JSON.stringify(snap.status && snap.status.text)} expected=${JSON.stringify(spec.success_text)}`
    );
    const issues = [];
    for (const field of spec.fields) {
      const state = snap.fields[field.key];
      if (!state) {
        issues.push(`${field.key}:missing`);
        continue;
      }
      if (state.error && state.error.visible) issues.push(`${field.key}:error_still_visible`);
      if (state.error && state.error.text && state.error.text.trim() !== "") issues.push(`${field.key}:error_text_not_cleared`);
      if (state.ariaInvalid === "true") issues.push(`${field.key}:aria-invalid_still_true`);
      if (state.describedby && state.describedby.trim() !== "") issues.push(`${field.key}:aria-describedby_still`);
      if ((state.value || "") !== "") issues.push(`${field.key}:not_cleared=${JSON.stringify(state.value)}`);
    }
    rec.add("valid:errors_cleared_aria_removed", issues.length === 0, issues.join("; "));
  } else {
    rec.add("valid:status_text", false, "valid action failed");
  }
}

/* ------------------------------------------------------------------ */
/* accordion_nav                                                       */
/* ------------------------------------------------------------------ */

async function accordionSnapshot(ctx, spec) {
  return evalInPage(ctx, `
    const triggers = ${JSON.stringify(spec.triggers)};
    const panels = ${JSON.stringify(spec.panels)};
    const out = { activeId: __activeId(), triggers: {}, panels: {} };
    for (const id of triggers) {
      const el = __byId(id);
      out.triggers[id] = el ? {
        ariaExpanded: el.getAttribute("aria-expanded"),
        tag: el.tagName,
        tabIndex: el.tabIndex,
      } : null;
    }
    for (const id of panels) {
      const el = __byId(id);
      out.panels[id] = el ? { visible: __isVisible(el), hiddenAttr: el.hasAttribute("hidden") } : null;
    }
    return out;
  `);
}

function checkAccordionState(rec, label, snap, spec, expectedOpen) {
  const ariaIssues = [];
  const visibleIssues = [];
  let openCount = 0;
  spec.triggers.forEach((id, index) => {
    const trigger = snap.triggers[id];
    if (!trigger) {
      ariaIssues.push(`trigger ${index}:missing`);
      return;
    }
    const expected = index === expectedOpen ? "true" : "false";
    if (trigger.ariaExpanded !== expected) {
      ariaIssues.push(`trigger ${index} aria-expanded=${trigger.ariaExpanded} expected=${expected}`);
    }
  });
  spec.panels.forEach((id, index) => {
    const panel = snap.panels[id];
    if (!panel) {
      visibleIssues.push(`panel ${index}:missing`);
      return;
    }
    const expectedVisible = index === expectedOpen;
    if (panel.visible !== expectedVisible) {
      visibleIssues.push(`panel ${index} visible=${panel.visible} expected=${expectedVisible}`);
    }
    if (panel.visible) openCount += 1;
  });
  rec.add(`${label}:aria_expanded`, ariaIssues.length === 0, ariaIssues.join("; "));
  rec.add(`${label}:panel_visibility`, visibleIssues.length === 0, visibleIssues.join("; "));
  const expectedCount = expectedOpen >= 0 ? 1 : 0;
  rec.add(`${label}:open_count`, openCount === expectedCount, `open=${openCount} expected=${expectedCount}`);
}

async function runAccordionViewport(page, ctx, rec, spec) {
  await checkLayoutAndOverflow(ctx, rec, page.baseLayout, spec);
  rec.add("page_errors_empty", ctx.pageErrors.length === 0, ctx.pageErrors.join(" | "));
  const triggers = spec.triggers;
  const panels = spec.panels;
  const count = triggers.length;

  let snap = await accordionSnapshot(ctx, spec);
  checkAccordionState(rec, "initial", snap, spec, spec.initial_open);
  const buttonIssues = [];
  spec.triggers.forEach((id, index) => {
    const trigger = snap.triggers[id];
    if (!trigger) buttonIssues.push(`trigger ${index}:missing`);
    else {
      if (trigger.tag !== "BUTTON") buttonIssues.push(`trigger ${index}:tag=${trigger.tag}`);
      if (Number(trigger.tabIndex) < 0) buttonIssues.push(`trigger ${index}:tabIndex=${trigger.tabIndex}`);
    }
  });
  rec.add("initial:triggers_are_buttons", buttonIssues.length === 0, buttonIssues.join("; "));

  const clickIndex = spec.initial_open === 1 ? 0 : 1;
  let ok = await doAction(rec, "click_collapsed_trigger", async () => {
    await ctx.page.locator(`#${triggers[clickIndex]}`).click({ timeout: 3000 });
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await accordionSnapshot(ctx, spec);
    checkAccordionState(rec, "click_open_trigger", snap, spec, clickIndex);
  } else {
    rec.add("click_open_trigger:aria_expanded", false, "click failed");
  }

  ok = await doAction(rec, "click_open_trigger_again", async () => {
    await ctx.page.locator(`#${triggers[clickIndex]}`).click({ timeout: 3000 });
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await accordionSnapshot(ctx, spec);
    checkAccordionState(rec, "click_close_trigger", snap, spec, -1);
  } else {
    rec.add("click_close_trigger:aria_expanded", false, "click failed");
  }

  // Keyboard: Enter opens, Space closes, each toggling exactly once.
  ok = await doAction(rec, "focus_trigger0", async () => {
    await ctx.page.locator(`#${triggers[0]}`).focus({ timeout: 3000 });
  });
  if (ok) {
    ok = await doAction(rec, "press_enter", async () => {
      await ctx.page.keyboard.press("Enter");
      await ctx.page.waitForTimeout(20);
    });
  }
  if (ok) {
    snap = await accordionSnapshot(ctx, spec);
    checkAccordionState(rec, "keyboard_enter_open", snap, spec, 0);
  } else {
    rec.add("keyboard_enter_open:aria_expanded", false, "keyboard action failed");
  }

  ok = await doAction(rec, "press_space", async () => {
    await ctx.page.keyboard.press("Space");
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await accordionSnapshot(ctx, spec);
    checkAccordionState(rec, "keyboard_space_close", snap, spec, -1);
  } else {
    rec.add("keyboard_space_close:aria_expanded", false, "keyboard action failed");
  }

  // Arrow/Home/End navigation must move focus and not change open state.
  ok = await doAction(rec, "focus_trigger0_again", async () => {
    await ctx.page.locator(`#${triggers[0]}`).focus({ timeout: 3000 });
  });
  const navSteps = [
    ["ArrowDown", triggers[1]],
    ["ArrowDown", triggers[2]],
    ["ArrowUp", triggers[1]],
    ["Home", triggers[0]],
    ["End", triggers[count - 1]],
    ["ArrowDown", triggers[0]],
  ];
  for (const [key, expectedActive] of navSteps) {
    if (!ok) break;
    const label = `keyboard:${key.toLowerCase()}`;
    ok = await doAction(rec, `nav_${key}_${expectedActive}`, async () => {
      await ctx.page.keyboard.press(key);
      await ctx.page.waitForTimeout(10);
    });
    if (ok) {
      snap = await accordionSnapshot(ctx, spec);
      rec.add(label, snap.activeId === expectedActive, `active=${snap.activeId} expected=${expectedActive}`);
    } else {
      rec.add(label, false, "keyboard action failed");
    }
  }
  if (ok) {
    snap = await accordionSnapshot(ctx, spec);
    checkAccordionState(rec, "arrows_leave_state", snap, spec, -1);
  } else {
    rec.add("arrows_leave_state:aria_expanded", false, "keyboard navigation failed");
  }

  // Tab from the first trigger reaches the next trigger.
  if (ok) {
    await doAction(rec, "focus_trigger0_for_tab", async () => {
      await ctx.page.locator(`#${triggers[0]}`).focus({ timeout: 3000 });
      await ctx.page.keyboard.press("Tab");
      await ctx.page.waitForTimeout(10);
    });
    snap = await accordionSnapshot(ctx, spec);
    rec.add("keyboard:tab_next_trigger", snap.activeId === triggers[1], `active=${snap.activeId} expected=${triggers[1]}`);
  }

  // Clicking another trigger closes the previously open one.
  const openA = 2;
  const openB = (openA + 1) % count;
  ok = await doAction(rec, "click_trigger_a", async () => {
    await ctx.page.locator(`#${triggers[openA]}`).click({ timeout: 3000 });
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await accordionSnapshot(ctx, spec);
    checkAccordionState(rec, "click_open_third", snap, spec, openA);
  }
  ok = await doAction(rec, "click_trigger_b", async () => {
    await ctx.page.locator(`#${triggers[openB]}`).click({ timeout: 3000 });
    await ctx.page.waitForTimeout(20);
  });
  if (ok) {
    snap = await accordionSnapshot(ctx, spec);
    checkAccordionState(rec, "click_open_next_trigger", snap, spec, openB);
  }
}

/* ------------------------------------------------------------------ */
/* pi_html                                                             */
/* ------------------------------------------------------------------ */

async function piSnapshot(ctx, spec) {
  return evalInPage(ctx, `
    const plans = ${JSON.stringify(spec.plans)};
    const out = { activeId: __activeId(), plans: {}, qty: null, total: null, detail: null, qtyLabel: null };
    for (const plan of plans) {
      const el = __byId(plan.id);
      out.plans[plan.plan] = el ? {
        ariaPressed: el.getAttribute("aria-pressed"),
        tag: el.tagName,
        type: el.getAttribute("type"),
        text: __normText(el),
        dataPlan: el.getAttribute("data-plan"),
        dataPrice: el.getAttribute("data-price"),
      } : null;
    }
    const qty = __byId("qty");
    out.qty = qty ? qty.value : null;
    const total = __byId("quote-total");
    out.total = total ? {
      text: __normText(total),
      role: total.getAttribute("role"),
      ariaLive: total.getAttribute("aria-live"),
    } : null;
    const detail = __byId("quote-detail");
    out.detail = detail ? __normText(detail) : null;
    const labels = document.querySelectorAll("label[for='qty']");
    out.qtyLabel = labels.length === 1 ? __normText(labels[0]) : null;
    return out;
  `);
}

function piPlan(spec, key) {
  return spec.plans.find((plan) => plan.plan === key);
}

function piExpected(spec, planKey, qty) {
  const plan = piPlan(spec, planKey);
  return {
    total: "$" + Number(plan.price) * Number(qty) + "/mo",
    detail: Number(qty) + " seats - " + plan.label,
  };
}

function checkPiState(rec, label, snap, spec, planKey, qty) {
  const ariaIssues = [];
  for (const plan of spec.plans) {
    const state = snap.plans[plan.plan];
    if (!state) {
      ariaIssues.push(plan.plan + ":missing");
      continue;
    }
    const expected = plan.plan === planKey ? "true" : "false";
    if (state.ariaPressed !== expected) {
      ariaIssues.push(plan.plan + ":aria-pressed=" + state.ariaPressed + " expected=" + expected);
    }
  }
  rec.add(label + ":aria_pressed", ariaIssues.length === 0, ariaIssues.join("; "));
  rec.add(
    label + ":qty_value",
    String(snap.qty) === String(qty),
    "got=" + JSON.stringify(snap.qty) + " expected=" + JSON.stringify(String(qty))
  );
  const expected = piExpected(spec, planKey, qty);
  rec.add(
    label + ":total_text",
    Boolean(snap.total) && snap.total.text === expected.total,
    snap.total
      ? "got=" + JSON.stringify(snap.total.text) + " expected=" + JSON.stringify(expected.total)
      : "total element missing"
  );
  rec.add(
    label + ":detail_text",
    snap.detail === expected.detail,
    "got=" + JSON.stringify(snap.detail) + " expected=" + JSON.stringify(expected.detail)
  );
}

async function runPiViewport(page, ctx, rec, spec) {
  await checkLayoutAndOverflow(ctx, rec, page.baseLayout, spec);
  rec.add("page_errors_empty", ctx.pageErrors.length === 0, ctx.pageErrors.join(" | "));

  let snap = await piSnapshot(ctx, spec);
  checkPiState(rec, "initial", snap, spec, spec.initial_plan, spec.initial_qty);
  const inventoryIssues = [];
  for (const plan of spec.plans) {
    const state = snap.plans[plan.plan];
    if (!state) {
      inventoryIssues.push(plan.plan + ":missing");
      continue;
    }
    if (state.tag !== "BUTTON") inventoryIssues.push(plan.plan + ":tag=" + state.tag);
    if (state.type !== "button") inventoryIssues.push(plan.plan + ":type=" + state.type);
    if (state.text !== plan.label) inventoryIssues.push(plan.plan + ":text=" + JSON.stringify(state.text));
    if (state.dataPlan !== plan.plan) inventoryIssues.push(plan.plan + ":data-plan=" + state.dataPlan);
    if (state.dataPrice !== String(plan.price)) inventoryIssues.push(plan.plan + ":data-price=" + state.dataPrice);
  }
  rec.add("initial:control_inventory", inventoryIssues.length === 0, inventoryIssues.join("; "));
  const statusIssues = [];
  if (!snap.total) {
    statusIssues.push("total:missing");
  } else {
    if (snap.total.role !== "status") statusIssues.push("role=" + snap.total.role);
    if (snap.total.ariaLive !== "polite") statusIssues.push("aria-live=" + snap.total.ariaLive);
  }
  rec.add("initial:status_contract", statusIssues.length === 0, statusIssues.join("; "));
  rec.add("initial:qty_label", snap.qtyLabel === "Seats", "got=" + JSON.stringify(snap.qtyLabel));

  // Clicking the plan that is already pressed must keep the state intact.
  await doAction(rec, "click_initial_plan", async () => {
    await ctx.page.locator("#" + piPlan(spec, spec.click_initial_plan).id).click({ timeout: 3000 });
    await ctx.page.waitForTimeout(20);
  });
  snap = await piSnapshot(ctx, spec);
  checkPiState(rec, "click_initial", snap, spec, spec.click_initial_plan, spec.initial_qty);

  // Click a different seeded plan; the pressed state and quote must follow.
  await doAction(rec, "click_target_plan", async () => {
    await ctx.page.locator("#" + piPlan(spec, spec.target_plan).id).click({ timeout: 3000 });
    await ctx.page.waitForTimeout(20);
  });
  snap = await piSnapshot(ctx, spec);
  checkPiState(rec, "click_target", snap, spec, spec.target_plan, spec.initial_qty);

  // Change the quantity after switching plans.
  await doAction(rec, "fill_target_qty", async () => {
    await ctx.page.locator("#qty").fill(String(spec.target_qty), { timeout: 3000 });
    await ctx.page.waitForTimeout(20);
  });
  snap = await piSnapshot(ctx, spec);
  checkPiState(rec, "change_qty", snap, spec, spec.target_plan, spec.target_qty);

  // Keyboard activation reaches the same click behavior and keeps focus.
  const keyboardPlan = piPlan(spec, spec.keyboard_plan);
  let ok = await doAction(rec, "focus_keyboard_plan", async () => {
    await ctx.page.locator("#" + keyboardPlan.id).focus({ timeout: 3000 });
  });
  if (ok) {
    ok = await doAction(rec, "press_enter_on_plan", async () => {
      await ctx.page.keyboard.press("Enter");
      await ctx.page.waitForTimeout(20);
    });
  }
  snap = await piSnapshot(ctx, spec);
  rec.add(
    "keyboard_plan:focus_on_button",
    ok && snap.activeId === keyboardPlan.id,
    "active=" + snap.activeId + " expected=" + keyboardPlan.id
  );
  checkPiState(rec, "keyboard_plan", snap, spec, spec.keyboard_plan, spec.target_qty);

  // A second quantity change confirms the quote still follows the input.
  await doAction(rec, "fill_keyboard_qty", async () => {
    await ctx.page.locator("#qty").fill(String(spec.keyboard_qty), { timeout: 3000 });
    await ctx.page.waitForTimeout(20);
  });
  snap = await piSnapshot(ctx, spec);
  checkPiState(rec, "final_qty", snap, spec, spec.keyboard_plan, spec.keyboard_qty);
  rec.add("final:page_errors_empty", ctx.pageErrors.length === 0, ctx.pageErrors.join(" | "));
}

/* ------------------------------------------------------------------ */
/* driver                                                              */
/* ------------------------------------------------------------------ */

async function evaluateCandidate(browser, candidate, task) {
  const spec = task.spec;
  const family = task.family;
  const out = {
    label: candidate.label,
    valid_html: typeof candidate.html === "string" && candidate.html.length > 0,
    passed: false,
    error: null,
    checks: [],
    failed_checks: [],
    page_errors: [],
    network_aborted: [],
    viewports: [],
  };
  if (!out.valid_html) {
    out.error = "empty_html";
    return out;
  }
  if (family === "pi_html") {
    const before = task.broken_html.trim().split("\n");
    const after = candidate.html.trim().split("\n");
    const selectorLine = before.findIndex((line) => line.includes(
      `document.querySelectorAll("${spec.broken_button_selector}")`
    ));
    const preserved = selectorLine >= 0 && before.length === after.length
      && before.every((line, index) => index === selectorLine || line === after[index]);
    const rec = new Recorder(candidate.label, "source");
    rec.add("focused_selector_edit", preserved, "Only the faulty selector line may change");
    out.checks.push(...rec.checks);
  }
  for (const viewport of spec.viewports) {
    const rec = new Recorder(candidate.label, viewport.name);
    let ctx = null;
    try {
      const baseLayout = task._baselineLayout[viewport.name];
      ctx = await openPage(browser, candidate.html, viewport);
      ctx.page.baseLayout = baseLayout;
      if (family === "filter_state") {
        await runFilterViewport(ctx.page, ctx, rec, spec);
      } else if (family === "form_validation") {
        await runFormViewport(ctx.page, ctx, rec, spec);
      } else if (family === "accordion_nav") {
        await runAccordionViewport(ctx.page, ctx, rec, spec);
      } else if (family === "pi_html") {
        await runPiViewport(ctx.page, ctx, rec, spec);
      } else {
        rec.add("family_supported", false, `unknown family ${family}`);
      }
      out.page_errors.push(...ctx.pageErrors.map((e) => `${viewport.name}: ${e}`));
      out.network_aborted.push(...ctx.networkAborted);
    } catch (error) {
      rec.add("driver_eval", false, String((error && error.stack) || error));
    } finally {
      if (ctx) await ctx.context.close().catch(() => {});
    }
    out.viewports.push({ name: viewport.name, checks: rec.checks.length });
    out.checks.push(...rec.checks);
  }
  out.failed_checks = out.checks.filter((check) => !check.passed);
  out.passed = out.checks.length > 0 && out.failed_checks.length === 0;
  return out;
}

async function main() {
  const input = JSON.parse(fs.readFileSync(0, "utf8"));
  const task = input.task;
  const candidates = input.candidates || [];
  if (!task || !task.spec || !task.broken_html) {
    throw new Error("job needs task.broken_html and task.spec");
  }
  if (!Array.isArray(candidates) || candidates.length === 0) {
    throw new Error("job needs at least one candidate");
  }
  const browser = await chromium.launch({
    headless: true,
    chromiumSandbox: true,
  });
  try {
    const layoutHtml = typeof task.reference_html === "string" && task.reference_html.length > 0
      ? task.reference_html
      : task.broken_html;
    const baselineLayout = {};
    for (const viewport of task.spec.viewports) {
      baselineLayout[viewport.name] = await measureLayout(
        browser,
        layoutHtml,
        task.spec.preserve_selectors || [],
        viewport
      );
    }
    task._baselineLayout = baselineLayout;
    const results = [];
    for (const candidate of candidates) {
      results.push(await evaluateCandidate(browser, candidate, task));
    }
    process.stdout.write(JSON.stringify({ ok: true, results }, null, 2) + "\n");
  } finally {
    await browser.close().catch(() => {});
  }
}

main().catch((error) => {
  process.stderr.write(`browser_driver error: ${(error && error.stack) || error}\n`);
  process.exit(1);
});
