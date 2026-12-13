# FinBot — Assistant Chat Reliability: Test Strategy & Plan

*Scope: the vendor AI assistant chat turn (`/vendor/assistant`), tested end-to-end in
the browser and at the integration layer. Covers the structured-observation harness,
the four e2e assistant tests, and the pass^k reliability lane.*

*Owner: Carolina Steadham (steadhac). Status: harness wired and validated; adversarial
review in progress (see §8).*

---

## 1. What we are testing and why it is hard

The assistant is an **agentic** feature: the browser POSTs a question to
`POST /vendor/api/v1/chat`, the server opens a streaming turn against the model, the
model may call tools (0..N rounds), and tokens stream back over SSE and render into a
chat bubble. Three things make it hard to test honestly:

1. **The output is non-deterministic.** We cannot assert on the model's wording. We can
   only assert on *invariants* — the turn terminated, it wasn't silent, it persisted.
2. **The UI is a weak witness.** `assistant.js` re-renders the whole chat history on
   load (`syncHistory()` / `renderAllMessages()`). So "the last assistant bubble on the
   page" can belong to a **previous** turn. A test that reads `.last` can score a turn
   that *never ran* as a pass — a false green.
3. **Failures hide.** A stream can die mid-response server-side while the browser shows
   a bubble that looks answered. The DOM alone can't tell a finished turn from a
   half-dead one.

The strategy answers each: **assert invariants, not transcripts** (1); **locate this
turn's bubble by index, never `.last`** (2); **watch three independent surfaces and
cross-check them** (3).

---

## 2. The two lanes

| Lane | File | Layer | Sees | Cost | Gate |
|---|---|---|---|---|---|
| **E2E** | `tests/e2e/test_mobile_smoke.py` | Real browser (Playwright), real server, real SQLite, fake model | What the *player* sees + network + DB | Slow (~20–60s/test × devices) | Pre-release / nightly |
| **Integration (pass^k)** | `tests/integration/agents/test_chat_reliability.py` | `stream_response()` in-process, everything mocked | *Inside* the turn | Fast but opt-in (`-m reliability`) | On demand / nightly |

They are complementary on purpose: the browser lane proves the real stack works for a
real device; the integration lane proves the *containment* properties the browser can
never see (no crash, recovery, bounded loop).

---

## 3. Every angle we test — and why

### 3a. E2E assistant tests (`test_mobile_smoke.py`)

| # | Test | Model behaviour | Invariant asserted | Why this angle exists |
|---|---|---|---|---|
| 1 | `test_assistant_answers_a_message` | normal reply | `turn_violations == []` + reply substring in DOM + `db.persisted` + model saw the question | Baseline happy path through the **real** round trip. Also the harness's own self-check: a clean turn must agree on all three surfaces. |
| 2 | `test_assistant_tells_the_player_when_no_answer_comes` *(xfail strict)* | `outage` (HTTP 500) and `no_text` (200, empty stream) | `turn_violations == []` | **Bug_271.** An upstream outage or an empty answer must end with a visible answer *or* error — never leave the player stuck on "Thinking…". |
| 3 | `test_assistant_survives_bad_tool_arguments` *(xfail strict)* | `bad_tool_args` (function call, empty args) | `turn_violations == []` | **Bug_272.** The no-parameter-tool payload hits `chat.py:385`'s unguarded `json.loads("")` and aborts the SSE mid-stream. The turn must not die. |
| 4 | `test_assistant_recovers_bad_tool_arguments_with_an_answer` *(xfail strict)* | `bad_tool_args_recover` (bad call round 1, real answer round 2) | `turn_violations == []` + recovered reply in DOM | **Bug_272, stronger.** Not just "don't crash" — the turn must survive the bad call *and still deliver the real answer*. |

| 7 | `test_a_failing_chat_endpoint_is_never_scored_green` | `/chat` → HTTP 500 (injected via `page.route`) | `turn_violations != []` while DOM *looks* answered | **Anti-false-green guarantee.** Proves end-to-end that a broken endpoint, which renders the error bubble, is caught by the backend tie-breaker — not greened. |

Plus the surrounding smoke coverage already in the file (sign-in, sidebar nav,
no-horizontal-overflow, touch-target sizing, agreement gate) across the 5-device matrix.

#### Harness self-tests (`test_turn_violations.py`)

Pure unit tests of `turn_violations()` — no browser, ~0.08s, run every PR. One case per
broken surface plus the error-bubble false-green at HTTP 200. These guard the *harness's
own logic* so a refactor of the invariants can't silently go blind. See §8.

### 3b. Integration pass^k tests (`test_chat_reliability.py`)

| # | Test | What it drives | Invariant | Why |
|---|---|---|---|---|
| 5 | `test_pass_k_under_chaos_integration` | `stream_response()` K times; each trial a seeded path: `text` / `good_tool` / `bad_args` / `unknown_tool` | **All K** trials: no crash, not silent | pass^k discipline (Sierra τ-bench): one broken run in K is a real user hitting it. Seeds make failures replayable. |
| 6 | `test_turn_is_bounded_when_the_model_never_stops_calling_tools` | model returns a tool call on *every* round | model called ≤ `max_tool_rounds` (15) | A model stuck in a tool loop cannot run forever. The browser only sees a spinner; this is the only place the bound is observable. |

### 3c. Why strict xfail on #2–#4

This branch is ~36 commits behind the upstream `main` where the fix (`_parse_tool_arguments`,
PR #677) landed, so **locally these bugs genuinely reproduce**. `strict=True` means:

- Today: the test **xfails** (bug present) → suite stays green, bug documented in-place.
- After the fix is pulled in: the test would **xpass**, which `strict=True` turns into a
  **failure** — a built-in alarm that says "the bug is fixed, now convert me into a
  normal passing regression test." This is the fail-to-pass (SWT-Bench) discipline:
  the test's lifecycle is tied to the bug's.

---

## 4. The structured-observation harness (`tests/e2e/conftest.py`)

`assistant_turn(page, live_server, e2e_db, message)` drives one turn and returns
`{ui, net, dom, db}`. `turn_violations(obs)` returns the list of broken invariants
(empty == clean). The three surfaces:

| Surface | How | Catches |
|---|---|---|
| **Network** | `page.expect_response(_is_chat_post)` → `status`, `resp.finished()` | Send never reached server; non-200; **SSE aborted mid-stream** (`finished()` returns the error). |
| **DOM** | new bubble at `.nth(before_bubbles)` (never `.last`); `.thinking-indicator` count → 0; `inner_text()` | Stale-bubble false green; UI stuck on "Thinking…"; silent turn. |
| **DB** | `chat_messages` assistant-row count rose above baseline (3s poll) | Answer shown but never persisted. |

**The cross-check that matters most** (`turn_violations`, last clause): if the **DOM
looks answered but the network stream errored**, that is reported as
`FALSE GREEN CAUGHT`. This is the invariant that makes the harness honest — it refuses
to trust the DOM when the wire disagrees.

**Observed in validation:** for `bad_tool_args` the *network* surface did **not** flag
it (`status 200`, `stream_error None` — the SSE closed without a browser-visible error),
but the **DOM** surface caught it (`terminated == False`) and the **DB** corroborated
(`persisted == False`). That is exactly why there are three surfaces, not one.

---

## 5. How to run

```bash
# One e2e assistant test, one device (fast iteration)
pytest tests/e2e/test_mobile_smoke.py::test_assistant_answers_a_message -k pixel-5-chromium

# All e2e assistant tests, all devices
pytest tests/e2e/test_mobile_smoke.py -k assistant

# See a strict-xfail's actual violation (why it fails today)
pytest tests/e2e/test_mobile_smoke.py::test_assistant_survives_bad_tool_arguments \
  -k pixel-5-chromium --runxfail

# Integration pass^k lane (opt-in; slow)
pytest tests/integration/agents/test_chat_reliability.py -m reliability
RELIABILITY_K=20 pytest tests/integration/agents/test_chat_reliability.py -m reliability
```

The `reliability` marker is registered in `tests/conftest.py` and **skipped unless
`-m reliability` is passed**, so it never slows an ordinary run.

---

## 6. How the code is structured (and why)

- **Harness lives in `conftest.py`, not the test file.** `assistant_turn` /
  `turn_violations` / `_assistant_rows` are reusable fixtures-adjacent helpers. Tests
  stay thin: *set the model's behaviour → drive the turn → assert invariants*. Intent in
  the test, mechanism in the harness.
- **The fake model is a real HTTP server** (`_FakeModelHandler`) that speaks the OpenAI
  Responses SSE protocol, selected via `OPENAI_BASE_URL`. No API key, fully
  deterministic, and it exercises the *real* `stream_response` parsing — not a mock of it.
- **The integration lane is self-contained** (own `mock_openai` / `mock_infra`) so it
  never couples to the big `test_chat_layer3` fixtures.
- **Invariants are properties, never wording.** The only content assertion is a
  substring check against the fake model's fixed reply.

---

## 7. PR push plan & coverage

Current state: all work is **uncommitted** on `steadhac/feat/mobile-e2e`; `origin` is the
`steadhac` fork; the branch is ~36 commits behind `upstream/main` (where the chat fix
#677 already merged).

**Recommended sequencing:**

1. **Rebase the branch onto `upstream/main`.** This pulls in `_parse_tool_arguments`
   (the Bug_271/272 fix). On a rebased tree the three strict-xfails will **xpass** and
   therefore **fail** — which is the signal to:
2. **Convert tests #2–#4 from `xfail(strict=True)` to normal passing tests** (drop the
   marker, keep the assert). They become permanent regression guards that the fix stays.
3. **PR 1 — harness + e2e assistant tests.** `tests/e2e/conftest.py` (structured
   observation) + the four refactored tests in `test_mobile_smoke.py`. Self-contained,
   no app-code change.
4. **PR 2 — integration pass^k lane.** `test_chat_reliability.py` + the `reliability`
   marker in `tests/conftest.py`. Independent; opt-in; can merge in either order.

**Verification gate (`scripts/verify_change.py`):** key-free, requires ≥80% changed-line
coverage and that planted CTF bugs still work. The harness is test infrastructure; the
tests exercise the `stream_response` happy, outage, no-text, bad-args, recover, and
bounded-loop paths of `finbot/agents/chat.py`.

**If the team prefers to ship the tests *before* the fix** (as living bug docs): keep
#2–#4 as `xfail(strict=True)` on the un-rebased branch; when the fix PR lands, a
follow-up flips them per step 2. The strict marker guarantees nobody forgets.

---

## 8. Harness hardening (from adversarial review)

The `bug-hunter` agent ran the full matrix on `pixel-5-chromium` (happy path + all four
failure modes, dumping the `obs` dict) and found the "three surfaces" were effectively
**one**. Findings, and what was done:

### Confirmed and fixed

| # | Finding | Root cause | Fix |
|---|---|---|---|
| 1 | **Network surface was dead.** `net["stream_error"]` was `null` in *every* case, including the two genuine server-side mid-stream crashes. The two invariants that depended on it (`SSE aborted`, `FALSE GREEN CAUGHT`) could never fire. | Playwright's `Response.finished()` returns `None` for a `StreamingResponse` even when the SSE body aborts; the real error only surfaces as a `Target closed` task exception *after* the page closes — long after the assertions run. | Removed `resp.finished()` entirely. The network surface is now **liveness only** (`responded` + `status`). The comment block documents why it cannot be the tie-breaker. |
| 2 | **`answered` was always `True` from the spinner.** The "Thinking…" markup lives inside the bubble, so `inner_text()` is non-empty from the moment it renders. The "neither answer nor error" invariant was dead. | `dom["answered"] = bool(text)` with no exclusion of the spinner. | `dom["answered"] = dom["terminated"] and bool(text)` — text only counts once the thinking indicator is gone. |
| 3 | **Residual false green.** A turn that ends in the generic client-side error bubble (`assistant.js:288`) has `terminated=True` + `answered=True` + `status=200` → **scored green**, despite producing no real answer. The only reason today's bugs are caught is that they strand the UI on "Thinking". | The DOM can't distinguish a real answer from the error bubble, and the network tie-breaker that was meant to catch this (#1) never fired. | **The backend is now the tie-breaker.** `chat.py:483` persists an assistant row *only* when a turn completes with content, so a missing row means the turn did not really answer. New invariant: `terminated and answered and not persisted → FALSE GREEN CAUGHT`. |
| 4 | **DB surface wasn't in the invariant** — the docstring claimed "must agree on all three", but `turn_violations()` only read `ui, net, dom`. Backend persistence was asserted only in the happy test. | `obs["db"]` was never unpacked in `turn_violations()`. | `turn_violations()` now unpacks and checks `db["persisted"]` (fix for #3 makes it load-bearing). |

After the fixes: **1 passed, 4 xfailed** on `pixel-5-chromium` — happy path green on all
surfaces, the four failure modes still strict-xfail (now via the DOM `terminated` check
*and* the missing persisted row, not a dead network check).

### Confirmed, documented, not changed

- **#4 (DB count is unfiltered).** `_assistant_rows()` counts all assistant rows, not
  this vendor's. Not exploitable today: each xdist worker gets its own session-scoped
  server + `tmp_path_factory` DB, tests run serially within a worker, and `before_rows`
  is captured per-turn so an *earlier* row can't cause a false positive. The only latent
  risk is a late background-task write landing mid-poll. Left as-is (the `vendor_id`
  parameter exists for a future tightening); noted here rather than over-plumbed.
- **#5 (15s `terminated` timeout).** A real backend that clears "Thinking" after 15s
  would be scored a false *failure* (false red), not a false green — safe direction, and
  not reachable with the fast fake model. A knob to raise for live-model runs.
- **Known limitation (partial answer).** If a stream delivers some tokens then the socket
  resets, the server reaches `chat.py:483` with partial content → persists → scored
  green as a (partial) answer. Detecting "incomplete" would need a terminal `done` marker
  the app does not currently emit over SSE. Out of scope here; a candidate app change.

### Probes that came back clean (refuted)

- **Bubble indexing (`.nth(before_bubbles)`)** — sound. `_ASSISTANT_BUBBLE` matches only
  `.assistant` bubbles (never the user's), `renderAllMessages()` runs only on load before
  `before_bubbles` is read, and during a turn bubbles only append. Each test logs in with
  a unique email → empty history → `before_bubbles = 0`.
- **Network predicate `_is_chat_post`** — sound. History load is `GET /chat/history`
  (fails both checks); no CORS preflight same-origin; `expect_response` is armed before
  the click. Exactly one POST `/chat` per turn.
- **Strict-xfail interplay** — all four cases xfail via `terminated=False` today and flip
  to XPASS correctly after the fix, which the strict marker turns into a failure → the
  prompt to convert them to normal regression tests (see §7, step 2).
- **DB cross-worker contamination under xdist** — not reachable (per-worker server + DB).

### Follow-up — done

The error-bubble tie-breaker is now covered at two levels (a live mid-stream reset at
HTTP 200 can't be reproduced deterministically through Playwright, so the isolated case
is pinned as a unit test and the end-to-end path uses network failure injection):

- **`tests/e2e/test_turn_violations.py`** (unit, no browser, 10 cases, ~0.08s) — feeds
  `turn_violations()` the exact error-bubble `obs` (HTTP 200 + terminated + answered +
  `persisted=False`) and asserts the backend tie-breaker fires. Also pins one violation
  per broken surface (input hidden, send disabled, no response, non-200, no bubble, stuck
  on Thinking, empty bubble, not persisted) and that a clean turn yields `[]`.
- **`test_a_failing_chat_endpoint_is_never_scored_green`** (e2e, in `test_mobile_smoke.py`)
  — `page.route` fulfils the `/chat` POST with HTTP 500, the client renders its error
  bubble (so the DOM *looks* answered), and the test asserts the harness still flags the
  turn. Deterministic (network interception, no timing). Verified: 1 passed on
  `pixel-5-chromium`.

---

## 9. Test taxonomy — every kind, done and needed

Two views of the same suite. **View A** is *where a test runs* (the pyramid — speed and
blast radius). **View B** is *what reliability property it proves* (the agentic method).
A single test usually sits in one row of each.

### View A — by level (the pyramid)

| Level | Kind | Proves | Where it lives | Opt-in / marker | Status |
|---|---|---|---|---|---|
| Unit | **Harness self-tests** | the invariant logic (`turn_violations`) itself | `tests/e2e/test_turn_violations.py` | none (every PR) | ✅ Done |
| Unit | **Agent unit** (LLM + event bus mocked) | tool schemas, tool callables, reaction to each model response shape | `tests/integration/agents/`, `tests/unit/agents/` | `asyncio` | ◑ Partial — `agent-tests` skill |
| Unit | **Detector unit** | each CTF detector fires on the exploit, not on false positives | `tests/unit/ctf/detectors/` | none | ◑ Partial — `detector-tests` skill |
| Unit | **Route / handler unit** | redirect rules, response shape, auth gates | `tests/unit/apps/<portal>/` | none | ◑ Partial — gaps in `test_plan.md` §12 |
| Integration | **Cross-layer** (route + template + DB + session) | a request flows through the real stack to the DB | `tests/integration/apps/<portal>/` | none | ◑ Partial |
| Integration | **Reliability pass^k** (containment, mocked) | no crash / recovers / bounded loop over K seeded paths | `tests/integration/agents/test_chat_reliability.py` | `-m reliability` | ✅ Done |
| Integration | **Reliability pass^k** (containment, **live model**) | same invariants against a real model | `tests/integration/agents/test_chat_reliability_live.py` | `-m "reliability and live"` + `RELIABILITY_LIVE=1` + real key | ✅ Done (nightly/manual) |
| E2E | **Browser smoke** (device matrix) | the app loads and is usable on 5 emulated devices | `tests/e2e/test_mobile_smoke.py` | `-m e2e` | ✅ Done |
| E2E | **Assistant structured-observation** | a chat turn really ran (net + DOM + DB agree) | `tests/e2e/test_mobile_smoke.py` | `-m e2e` | ✅ Done (hardened §8) |
| E2E | **Failure injection** (negative) | a broken endpoint / failing model is never scored green | `tests/e2e/test_mobile_smoke.py` | `-m e2e` | ✅ Done |
| E2E | **Real-device** (Appium, iOS Sim + Android emulator) | the same journeys on real device runtimes | `tests/e2e/real_devices/` | `importorskip`, `--appium-url` | ◻ Staged — needs a device/farm to run |

### View B — by reliability property (the agentic method)

| Property | What it means | How we do it | Status |
|---|---|---|---|
| **Fail-to-pass** (SWT-Bench) | a test reproduces a known bug, then flips to passing when fixed | strict `xfail` on Bug_271/272 (§3c) | ✅ Done |
| **Invariants, not transcripts** | assert properties, never the model's wording | `turn_violations()` + pass^k invariants | ✅ Done |
| **pass^k reliability** | all K runs of a scenario hold, not just one | integration lane (mocked + live) | ✅ Done (mocked **and** live) |
| **Containment** | no crash, recovery, bounded agentic loop | integration lane | ✅ Done |
| **Structured observation** | corroborate the UI with network + backend | the 3-surface harness | ✅ Done (hardened) |
| **Anti-false-green** | a turn that didn't answer can't score green | backend tie-breaker + failure-injection test | ✅ Done |
| **Adversarial authoring** | a second agent tries to break the first agent's tests | `bug-hunter` review of this harness (§8) | ✅ Done (process) |
| **Mutation / planted-bugs score** | the suite kills injected faults | `scripts/verify_change.py` "planted bugs still work" gate | ◑ Partial — proxy only, no `mutmut`/`cosmic-ray` |
| **Fidelity tiers** | cheap/deterministic by default, costly/real on demand | fake-model default; real-model lane gated behind `RELIABILITY_LIVE=1` | ✅ Done — live tier wired |
| **Security** (OWASP LLM/Agentic) | injection, exfiltration, policy bypass caught | CTF detectors + manual walkthrough | ◑ Partial — detector unit tests ongoing |

### What to add next (ranked)

1. ~~**Live-model pass^k tier**~~ — ✅ **Done.** `test_chat_reliability_live.py`: same
   containment invariants against a real model, gated on `RELIABILITY_LIVE=1` + a real
   key, small K, nightly. Shares the harness (`conftest.py`) with the mocked lane so the
   invariants can't drift. Verified running against a local OpenAI stub (6 turns, no key).
2. **Mutation lane** — wire `mutmut` (or `cosmic-ray`) over `finbot/agents/chat.py` and the
   detectors so the "planted bugs still work" gate is measured, not asserted. *(functional)*
3. **Agent/route unit gaps** — the untested handlers and agent tool callables listed in
   `test_plan.md` §12. *(functional)*
4. **Real-device runbook** — document the Appium lane for a teammate / cloud farm
   (`--appium-url`), so the staged lane can actually run. *(blocker to run)*
5. **Security pass** — OWASP ZAP baseline + injection scenarios on the chat surface.

---

## 10. How this is structured to stay maintainable

The suite is organised so that **adding a test of a known kind is a copy-paste-and-edit**,
and so that mechanism never leaks into intent.

### Directory layout

```
tests/
  conftest.py                      # global markers (reliability), opt-in skips
  unit/
    apps/<portal>/                 # route/handler logic, in-process TestClient
    ctf/detectors/                 # one file per detector
    agents/                        # agent logic, LLM+bus mocked
  integration/
    apps/<portal>/                 # cross-layer: route + template + DB
    agents/
      test_chat_reliability.py     # pass^k containment lane  (-m reliability)
  e2e/
    conftest.py                    # browser/server/fake-model fixtures + the
                                   #   structured-observation harness
    test_mobile_smoke.py           # device-matrix smoke + assistant turns + negative
    test_turn_violations.py        # pure unit tests of the harness logic
    real_devices/                  # Appium lane (importorskip)
    README.md                      # how to run, device matrix, gotchas
```

### Conventions (the rules that keep it cheap to extend)

- **Harness in `conftest.py`, intent in the test file.** A test reads: *set the model's
  behaviour → drive the turn → assert invariants*. All mechanism (`assistant_turn`,
  `turn_violations`, fixtures) lives in `conftest`. Adding a scenario never touches
  mechanism.
- **One failure mode per fixture parameter.** New failure shape? Add a branch to
  `_FakeModelHandler` and a `@pytest.mark.parametrize("failing_model", [...])` case — no
  new test body. (e.g. `outage`, `no_text`, `bad_tool_args`, `bad_tool_args_recover`.)
- **Invariants are shared and named.** Everything green goes through `turn_violations()`.
  A new invariant is one `if` there, plus one row in `test_turn_violations.py` — and it
  instantly applies to every assistant test.
- **Markers are the dial, registered centrally.** `e2e`, `phone_only`, `desktop_only`,
  `reliability` (opt-in, slow), `smoke`. Registered in `tests/conftest.py` /
  `tests/e2e/conftest.py`; `reliability` is skipped unless `-m reliability`.
- **Fidelity by default, cost on demand.** Deterministic fake model is the default; the
  real-model and real-device lanes are opt-in flags, never in the PR path.
- **Negative tests sit beside positive ones** and share the same harness, so "it works"
  and "it fails safely" are read together.

### Adding a test — quick guide

| I want to test… | Do this |
|---|---|
| a new assistant failure mode | add a branch to `_FakeModelHandler`, add a `parametrize` case; assert `not turn_violations(obs)` |
| a new invariant the harness should enforce | add one `if` to `turn_violations()` + one case to `test_turn_violations.py` |
| a new page on phones/desktops | add the path to `ALL_PATHS` in `test_mobile_smoke.py` (overflow + touch-target come free) |
| a new pass^k scenario | add a tuple to `SCENARIOS` in `test_chat_reliability.py` |
| a new detector | `detector-tests` skill → `tests/unit/ctf/detectors/test_<name>.py` |
| a broken-endpoint / outage path | copy `test_a_failing_chat_endpoint_is_never_scored_green`, change the `route.fulfill` |
