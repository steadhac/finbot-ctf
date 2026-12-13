# Browser end-to-end tests (phones first, then desktops)

Browser tests that drive the real FinBot app through emulated phones and
desktop browsers.

They exist because of a live demo at a security conference where sign-in and
navigation broke on attendees' phones while working fine on laptops. Desktop
tests alone could not have caught it, so phones come first. The desktops run
the same paths so that a fix for one screen size doesn't break the other.

## Running them

```bash
pytest tests/e2e/                        # headless, all four devices
pytest tests/e2e/ --headed --slowmo 500  # watch it happen
pytest tests/e2e/ -k iphone              # one device only
pytest tests/e2e/ -k desktop             # desktops only
pytest tests/e2e/ --browser chromium     # only Chromium installed: every device on it
```

No setup needed beyond `uv sync` and `playwright install chromium webkit firefox`. The suite
boots its own server on a free port against a throwaway SQLite database, so it
never touches your local `finbot.db`.

## When something fails

Record a trace, then open it:

```bash
pytest tests/e2e/ --tracing on
playwright show-trace test-results/<test-name>/trace.zip
```

The trace viewer gives you a timeline with a DOM snapshot at every step, plus
network and console logs. For layout bugs it is far more useful than a
screenshot — you can inspect the element that was off screen and see the
computed styles that put it there.

`--video on` and `--screenshot on` also work.

## What is covered

| Test | Guards against |
|---|---|
| `test_agreement_gate_is_usable` | The entry screen being untappable — the first thing an attendee touches |
| `test_magic_link_login_completes` | Sign-in breaking |
| `test_sidebar_navigation_is_reachable` | Phones only: the ☰ menu being unreachable, so no navigation exists |
| `test_sidebar_links_are_visible_on_desktop` | Desktops only: nav links missing at desktop width |
| `test_no_horizontal_overflow` | Pages wider than the screen |
| `test_primary_controls_meet_touch_target` | Controls too small to hit (see below) |
| `test_assistant_answers_a_message` | A player asking the assistant something and never seeing an answer |

Every test runs once per device in `DEVICES` (conftest.py), except those
marked `phone_only` or `desktop_only`:

| Device | Engine | Kind |
|---|---|---|
| iPhone 13 | WebKit (Safari's engine) | phone |
| Pixel 5 | Chromium | phone |
| Desktop Chrome | Chromium | desktop |
| Desktop Firefox | Firefox | desktop |

**Target size.** Phones need 44px: Apple's Human Interface Guidelines and
WCAG 2.2 SC 2.5.5 *Target Size (Enhanced)*, level AAA. Desktops need 24px:
WCAG 2.2 SC 2.5.8 *Target Size (Minimum)*, level AA, which is the rule for a
mouse pointer. 2.5.8 is the 24px rule, not 44px.

## How the devices are emulated

The suite uses Playwright's built-in device profiles (`playwright.devices`),
applied to every page through `browser_context_args` in conftest.py. A
profile sets:

| Setting | iPhone 13 | Pixel 5 | Effect |
|---|---|---|---|
| `viewport` | 390 × 664 | 393 × 727 | Screen size in CSS pixels, so layouts reflow as on the phone |
| `device_scale_factor` | 3 | 2.75 | Pixel density — iPhone screenshots come out 1170 px wide |
| `is_mobile` | yes | yes | Mobile layout, including the `viewport` meta tag |
| `has_touch` | yes | yes | Touch events, so taps behave like a finger rather than a mouse |
| `user_agent` | iPhone, iOS 15 | Android 11, Chrome | The server sees that phone |
| `default_browser_type` | WebKit | Chromium | The engine the real phone uses |

The desktop profiles are 1280 × 720 at a scale factor of 1, not mobile and
without touch, so they get the desktop layout and mouse clicks.

Each device runs on its profile's engine. pytest-playwright would run every
test on every engine, so conftest.py drops the mismatched pairs; test IDs read
`iphone-13-webkit`, `pixel-5-chromium`, `desktop-chrome-chromium` and
`desktop-firefox-firefox`. Playwright can't emulate a phone in Firefox, so
Firefox only appears as a desktop.

Playwright ships 143 profiles — iPhones, iPads, Pixels, Galaxy phones, and
landscape variants — so any of them can go in `DEVICES`. It can also emulate
dark mode (`color_scheme`), locale and time zone, geolocation and offline
mode.

Emulation does not reproduce the phone's own keyboard covering inputs,
Safari's address bar and toolbar, real device CPU and memory, or switching
between apps (tapping the magic link in a mail app). Those need an iOS
Simulator, an Android emulator or a real device.

## The vendor and the assistant

A fresh namespace has no vendor, and the vendor portal needs one. The
`vendor_page` fixture registers one through the real API
(`POST /vendor/api/v1/vendors/register`, with the CSRF token from
`/api/session/status`), as the signed-in user. Registering also selects it.
The fixture stays on the API on purpose: `/vendor/select-vendor` redirects a
vendor-less user to onboarding from its own script, and racing that redirect
made the test pass or fail depending on timing.

The assistant needs a model to answer. The suite never calls a real one:

- **The chat assistant** calls the OpenAI client directly, which honours
  `OPENAI_BASE_URL`. The `fake_model` fixture runs a small local server there
  that streams a fixed reply and records every request, so the test can check
  both that the answer appears and that the model received the question.
- **Background agents** (onboarding runs after registration) use finbot's
  mock provider through `LLM_PROVIDER=mock`.

No API key is needed, and the reply is the same on every run.

## Adding to it

**Another device:** add its Playwright name and engine to `PHONES` or
`DESKTOPS` (the engine is the profile's `default_browser_type`). Every test
picks it up automatically. `"Desktop Safari": "webkit"` is the obvious next
desktop.

**A check that only makes sense on one kind of device:** mark the test
`@pytest.mark.phone_only` or `@pytest.mark.desktop_only`.

**Another page:** add the path to `CORE_PATHS` for overflow coverage, or write
a test using the `logged_in_page` fixture, which hands you an authenticated
page with the participation agreement already accepted.

**A vendor-portal page:** use `vendor_page` instead. It also selects a vendor,
since the vendor portal redirects everything to `/vendor/select-vendor` until
one is chosen.

## Known gaps

**WebKit here is Safari's engine, not iOS Safari.** Playwright's WebKit is a
desktop build of the engine iOS uses, so it catches rendering and JavaScript
differences, but not iOS-level behaviour (see the list above). That still
needs a simulator or a real device.

The suite covers the CTF portal and the public pages. Admin, Dark Lab and Labs
are untested on any device.
