# Fist-Mute Design — momotone

*A plan for making a closed fist a mute gesture: hold the fist, the instrument goes
silent; open the hand, it resumes.*

**Status:** implemented on `feat/fist-mute` (PR #15). The threshold
`FIST_EXTENSION = 0.55` is still uncalibrated on real hands - §1's measurement step
(`--image` + `--debug` on fist photos) is the one part of this plan left open.

Grounded in the current tree: `src/core/geometry.rs` (the per-finger extension the fist is
measured from), `src/core/detection_gate.rs` (the two-sided debounce the fist gate reuses),
`src/gesture/estimator.rs` (`HandState`, the one place hand state is decided),
`src/pipeline.rs` (`dispatch_gesture` / `release`, the silence path),
`src/core/types.rs` (the three-variant `Performance`), `src/vision/mock.rs` (the synthetic
hands the CI trace runs), `src/dashboard/metrics.rs` (the snapshot the HUD reads).

---

## TL;DR

Everything a fist-mute needs already exists in the tree; the feature is mostly wiring:

| Piece | What already exists | What is new |
| :--- | :--- | :--- |
| Fist measurement | `HandGeometry::extension` — tip-to-knuckle over palm length; the module doc already says a folded finger reads ~0.3 and a straight one ~1.1 | A pure `is_fist()` over the four fingers, one threshold constant |
| Debounce | `DetectionGate::observe` — confirm N frames to enter, survive M misses to leave; exactly the two-sided hysteresis a thresholded gesture needs | A second gate instance with its own constants, fed `is_fist` |
| Silence | `Pipeline::release()` — announces `Performance::Release` exactly once; the synthesizer envelopes out over 60 ms, MIDI gets one note-off | One line at the top of `dispatch_gesture`: muted hand → `release()` |
| Cost | `hand_geometry` is already computed per frame by the estimator | ~0 ms per frame; the work is hysteresis tuning, test-pose auditing and the HUD indicator |

The key insight: **the fist is not a new signal.** It is a read of geometry the estimator
already produces, gated by a debounce pattern the estimator already uses, silencing through
a release path the pipeline already owns. Nothing new crosses the bus, and no sink changes.

---

## Decisions log

| Question | Decision | Why |
| :--- | :--- | :--- |
| Hold vs. toggle | **Hold** | A tap-to-toggle fist is ambiguous (one fist frame vs. a deliberate tap) and can desync from what the player sees on stage. Hold behaves like touching a string: fist down = silent, hand open = sound resumes. |
| Which hand | **The pitch hand (slot 0)** | The modulator hand already drives the effect chain through gap and openness; making its fist mute would collide with those gestures. |
| Silence mechanism | **The existing release path** | `release()` is already the "silence exactly once" mechanism. A `Performance::Mute` variant would be a fourth vocabulary item in `types.rs` and every sink would have to learn it; `Release` already means "stop sounding" to all of them. |
| Fist test | **Four fingers, thumb excluded** | Thumb position varies across fist styles (wrapped over the fingers vs. tucked against the palm); including it makes the threshold fragile. The four fingers curl unambiguously. |
| Default | **On**; `--fist-mute off` to disable | It is the feature; the flag is the escape hatch for players who never fist. The committed mock trace is unaffected unless the mock hands ever form a fist (they do not today — verified when the mock gains its fist window). |
| Hysteresis | **`DetectionGate::new(3, 5)` on the fist** | Asymmetric on purpose: entering mute crisp (~100 ms at 30 fps), leaving patient so a one-frame finger slip does not unmute mid-phrase. Same pattern as the presence gate (2/3), wider because a fist is held, not glanced. |
| Effect chain while muted | **Keeps running** | The voice is released, so nothing sounds; the chain's parameters still track the modulator hand and stay coherent for the moment the hand opens. Freezing it would desync the chain from the hand on unmute. |

---

## 1. Detection — `src/core/geometry.rs`

A new pure function next to `hand_geometry`:

```rust
pub const FIST_EXTENSION: f32 = 0.55;

/// A closed fist: all four fingers curled. The thumb is deliberately not
/// part of the test - its position varies across fist styles (wrapped over
/// the fingers, tucked against the palm), and including it makes the
/// threshold fragile. `extension` is tip-to-knuckle over palm length, so a
/// folded finger reads ~0.3 and a straight one ~1.1 (see `HandGeometry`).
pub fn is_fist(geometry: &HandGeometry) -> bool {
    geometry.extension[1..].iter().all(|&e| e < FIST_EXTENSION)
}
```

- **Threshold calibration is a measurement, not a guess.** The repo's rule is that behaviour
  claims carry numbers: measure fist vs. open-hand extension on a handful of real photos
  (`cargo run -- --image <photo> --max-frames 1 --debug` prints the landmark geometry) and
  record the spread here once the branch exists. 0.55 sits well between the documented
  ~0.3 (folded) and ~1.1 (straight) with room for a loose fist.
- Orientation-independent for free: `extension` is normalised by palm length, so the test
  works at any distance, resolution and hand tilt — the same property `spread` and
  `proximity_ratio` already rely on.
- Works for both tracker backends: the pose model reports MediaPipe-ordered landmarks, so
  `hand_geometry` is backend-agnostic already.
- Tests: a synthetic folded pose (a `fist_hand()` variant of the existing `upright_hand`
  helper, tips pulled to the knuckles), an open hand, and one case just above and just below
  the threshold.

## 2. Gate and state — `src/gesture/estimator.rs`

The estimator is the single source of truth about a hand, so the fist lives there and nowhere
else:

- `HandState` gains `pub muted: bool`.
- A second gate, separate from the presence gate:
  `fist_gate: DetectionGate::new(FIST_CONFIRM_FRAMES, FIST_GRACE_FRAMES)` (3 / 5), fed
  `is_fist(&geometry)` on every present frame. `observe` already means "enter after N
  consecutive frames, survive M non-fist frames", so no new gate type is needed.
- The gate resets inside `reset()` alongside the tip smoother: a hand that leaves the view is
  **not** a mute, and a re-entering hand must earn the fist window again.
- `volume` stays raw — what the hand asks for, whatever the model — and the *pipeline* gates
  dispatch. The estimator keeps no policy about what a mute means to the outputs.
- While muted the estimator keeps updating everything else (tip, proximity, geometry), so the
  HUD's hand cards stay live and the unmute is not a jump.
- Tests: a two-frame fist blip does not mute; a sustained fist does; opening the hand after
  the grace window unmutes; losing the hand clears the mute.

## 3. Enforcement — `src/pipeline.rs`

One line at the top of `dispatch_gesture`, before the strategy runs:

```rust
if state.muted {
    return self.release();
}
```

- Both strategies are covered by that single gate: `FingerPositionStrategy::process` and the
  theremin are both called from `dispatch_gesture`, and `release()` is already the
  silence-exactly-once path (the `gesture_active` flag stops a 30 Hz release storm).
- `update_tracking` copies `pitch.muted` into the snapshot (`FrameMetrics`) so the HUD can
  show it; nothing in the frame loop reads the fist otherwise.
- **The delay tail is a feature, not a leak.** The synthesizer's comb-delay ring repeats the
  pre-release signal for a few hundred ms while feedback is on. With the voice released that
  decays like a note released into an echo — musically correct, and the reason mute is
  implemented as a release rather than a hard amplitude zero.
- The modulation chain is untouched while muted (see decisions log).

## 4. Config and feedback

- CLI: `--fist-mute` (default on), wired `main` → `Pipeline` → estimator through a setter in
  the same shape as `set_volume`, so the flag can never disagree with a future runtime toggle.
- Dashboard: `FrameMetrics` gains `muted`; the header carries a small "muted" chip next to the
  status line and the status card a row for it. No canvas work, no new subscription — the
  existing 33 ms tick already clones the snapshot.
- Docs: README flags table, CHANGELOG under Unreleased.

## 5. Tests and gates

- The three unit layers above: `is_fist` on synthetic poses (geometry.rs), the gate's
  hysteresis (estimator.rs), and a pipeline test that a muted hand dispatches `Release` and
  no `Note`, then resumes on unmute — following the existing
  `a_picker_change_reaches_the_sinks_while_the_loop_is_running` pattern.
- **Audit the existing synthetic poses first.** The test hands in `estimator.rs`
  (`hand_with_palm`) collapse every tip onto its knuckle row, and the pipeline tests build
  hands the same way: under a default-on gate those poses would read as fists and start
  failing dispatch tests for the wrong reason. They must be made open-palmed (tips extended)
  or the affected tests must disable the flag explicitly. This is the one place the feature
  can break existing tests, and it is a test-data fix, not a behaviour fix.
- **Mock gains a fist window** (proposed frames 90–120 of `synthetic_detection`) so
  `make mock-trace-check` covers mute end-to-end on CI with no camera and no models. The
  trace is committed precisely for this: regenerate `fixtures/mock_trace.json` and read the
  diff before accepting it.
- `make verify` + CI as usual.

## 6. Docs

README flags table, CHANGELOG under Unreleased, AGENTS.md (the data-flow section and the
geometry/estimator/pipeline rows of the module table), and a ROADMAP entry for the follow-ups
below.

---

## Follow-ups (out of scope for the first branch)

- **Dashboard toggle** for the mute gesture, through `RuntimeConfig` + `UiCommand` like the
  effect toggles, once players have felt the hold semantics.
- **Thumb-inclusive fist** behind a second constant, if the four-finger test proves too loose
  on real hands (a "pointing" hand with a tucked thumb should *not* mute).
- **Per-hand mute** (the modulator hand's fist silencing the chain) — rejected for now: it
  collides with the gap/openness gestures the modulator already owns.
- **Threshold numbers** measured on real photos, recorded in §1.

## Out of scope

Polyphony, MIDI modulation and any second melodic voice remain deferred (see
`SECOND_HAND_PLAN.md`); mute is a gate on the existing monophonic voice, not a change to it.