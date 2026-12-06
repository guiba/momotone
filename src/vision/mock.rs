//! A synthetic hand, so the instrument can be run without a webcam or the ONNX
//! models (`--mode mock`).
//!
//! The hand is driven by the **frame index**, not the wall clock. That is what makes
//! a mock run reproducible: N frames always show the same hand at the same place, so
//! a golden trace recorded from a mock run is a real reference rather than a
//! screenshot. The deadline clock in the pipeline still paces the loop, so the
//! telemetry stays honest even though the geometry is not time-based.
//!
//! Everything here is geometry only - no pixels, no model, no I/O.

use crate::core::{HandDetection, HandDetectionResult, Landmark};

/// Mock mode emulates a 30 fps camera so the telemetry looks real. The loop uses a
/// deadline rather than a flat sleep: macOS `thread::sleep(33 ms)` actually returns
/// after ~41 ms, so a naive sleep makes every mock number 25 % wrong.
pub const MOCK_CADENCE: std::time::Duration = std::time::Duration::from_millis(33);

/// The per-joint-step curl that folds a mock finger back onto its knuckle, so
/// every tip lands on its base and `extension` reads ~0: a fist for
/// [`crate::core::geometry::is_fist`]. The normal animation curls by at most
/// ~0.9, which a hand can hold for a whole run without ever closing.
const FIST_CURL: f32 = 4.5;

/// 0 outside the fist window, 1 in its middle: the pitch hand closes over
/// frames 90..120 (3.0..4.0 s at the mock cadence) with a 0.3 s ramp at each
/// edge, so the golden trace covers the mute end to end and the gate's
/// confirm/grace clocks see a hand closing and opening rather than a jump.
fn fist_window(t: f32) -> f32 {
    let ramp = |t: f32, lo: f32, hi: f32| ((t - lo) / (hi - lo)).clamp(0.0, 1.0);
    ramp(t, 3.0, 3.3) * (1.0 - ramp(t, 3.7, 4.0))
}

/// A synthetic, moving hand shaped like a real one: a wrist, a thumb and four
/// fingers, each a chain of joints that curls together over time.
///
/// `cx`/`cy` place the hand in the frame, so the same generator can produce the
/// pitch hand and the modulator hand - the second hand is built by the same code,
/// just at a different position and phase.
fn synthetic_hand(cx: f32, cy: f32, t: f32, curl: f32, thumb_angle: f32) -> HandDetection {
    let wrist = Landmark {
        x: cx,
        y: cy + 140.0,
        z: 0.0,
    };
    let thumb_cmc = Landmark {
        x: cx - 45.0,
        y: cy + 95.0,
        z: 0.0,
    };

    let mut landmarks = vec![wrist, thumb_cmc.clone()];
    landmarks.extend(finger_chain(thumb_cmc, thumb_angle, 95.0, curl, 3));

    let knuckles = [
        (cx - 25.0, cy + 90.0, -12.0, 130.0), // index
        (cx, cy + 90.0, 0.0, 140.0),          // middle
        (cx + 25.0, cy + 90.0, 12.0, 130.0),  // ring
        (cx + 48.0, cy + 90.0, 24.0, 110.0),  // pinky
    ];
    for (x, y, angle, length) in knuckles {
        let base = Landmark { x, y, z: 0.0 };
        landmarks.extend(finger_chain(base, angle, length, curl, 4));
    }

    let (mut minx, mut miny, mut maxx, mut maxy) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for landmark in &landmarks {
        minx = minx.min(landmark.x);
        maxx = maxx.max(landmark.x);
        miny = miny.min(landmark.y);
        maxy = maxy.max(landmark.y);
    }

    HandDetection {
        landmarks: Some(landmarks),
        r#box: Some((minx, miny, maxx - minx, maxy - miny)),
        score: 0.85 + 0.12 * (t * 0.6).sin(),
    }
}

/// The mock run's two hands.
///
/// The pitch hand sweeps almost the full 640 px view so the mock walk covers the
/// whole keyboard, low notes on the left and high notes on the right. The modulator
/// hand sits low in the frame and moves on a slower, different phase, so the two
/// hands are unambiguously distinct and their separation changes over the run -
/// which is what the inter-hand effect sources need to be exercised by the tests.
///
/// `pitch_slot` is which of the two hands plays notes; `UiCommand::SwapHands` trades
/// them, so the hands come back in role order rather than the order they were built in.
pub fn synthetic_detection(seconds: f64, pitch_slot: usize) -> HandDetectionResult {
    let t = seconds as f32;
    let pitch_x = 320.0 + 240.0 * (t * 0.7).sin();
    let pitch_y = 250.0 + 50.0 * (t * 0.45).cos();
    let modulator_x = 480.0 + 120.0 * (t * 0.31).cos();
    let modulator_y = 380.0 + 60.0 * (t * 0.9).sin();

    // The fist window closes the pitch hand's fingers; the modulator keeps its
    // own animation, so the mute is unambiguously a pitch-hand gesture.
    let fist = fist_window(t);
    let pitch_curl = (0.45 + 0.45 * (t * 1.1).sin()) * (1.0 - fist) + FIST_CURL * fist;

    let mut hands = vec![
        synthetic_hand(
            pitch_x,
            pitch_y,
            t,
            pitch_curl,
            55.0 + 25.0 * (t * 0.8).cos(),
        ),
        synthetic_hand(
            modulator_x,
            modulator_y,
            t * 1.3,
            0.45 + 0.45 * (t * 0.7 + 1.0).sin(),
            55.0 + 25.0 * (t * 1.1 + 2.0).cos(),
        ),
    ];
    if pitch_slot == 1 {
        hands.reverse();
    }

    HandDetectionResult {
        hands,
        frame_size: (640, 480),
        timings: Default::default(),
    }
}

/// Builds `joints` landmarks walking away from `base` in the given direction,
/// bending progressively according to `curl`. 0 degrees points straight up.
fn finger_chain(
    base: Landmark,
    angle_deg: f32,
    length: f32,
    curl: f32,
    joints: usize,
) -> Vec<Landmark> {
    let angle = angle_deg * std::f32::consts::PI / 180.0;
    let segment = length / joints as f32;

    let mut x = base.x;
    let mut y = base.y;
    let mut chain = Vec::with_capacity(joints);

    for i in 0..joints {
        let a = angle + curl * i as f32 * 0.35;
        x += a.sin() * segment;
        y -= a.cos() * segment;
        chain.push(Landmark { x, y, z: 0.0 });
    }

    chain
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::geometry::hand_geometry;

    #[test]
    fn synthetic_hand_has_21_landmarks() {
        let detection = synthetic_detection(1.0, 0);
        let landmarks = detection.pitch().unwrap().landmarks.as_ref().unwrap();
        assert_eq!(
            landmarks.len(),
            21,
            "MediaPipe order: wrist, thumb x5, then 4 x 4"
        );
        assert!(
            detection.pitch().unwrap().r#box.is_some(),
            "the mock hand carries a box"
        );
    }

    #[test]
    /// The mock run has two hands, and they are not the same hand: the modulator is
    /// far enough from the pitch hand that the slot assignment cannot confuse them.
    fn the_mock_run_reports_two_distinct_hands() {
        let detection = synthetic_detection(1.0, 0);
        assert_eq!(detection.hands.len(), 2, "mock mode drives both slots");
        let pitch = detection.pitch().unwrap().r#box.unwrap();
        let modulator = detection.modulator().unwrap().r#box.unwrap();
        let (px, py) = crate::core::box_centre(pitch);
        let (mx, my) = crate::core::box_centre(modulator);
        let distance = ((px - mx).powi(2) + (py - my).powi(2)).sqrt();
        assert!(
            distance > 60.0,
            "the mock hands sit at ({px:.0}, {py:.0}) and ({mx:.0}, {my:.0})"
        );
    }

    #[test]
    fn synthetic_hand_geometry_is_sane() {
        let landmarks = synthetic_detection(2.0, 0)
            .pitch()
            .unwrap()
            .landmarks
            .clone()
            .unwrap();
        let geometry = hand_geometry(&landmarks).unwrap();
        assert!(geometry.palm_length > 0.0);
        assert!(geometry.spread > 0.0);
        // A synthetic hand with fingers longer than the thumb, as built above.
        assert!(geometry.extension[1] > geometry.extension[0]);
    }

    #[test]
    fn the_synthetic_hand_curls_over_time() {
        // The whole point of the mock is that it moves: a curling finger changes the
        // thumb-index spread, which is what the volume is derived from.
        let open = hand_geometry(
            synthetic_detection(0.4, 0)
                .pitch()
                .unwrap()
                .landmarks
                .as_ref()
                .unwrap(),
        )
        .unwrap();
        let closed = hand_geometry(
            synthetic_detection(1.9, 0)
                .pitch()
                .unwrap()
                .landmarks
                .as_ref()
                .unwrap(),
        )
        .unwrap();
        assert!(
            (open.spread - closed.spread).abs() > 0.05,
            "the mock hand has to actually move, or the tests prove nothing"
        );
    }

    #[test]
    fn the_mock_run_closes_a_fist_window_for_the_mute_gate() {
        let geometry = |t: f64| {
            hand_geometry(
                synthetic_detection(t, 0)
                    .pitch()
                    .unwrap()
                    .landmarks
                    .as_ref()
                    .unwrap(),
            )
            .unwrap()
        };
        assert!(
            !crate::core::geometry::is_fist(&geometry(1.0)),
            "the run opens outside the window"
        );
        assert!(
            !crate::core::geometry::is_fist(&geometry(2.0)),
            "before the window the hand is open"
        );
        assert!(
            crate::core::geometry::is_fist(&geometry(3.5)),
            "inside the window the pitch hand is a fist"
        );
        // The modulator keeps playing through the window: the mute belongs to
        // the pitch hand alone.
        assert!(
            !crate::core::geometry::is_fist(
                &hand_geometry(
                    synthetic_detection(3.5, 0)
                        .modulator()
                        .unwrap()
                        .landmarks
                        .as_ref()
                        .unwrap()
                )
                .unwrap()
            ),
            "the modulator hand stays open"
        );
    }

    #[test]
    fn the_same_frame_number_gives_the_same_hand() {
        // `Landmark` is not `PartialEq` - the coordinates are floats - so the
        // comparison is on the numbers themselves.
        let a = synthetic_detection(2.0, 0)
            .pitch()
            .unwrap()
            .landmarks
            .clone()
            .unwrap();
        let b = synthetic_detection(2.0, 0)
            .pitch()
            .unwrap()
            .landmarks
            .clone()
            .unwrap();
        for (left, right) in a.iter().zip(b.iter()) {
            assert_eq!((left.x, left.y), (right.x, right.y));
        }
    }
}
