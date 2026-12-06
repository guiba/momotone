//! One place that decides *where the hand is*.
//!
//! The tracker hands over raw keypoints for a frame. The estimator is the only
//! thing that turns them into the state a strategy is allowed to read:
//!
//! * **presence** - debounced, because the detector's anchor score flickers
//!   around the threshold and a raw compare clicks the note on and off;
//! * **continuity** - inside the grace window the last known keypoints are reused,
//!   so a one-frame dropout is inaudible;
//! * **the tip** - the index fingertip, EMA-smoothed, which is what the pitch is
//!   read from;
//! * **the loudness** - proximity by default (how big the hand looks), pinch as an
//!   alternative, or a blend of the two; see `VolumeModel`;
//! * **the geometry** - spread, per-finger extension, tilt, palm length.
//!
//! Before this, the pipeline, each strategy and the dashboard each carried their
//! own copy of "the current hand": the gate in the pipeline, the tip smoother in
//! every strategy, the geometry recomputed in two places. Now there is one.

use crate::core::detection_gate::DetectionGate;
use crate::core::geometry::{hand_geometry, is_fist, HandGeometry};
use crate::core::instrument::VolumeModel;
use crate::core::{HandDetection, Landmark};
use crate::gesture::{
    proximity_level, proximity_ratio, spread_volume, volume_for, APPROACH_EMA_ALPHA,
    APPROACH_FULL_BAND_FRAMES, PITCH_EMA_ALPHA, PROXIMITY_EMA_ALPHA,
};

/// Frames of solid sighting before a gesture starts, and frames of missed
/// detections it may survive before it is released.
const CONFIRM_FRAMES: u32 = 2;
const GRACE_FRAMES: u32 = 3;

/// The fist gate is wider than the presence gate on purpose: a fist is held,
/// not glanced at. Three consecutive curled-finger frames (~100 ms at 30 fps)
/// confirm the mute, and five open-hand frames tolerate a slip before the
/// voice comes back, so one noisy frame cannot unmute mid-phrase.
const FIST_CONFIRM_FRAMES: u32 = 3;
const FIST_GRACE_FRAMES: u32 = 5;

/// A hand, resolved. Everything a strategy needs, in frame pixels.
#[derive(Debug, Clone, Default)]
pub struct HandState {
    /// True when a gesture is live - either sighted this frame, or still inside
    /// the grace window.
    pub present: bool,
    /// The 21 MediaPipe landmarks, or the last ones seen while `present`.
    pub landmarks: Vec<Landmark>,
    /// `(x, y, w, h)` of the hand box, in frame pixels.
    pub hand_box: Option<(f32, f32, f32, f32)>,
    /// Size of the frame those pixels live in.
    pub frame_size: (usize, usize),
    /// Detector confidence of the frame that produced these keypoints.
    pub confidence: f32,
    /// EMA-smoothed index fingertip - the pitch anchor.
    pub tip: (f32, f32),
    /// Thumb-to-index spread, 0.0 (pinched) to 1.0 (full volume).
    pub volume: f32,
    /// How close the hand looks, smoothed and mapped through the proximity band,
    /// 0.0 (far) to 1.0 (at the lens).
    pub proximity: f32,
    /// The same proximity before it was smoothed through the band, in palm lengths
    /// per frame: useful for reading the calibration on a live run.
    pub proximity_ratio: f32,
    /// -1.0 (moving away at the fastest rate the band counts) .. 1.0 (approaching).
    pub approach: f32,
    /// Geometry-derived resolution-independent hand descriptors for the dashboard.
    pub geometry: HandGeometry,
    /// Mean per-landmark displacement from the previous frame, in pixels: how
    /// noisy the model is right now.
    pub jitter_px: f32,
    /// True while the pitch hand's closed fist holds the instrument silent.
    /// Debounced by its own gate, and only ever true when the run has the
    /// fist-mute gesture armed.
    pub muted: bool,
}

/// The pipeline's single source of truth about the hand. One instance per run; it
/// is only ever touched by the frame thread, so it needs no interior locking.
pub struct HandEstimator {
    gate: DetectionGate,
    tip: Option<(f32, f32)>,
    previous_landmarks: Vec<Landmark>,
    previous_box: Option<(f32, f32, f32, f32)>,
    previous_confidence: f32,
    /// Which signal is loudness this run, and the band it is mapped through.
    volume_model: VolumeModel,
    near: f32,
    far: f32,
    /// EMA of the proximity level and the previous value, from which the approach
    /// rate is taken.
    proximity: Option<f32>,
    previous_proximity: f32,
    approach: f32,
    /// The fist-mute debounce, separate from the presence gate.
    fist_gate: DetectionGate,
    /// Whether the run has the fist-mute gesture armed at all.
    fist_mute: bool,
}

impl Default for HandEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl HandEstimator {
    pub fn new() -> Self {
        Self {
            gate: DetectionGate::new(CONFIRM_FRAMES, GRACE_FRAMES),
            tip: None,
            previous_landmarks: Vec::new(),
            previous_box: None,
            previous_confidence: 0.0,
            volume_model: VolumeModel::Proximity,
            near: crate::gesture::PROXIMITY_NEAR,
            far: crate::gesture::PROXIMITY_FAR,
            proximity: None,
            previous_proximity: 0.0,
            approach: 0.0,
            fist_gate: DetectionGate::new(FIST_CONFIRM_FRAMES, FIST_GRACE_FRAMES),
            fist_mute: true,
        }
    }

    /// Arm or disarm the fist-mute gesture without rebuilding the estimator, so
    /// the tip and proximity smoothing are undisturbed. The gate keeps its
    /// history either way: a run that disarms and re-arms mid-sweep resumes from
    /// what the hand was doing, not from a clean slate.
    pub fn set_fist_mute(&mut self, on: bool) {
        self.fist_mute = on;
    }

    /// Re-arm the loudness model without rebuilding the estimator, so a picker
    /// click mid-sweep does not disturb the fingertip smoothing.
    pub fn set_volume(&mut self, model: VolumeModel, near: f32, far: f32) {
        self.volume_model = model;
        self.near = near;
        self.far = far;
    }

    /// Resolve one hand of a frame into the state the strategies read.
    ///
    /// `hand` is `None` when the detector found no hand in this slot this frame: the
    /// gate then runs out its grace window, which is how a one-frame dropout stays
    /// inaudible.
    pub fn update(
        &mut self,
        hand: Option<&HandDetection>,
        frame_size: (usize, usize),
    ) -> HandState {
        let present = self
            .gate
            .observe(hand.and_then(|h| h.landmarks.as_ref()).is_some());
        if !present {
            self.reset();
            return HandState {
                present: false,
                frame_size,
                ..HandState::default()
            };
        }

        // Either sighted this frame, or inside the grace window and carried over
        // from the last one.
        let landmarks = match hand.and_then(|h| h.landmarks.as_ref()) {
            Some(landmarks) => landmarks.clone(),
            None => self.previous_landmarks.clone(),
        };
        let hand_box = hand.and_then(|h| h.r#box).or(self.previous_box);
        let confidence = match hand {
            Some(hand) if hand.landmarks.is_some() => hand.score,
            _ => self.previous_confidence,
        };

        let jitter_px = landmark_jitter(&self.previous_landmarks, &landmarks);
        let tip = self.smooth_tip(landmarks.get(8));
        let geometry = hand_geometry(&landmarks).unwrap_or_default();
        // The gate is observed even while the gesture is disarmed, so its
        // history stays honest: re-arming mid-sweep resumes from what the hand
        // was doing.
        let fist = self.fist_gate.observe(is_fist(&geometry));
        let muted = self.fist_mute && fist;
        let ratio = proximity_ratio(&geometry, frame_size);
        let proximity = self.smooth_proximity(proximity_level(ratio, self.near, self.far));
        let pinch = spread_volume(&landmarks, hand_box);
        let volume = volume_for(self.volume_model, proximity, pinch);

        self.previous_landmarks.clone_from(&landmarks);
        self.previous_box = hand_box;
        self.previous_confidence = confidence;

        HandState {
            present: true,
            landmarks,
            hand_box,
            frame_size,
            confidence,
            tip,
            volume,
            proximity,
            proximity_ratio: ratio,
            approach: self.approach,
            geometry,
            jitter_px,
            muted,
        }
    }

    /// A gesture that ends (or never starts) must not leave the smoother holding
    /// a stale position, or the next sighting is dragged back to where the hand
    /// was before it left.
    fn reset(&mut self) {
        self.tip = None;
        self.previous_landmarks.clear();
        self.previous_box = None;
        self.previous_confidence = 0.0;
        self.proximity = None;
        self.previous_proximity = 0.0;
        self.approach = 0.0;
        // A hand that left the view is not a mute: a re-entering hand has to
        // earn the fist window again, like every other smoother.
        self.fist_gate = DetectionGate::new(FIST_CONFIRM_FRAMES, FIST_GRACE_FRAMES);
    }

    /// One EMA step on the proximity level, plus the approach rate it implies. The
    /// rate is measured on the *smoothed* level, so landmark noise cannot register
    /// as the hand charging towards the camera.
    fn smooth_proximity(&mut self, level: f32) -> f32 {
        let Some(previous) = self.proximity else {
            // First sighting: there is no history to measure a rate against, so the
            // hand cannot be "approaching" on the frame it appears.
            self.proximity = Some(level);
            self.previous_proximity = level;
            self.approach = 0.0;
            return level;
        };
        let smoothed = previous + PROXIMITY_EMA_ALPHA * (level - previous);
        let full_band_step = 1.0 / APPROACH_FULL_BAND_FRAMES;
        let rate = ((smoothed - self.previous_proximity) / full_band_step).clamp(-1.0, 1.0);
        self.approach += APPROACH_EMA_ALPHA * (rate - self.approach);
        self.proximity = Some(smoothed);
        self.previous_proximity = smoothed;
        smoothed
    }

    /// One EMA step on the index fingertip. `alpha = 0.35` is a ~3 frame time
    /// constant: fast enough to follow a deliberate sweep, slow enough to swallow
    /// per-frame landmark jitter.
    fn smooth_tip(&mut self, tip: Option<&Landmark>) -> (f32, f32) {
        let Some(tip) = tip else {
            self.tip = None;
            return (0.0, 0.0);
        };
        let smoothed = match self.tip {
            Some((previous_x, previous_y)) => (
                previous_x + PITCH_EMA_ALPHA * (tip.x - previous_x),
                previous_y + PITCH_EMA_ALPHA * (tip.y - previous_y),
            ),
            None => (tip.x, tip.y),
        };
        self.tip = Some(smoothed);
        smoothed
    }
}

/// Mean per-landmark displacement between two frames: a direct read of how noisy
/// the model is, independent of the smoothing that hides it from the pitch.
fn landmark_jitter(previous: &[Landmark], current: &[Landmark]) -> f32 {
    if previous.len() != current.len() || current.is_empty() {
        return 0.0;
    }
    let total: f32 = previous
        .iter()
        .zip(current)
        .map(|(a, b)| ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt())
        .sum();
    total / current.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn landmark(x: f32, y: f32) -> Landmark {
        Landmark { x, y, z: 0.0 }
    }

    /// A 21-point hand whose index tip (8) is at `(tip_x, tip_y)`, thumb tip (4)
    /// at `thumb_x`, wrist at `(300, 340 + palm)` and middle knuckle (9) at
    /// `(300, 340)` - so `palm` is exactly the palm length the proximity model reads.
    fn hand_with_palm(tip_x: f32, tip_y: f32, thumb_x: f32, palm: f32) -> HandDetection {
        let landmarks = (0..21)
            .map(|i| match i {
                0 => landmark(300.0, 340.0 + palm),           // wrist
                4 => landmark(thumb_x, tip_y),                // thumb tip
                8 => landmark(tip_x, tip_y),                  // index tip
                9 => landmark(300.0, 340.0),                  // middle MCP - the palm reference
                _ => landmark(300.0 + i as f32 * 4.0, 340.0), // the other knuckles
            })
            .collect();
        HandDetection {
            landmarks: Some(landmarks),
            r#box: Some((200.0, 140.0, 200.0, 200.0)),
            score: 0.9,
        }
    }

    fn hand(tip_x: f32, tip_y: f32, thumb_x: f32) -> HandDetection {
        hand_with_palm(tip_x, tip_y, thumb_x, 80.0)
    }

    /// A 21-point closed fist: palm 80 px (wrist at `(300, 340 + palm)`, middle
    /// MCP at `(300, 340)`), four fingers curled so each tip sits 0.4 palm
    /// lengths from its knuckle, thumb tucked against the palm. The index tip
    /// is curled with the rest - a fist has no pointing finger.
    fn fist(palm: f32) -> HandDetection {
        let knuckles = [275.0, 300.0, 325.0, 348.0];
        let mut landmarks = vec![landmark(300.0, 340.0 + palm)];
        // Thumb: CMC, MCP, IP, tip, tucked against the palm.
        landmarks.push(landmark(275.0, 340.0 + palm * 0.3));
        landmarks.push(landmark(275.0, 340.0 + palm * 0.2));
        landmarks.push(landmark(275.0, 340.0 + palm * 0.1));
        landmarks.push(landmark(275.0, 340.0));
        for &kx in &knuckles {
            landmarks.push(landmark(kx, 340.0)); // MCP
            landmarks.push(landmark(kx, 340.0 - palm * 0.2)); // PIP
            landmarks.push(landmark(kx, 340.0 - palm * 0.35)); // DIP
            landmarks.push(landmark(kx, 340.0 - palm * 0.4)); // tip
        }
        HandDetection {
            landmarks: Some(landmarks),
            r#box: Some((200.0, 140.0, 200.0, 200.0)),
            score: 0.9,
        }
    }

    const FRAME: (usize, usize) = (640, 480);

    /// Two sightings, because the gate needs two before a gesture counts as live.
    fn seen(estimator: &mut HandEstimator, palm: f32) -> HandState {
        estimator.update(Some(&hand_with_palm(300.0, 240.0, 440.0, palm)), FRAME);
        estimator.update(Some(&hand_with_palm(300.0, 240.0, 440.0, palm)), FRAME)
    }

    #[test]
    /// A single blip is not a gesture; two sightings in a row are.
    fn a_blip_is_not_a_hand_but_two_sightings_are() {
        let mut estimator = HandEstimator::new();
        assert!(
            !estimator
                .update(Some(&hand(300.0, 240.0, 440.0)), FRAME)
                .present
        );
        assert!(
            estimator
                .update(Some(&hand(300.0, 240.0, 440.0)), FRAME)
                .present
        );
    }

    #[test]
    /// Inside the grace window the keypoints survive, so a dropout does not make
    /// the synthesizer stutter; after it the hand is gone.
    fn the_grace_window_carries_the_last_keypoints() {
        let mut estimator = HandEstimator::new();
        estimator.update(Some(&hand(300.0, 240.0, 440.0)), FRAME);
        let live = estimator.update(Some(&hand(300.0, 240.0, 440.0)), FRAME);
        assert!(live.present && live.landmarks.len() == 21);

        let carried = estimator.update(None, FRAME);
        assert!(carried.present, "one missed frame is still a gesture");
        assert_eq!(carried.landmarks.len(), 21, "carried over, not cleared");

        let gone = estimator.update(None, FRAME);
        assert!(gone.present, "still inside the three frame grace window");

        estimator.update(None, FRAME);
        estimator.update(None, FRAME);
        let released = estimator.update(None, FRAME);
        assert!(!released.present, "the grace window ran out");
        assert!(released.landmarks.is_empty());
    }

    #[test]
    /// The tip is smoothed: a still hand that jitters gives a far steadier
    /// average than the raw samples, and a deliberate sweep still arrives.
    fn smoothing_steadies_the_tip_but_still_follows_a_sweep() {
        let mut estimator = HandEstimator::new();
        estimator.update(Some(&hand(300.0, 240.0, 440.0)), FRAME);
        estimator.update(Some(&hand(300.0, 240.0, 440.0)), FRAME);

        let jitter = [280.0, 320.0, 280.0, 320.0, 280.0, 320.0, 280.0, 320.0];
        let smoothed: Vec<f32> = jitter
            .iter()
            .map(|&x| estimator.update(Some(&hand(x, 240.0, 440.0)), FRAME).tip.0)
            .collect();
        let spread_of = |values: &[f32]| {
            values.iter().max_by(|a, b| a.total_cmp(b)).unwrap()
                - values.iter().min_by(|a, b| a.total_cmp(b)).unwrap()
        };
        assert!(
            spread_of(&smoothed) < spread_of(&jitter),
            "raw {jitter:?} swings {}, smoothed {smoothed:?} swings {}",
            spread_of(&jitter),
            spread_of(&smoothed)
        );

        // A real sweep across the frame gets there, lag and all.
        let mut x = 320.0;
        while x <= 640.0 {
            estimator.update(Some(&hand(x, 240.0, 440.0)), FRAME);
            x += 20.0;
        }
        let tip = estimator
            .update(Some(&hand(640.0, 240.0, 440.0)), FRAME)
            .tip
            .0;
        assert!(
            tip > 500.0,
            "the smoother never caught up with the sweep: {tip}"
        );
    }

    #[test]
    /// Losing the hand resets the smoother, so the next sighting is not dragged
    /// back towards where the hand was before it left.
    fn losing_the_hand_resets_the_smoother() {
        let mut estimator = HandEstimator::new();
        estimator.update(Some(&hand(100.0, 240.0, 440.0)), FRAME);
        estimator.update(Some(&hand(100.0, 240.0, 440.0)), FRAME);
        estimator.update(None, FRAME);
        estimator.update(None, FRAME);
        estimator.update(None, FRAME);
        estimator.update(None, FRAME);
        estimator.update(Some(&hand(600.0, 60.0, 440.0)), FRAME);
        let fresh = estimator.update(Some(&hand(600.0, 60.0, 440.0)), FRAME);
        let tip_x = fresh.tip.0;
        assert!((tip_x - 600.0).abs() < 1e-6, "tip was {tip_x}");
    }

    #[test]
    /// The fist gate has its own clock: three consecutive curled-finger frames
    /// mute, and the wider grace window keeps the mute through a slip.
    fn a_sustained_fist_mutes_and_opening_the_hand_unmutes() {
        let mut estimator = HandEstimator::new();
        // Presence confirms on the second sighting; the hand is open, so the
        // fist gate has nothing to confirm.
        assert!(
            !estimator
                .update(Some(&hand(300.0, 240.0, 440.0)), FRAME)
                .muted
        );
        assert!(
            !estimator
                .update(Some(&hand(300.0, 240.0, 440.0)), FRAME)
                .muted
        );

        assert!(
            !estimator.update(Some(&fist(80.0)), FRAME).muted,
            "fist frame 1 is still confirming"
        );
        assert!(
            !estimator.update(Some(&fist(80.0)), FRAME).muted,
            "fist frame 2 is still confirming"
        );
        assert!(
            estimator.update(Some(&fist(80.0)), FRAME).muted,
            "three consecutive fist frames confirm the mute"
        );

        // The grace window survives open-hand slips... the gate tolerates five
        // of them...
        for _ in 0..5 {
            assert!(
                estimator
                    .update(Some(&hand(300.0, 240.0, 440.0)), FRAME)
                    .muted
            );
        }
        // ...and the sixth brings the voice back.
        assert!(
            !estimator
                .update(Some(&hand(300.0, 240.0, 440.0)), FRAME)
                .muted
        );
    }

    #[test]
    /// A two-frame fist is a slip of the fingers, not a gesture: the confirm
    /// window rejects it and the voice never drops.
    fn a_fist_blip_does_not_mute() {
        let mut estimator = HandEstimator::new();
        estimator.update(Some(&hand(300.0, 240.0, 440.0)), FRAME);
        estimator.update(Some(&hand(300.0, 240.0, 440.0)), FRAME);
        assert!(!estimator.update(Some(&fist(80.0)), FRAME).muted);
        assert!(!estimator.update(Some(&fist(80.0)), FRAME).muted);
        assert!(
            !estimator
                .update(Some(&hand(300.0, 240.0, 440.0)), FRAME)
                .muted,
            "two frames of fist are a blip"
        );
    }

    #[test]
    /// A hand that leaves the view is not a mute: the gate resets with every
    /// other smoother, so a re-entering fist has to earn the window again.
    fn a_lost_hand_is_not_a_mute() {
        let mut estimator = HandEstimator::new();
        // The first frame is still confirming presence, so the fist gate only
        // starts observing on the second: three observed fist frames mute.
        estimator.update(Some(&fist(80.0)), FRAME);
        estimator.update(Some(&fist(80.0)), FRAME);
        estimator.update(Some(&fist(80.0)), FRAME);
        assert!(estimator.update(Some(&fist(80.0)), FRAME).muted);

        estimator.update(None, FRAME);
        estimator.update(None, FRAME);
        estimator.update(None, FRAME);
        let lost = estimator.update(None, FRAME);
        assert!(!lost.present);
        assert!(!lost.muted, "a hand out of view is silence, not a mute");
    }

    #[test]
    /// Disarming the gesture stops the mute at once; re-arming resumes from the
    /// gate's history, because the gate kept observing while disarmed.
    fn the_flag_gates_the_mute_without_losing_the_history() {
        let mut estimator = HandEstimator::new();
        estimator.set_fist_mute(false);
        estimator.update(Some(&hand(300.0, 240.0, 440.0)), FRAME);
        for _ in 0..6 {
            assert!(
                !estimator.update(Some(&fist(80.0)), FRAME).muted,
                "a disarmed gesture never mutes"
            );
        }

        estimator.set_fist_mute(true);
        // The gate was confirming the whole time, so the mute lands at once.
        assert!(
            estimator.update(Some(&fist(80.0)), FRAME).muted,
            "re-arming resumes from the gate's history"
        );
    }

    #[test]
    fn volume_and_geometry_are_reported_once() {
        let mut estimator = HandEstimator::new();
        estimator.set_volume(
            VolumeModel::Pinch,
            crate::gesture::PROXIMITY_NEAR,
            crate::gesture::PROXIMITY_FAR,
        );
        estimator.update(Some(&hand(300.0, 240.0, 440.0)), FRAME);
        let pinched = estimator
            .update(Some(&hand(300.0, 240.0, 302.0)), FRAME)
            .volume;
        let wide = estimator
            .update(Some(&hand(300.0, 240.0, 420.0)), FRAME)
            .volume;
        assert!(pinched < wide, "spread must raise the volume");

        let state = estimator.update(Some(&hand(300.0, 240.0, 420.0)), FRAME);
        assert!(state.geometry.palm_length > 0.0);
        assert!(state.geometry.extension[1] > 0.0);
        assert!(state.jitter_px >= 0.0);
    }

    #[test]
    /// The proximity model reads apparent size: a hand twice as big in the frame is
    /// twice as close, and the volume follows that, saturating at both ends of the
    /// band.
    fn proximity_is_loudness_under_the_default_model() {
        let far = seen(&mut HandEstimator::new(), 20.0);
        let near = seen(&mut HandEstimator::new(), 130.0);
        assert_eq!(
            far.volume, 0.0,
            "20 px of palm over 480 is outside the band"
        );
        assert_eq!(near.volume, 1.0, "a hand at the lens saturates the band");
        assert!(near.proximity_ratio > far.proximity_ratio);

        // Pinch is irrelevant to the proximity model: the same hand at the same
        // distance is equally loud however open it is.
        let open = seen(&mut HandEstimator::new(), 100.0);
        let closed = {
            let mut estimator = HandEstimator::new();
            estimator.update(Some(&hand_with_palm(300.0, 240.0, 305.0, 100.0)), FRAME);
            estimator.update(Some(&hand_with_palm(300.0, 240.0, 305.0, 100.0)), FRAME)
        };
        assert_eq!(open.volume, closed.volume);
        assert!(open.proximity > 0.0);
    }

    #[test]
    /// The blend uses proximity as the ceiling and the pinch as how much of it is
    /// used, so a pinched hand is quieter than an open one at the same distance.
    fn the_blend_keeps_the_pinch_in_the_mix() {
        let mut open = HandEstimator::new();
        open.set_volume(
            VolumeModel::Blend,
            crate::gesture::PROXIMITY_NEAR,
            crate::gesture::PROXIMITY_FAR,
        );
        let open_volume = seen(&mut open, 120.0).volume;

        let mut closed = HandEstimator::new();
        closed.set_volume(
            VolumeModel::Blend,
            crate::gesture::PROXIMITY_NEAR,
            crate::gesture::PROXIMITY_FAR,
        );
        let closed_state = {
            closed.update(Some(&hand_with_palm(300.0, 240.0, 305.0, 120.0)), FRAME);
            closed.update(Some(&hand_with_palm(300.0, 240.0, 305.0, 120.0)), FRAME)
        };
        assert!(
            closed_state.volume < open_volume,
            "closing the hand must not increase the blend"
        );
    }

    #[test]
    /// Walking towards the camera gives a positive approach rate, backing away a
    /// negative one, and a still hand gives nothing - the rate is taken from the
    /// smoothed level, not from raw landmark noise.
    fn the_approach_rate_has_a_sign() {
        let mut towards = HandEstimator::new();
        let mut palm = 20.0;
        while palm <= 140.0 {
            towards.update(Some(&hand_with_palm(300.0, 240.0, 440.0, palm)), FRAME);
            palm += 20.0;
        }
        let approaching = towards
            .update(Some(&hand_with_palm(300.0, 240.0, 440.0, 140.0)), FRAME)
            .approach;
        assert!(approaching > 0.0, "approaching read as {approaching}");

        let mut away = HandEstimator::new();
        let mut palm = 140.0;
        while palm >= 20.0 {
            away.update(Some(&hand_with_palm(300.0, 240.0, 440.0, palm)), FRAME);
            palm -= 20.0;
        }
        let retreating = away
            .update(Some(&hand_with_palm(300.0, 240.0, 440.0, 20.0)), FRAME)
            .approach;
        assert!(retreating < 0.0, "retreating read as {retreating}");

        let mut still = HandEstimator::new();
        for _ in 0..10 {
            still.update(Some(&hand_with_palm(300.0, 240.0, 440.0, 80.0)), FRAME);
        }
        assert!(
            still
                .update(Some(&hand_with_palm(300.0, 240.0, 440.0, 80.0)), FRAME)
                .approach
                .abs()
                < 1e-6,
            "a still hand must not register an approach"
        );
    }
}
