//! Resolution-independent geometry derived from the 21 MediaPipe landmarks.
//!
//! Everything here is computed in *frame pixels* and normalised by the hand's
//! own size (palm length), so the numbers stay comparable across camera
//! resolutions and distances. The dashboard reads these values; strategies can
//! reuse them instead of recomputing.

use crate::core::Landmark;

pub const FINGER_NAMES: [&str; 5] = ["Thumb", "Index", "Middle", "Ring", "Pinky"];

/// `(tip, knuckle)` landmark index for each finger, in `FINGER_NAMES` order.
/// MediaPipe: wrist 0, thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20.
const FINGER_CHAINS: [(usize, usize); 5] = [(4, 2), (8, 5), (12, 9), (16, 13), (20, 17)];

#[derive(Debug, Clone, Copy, Default)]
pub struct HandGeometry {
    /// Thumb-tip <-> index-tip distance, as a fraction of the palm length.
    /// 0 is a pinch, ~1 is a fully spread hand.
    pub spread: f32,
    /// Tip-to-knuckle distance per finger, as a fraction of the palm length.
    /// A folded finger is ~0.3, a straight one ~1.1.
    pub extension: [f32; 5],
    /// Angle (degrees) of the knuckle line (index MCP -> pinky MCP) measured
    /// from the horizontal. 0 means an upright hand, +/-90 a sideways one.
    pub tilt_deg: f32,
    /// Wrist -> middle-finger MCP distance, in frame pixels.
    pub palm_length: f32,
}

fn distance(a: &Landmark, b: &Landmark) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    (dx * dx + dy * dy).sqrt()
}

/// Returns `None` when the landmark set is too small to be a hand.
pub fn hand_geometry(landmarks: &[Landmark]) -> Option<HandGeometry> {
    if landmarks.len() < 21 {
        return None;
    }

    let palm_length = distance(&landmarks[0], &landmarks[9]).max(1.0);

    let mut extension = [0.0; 5];
    for (i, (tip, knuckle)) in FINGER_CHAINS.iter().enumerate() {
        extension[i] = distance(&landmarks[*tip], &landmarks[*knuckle]) / palm_length;
    }

    let dx = landmarks[17].x - landmarks[5].x;
    let dy = landmarks[17].y - landmarks[5].y;
    let tilt_deg = dy.atan2(dx).to_degrees();

    Some(HandGeometry {
        spread: distance(&landmarks[4], &landmarks[8]) / palm_length,
        extension,
        tilt_deg,
        palm_length,
    })
}

/// Tip-to-knuckle distance, in palm lengths, below which a finger counts as
/// curled. The module doc on [`HandGeometry::extension`] puts a folded finger at
/// ~0.3 and a straight one at ~1.1; 0.55 sits between the two with room for a
/// loose fist. Measure on real hands before tuning (see `FIST_MUTE_PLAN.md`).
pub const FIST_EXTENSION: f32 = 0.55;

/// A closed fist: the four fingers curled. The thumb is deliberately not part
/// of the test - its position varies across fist styles (wrapped over the
/// fingers, tucked against the palm), and including it makes the threshold
/// fragile. `extension` is normalised by palm length, so the test works at any
/// distance, resolution and hand tilt.
pub fn is_fist(geometry: &HandGeometry) -> bool {
    geometry.extension[1..].iter().all(|&e| e < FIST_EXTENSION)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Landmark;

    /// 21 landmarks of a straight, upright hand: wrist at (100, 300), five
    /// fingers 120 px tall, thumb sticking out by `thumb_x`.
    fn upright_hand(thumb_x: f32) -> Vec<Landmark> {
        let mut landmarks = vec![
            Landmark {
                x: 100.0,
                y: 300.0,
                z: 0.0,
            }, // wrist
            Landmark {
                x: 80.0,
                y: 280.0,
                z: 0.0,
            }, // thumb CMC
            Landmark {
                x: thumb_x,
                y: 240.0,
                z: 0.0,
            }, // thumb MCP
            Landmark {
                x: thumb_x,
                y: 220.0,
                z: 0.0,
            }, // thumb IP
            Landmark {
                x: thumb_x,
                y: 200.0,
                z: 0.0,
            }, // thumb tip
        ];
        for finger in 0..4 {
            let base_x = 100.0 + finger as f32 * 30.0;
            for joint in 0..4 {
                landmarks.push(Landmark {
                    x: base_x,
                    y: 220.0 - joint as f32 * 40.0,
                    z: 0.0,
                });
            }
        }
        landmarks
    }

    /// A hand whose five tip-to-knuckle distances are exactly `ext` (in palm
    /// lengths), so a test can sit on either side of a threshold without
    /// geometry noise. Wrist at `(30, palm)` above the middle knuckle at
    /// `(30, 0)`, so `palm_length` is exactly `palm`.
    fn hand_with_extensions(ext: [f32; 5], palm: f32) -> HandGeometry {
        let knuckles = [(0.0, 0.0), (30.0, 0.0), (60.0, 0.0), (90.0, 0.0)];
        let mut landmarks = vec![Landmark {
            x: 30.0,
            y: palm,
            z: 0.0,
        }]; // wrist
            // Thumb: a chain off to the side; its extension is not part of the fist
            // test, so any sane value will do.
        for i in 1..5 {
            landmarks.push(Landmark {
                x: -20.0,
                y: palm * (0.5 - i as f32 * 0.1),
                z: 0.0,
            });
        }
        for (f, &(kx, ky)) in knuckles.iter().enumerate() {
            let ext = ext[f + 1];
            landmarks.push(Landmark {
                x: kx,
                y: ky,
                z: 0.0,
            }); // MCP
            landmarks.push(Landmark {
                x: kx,
                y: ky - ext * palm * 0.5,
                z: 0.0,
            });
            landmarks.push(Landmark {
                x: kx,
                y: ky - ext * palm * 0.8,
                z: 0.0,
            });
            landmarks.push(Landmark {
                x: kx,
                y: ky - ext * palm,
                z: 0.0,
            }); // tip
        }
        hand_geometry(&landmarks).unwrap()
    }

    #[test]
    fn a_fist_is_four_curled_fingers_and_nothing_else() {
        let fist = hand_with_extensions([0.4; 5], 100.0);
        assert!(is_fist(&fist), "all four fingers curled");

        // One straight finger breaks the fist, however curled the rest are.
        let pointing = hand_with_extensions([0.4, 1.2, 0.4, 0.4, 0.4], 100.0);
        assert!(!is_fist(&pointing));

        // The threshold sits between the documented folded (~0.3) and straight
        // (~1.1) readings, with a margin either side.
        assert!(is_fist(&hand_with_extensions(
            [0.4, 0.54, 0.54, 0.54, 0.54],
            100.0
        )));
        assert!(!is_fist(&hand_with_extensions(
            [0.4, 0.56, 0.56, 0.56, 0.56],
            100.0
        )));

        // An open hand is not a fist, whatever the thumb does.
        let open = hand_with_extensions([0.4, 1.4, 1.4, 1.4, 1.4], 100.0);
        assert!(!is_fist(&open));
    }

    #[test]
    fn straight_fingers_are_extended() {
        let geometry = hand_geometry(&upright_hand(40.0)).unwrap();
        // A 120 px finger over an ~85 px palm; the thumb is much shorter.
        assert!(geometry.extension[1] > 1.0);
        assert!(geometry.extension[0] < geometry.extension[1]);
    }

    #[test]
    fn spread_grows_with_thumb_distance() {
        let narrow = hand_geometry(&upright_hand(80.0)).unwrap();
        let wide = hand_geometry(&upright_hand(200.0)).unwrap();
        assert!(narrow.spread < wide.spread);
    }

    #[test]
    fn upright_hand_has_no_tilt() {
        let geometry = hand_geometry(&upright_hand(40.0)).unwrap();
        assert!((geometry.tilt_deg - 0.0).abs() < 1e-3);
    }

    #[test]
    fn no_geometry_without_landmarks() {
        assert!(hand_geometry(&[]).is_none());
    }
}
