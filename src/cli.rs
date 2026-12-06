//! clap value parsers for the flags whose types live outside the CLI surface.
//!
//! `--mode`, `--hands`, `--model` and `--gesture` are clap `ValueEnum`s and need
//! nothing here. The rest of the typed flags - `--waveform`, `--volume`,
//! `--effects`, `--ascii-ramp`, `--scale` and `--root` - take their values from
//! types that already know how to parse themselves (`Waveform::parse` and
//! friends, tolerating the aliases people actually type). Each parser below
//! wraps one of those in a `Result` whose error names the available values, so
//! clap rejects a bad value at parse time - before a webcam or an ONNX model is
//! opened - and every flag fails the same way:
//!
//! ```text
//! error: invalid value 'wobble' for '--waveform <WAVEFORM>':
//!   unknown waveform 'wobble'; available: sine, triangle, square, saw
//! ```

use crate::core::effects::{Effect, EffectMask};
use crate::core::instrument::{VolumeModel, Waveform};
use crate::core::scale::{preset, root_class, PRESETS};
use crate::presentation::ascii::Ramp;

/// One error shape for every typed flag: what was rejected, and what is accepted.
fn unknown(what: &str, value: &str, available: impl std::fmt::Display) -> String {
    format!("unknown {what} '{value}'; available: {available}")
}

fn joined<T: std::fmt::Display>(items: impl IntoIterator<Item = T>) -> String {
    items
        .into_iter()
        .map(|item| item.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn parse_waveform(name: &str) -> Result<Waveform, String> {
    Waveform::parse(name).ok_or_else(|| {
        unknown(
            "waveform",
            name,
            joined(Waveform::all().iter().map(|waveform| waveform.name())),
        )
    })
}

pub fn parse_volume(name: &str) -> Result<VolumeModel, String> {
    VolumeModel::parse(name).ok_or_else(|| {
        unknown(
            "volume model",
            name,
            joined(VolumeModel::all().iter().map(|model| model.name())),
        )
    })
}

pub fn parse_effects(text: &str) -> Result<EffectMask, String> {
    EffectMask::parse(text).ok_or_else(|| {
        unknown(
            "effect",
            text,
            format!(
                "{}, none, all",
                joined(Effect::all().iter().map(|effect| effect.name()))
            ),
        )
    })
}

pub fn parse_ramp(name: &str) -> Result<Ramp, String> {
    Ramp::parse(name).ok_or_else(|| unknown("ascii ramp", name, joined(Ramp::names())))
}

/// A scale preset name, canonicalised: `penta` becomes `major pentatonic`
/// before anything downstream sees it. An empty name is rejected rather than
/// matching everything (which `preset` would read as `chromatic`).
pub fn parse_scale(name: &str) -> Result<String, String> {
    if name.trim().is_empty() {
        return Err(unknown(
            "scale",
            name,
            "a preset name, e.g. major pentatonic",
        ));
    }
    preset(name)
        .map(|scale| scale.name.to_string())
        .ok_or_else(|| {
            unknown(
                "scale",
                name,
                joined(PRESETS.iter().map(|(preset_name, _)| *preset_name)),
            )
        })
}

/// A boolean spelled the way people speak: `on`, `off`, `yes`, `no`, `true`,
/// `false`, `1`, `0`, case-insensitive. Anything else is rejected with the
/// accepted spellings, like every other typed flag.
pub fn parse_on_off(text: &str) -> Result<bool, String> {
    match text.trim().to_lowercase().as_str() {
        "on" | "yes" | "true" | "1" => Ok(true),
        "off" | "no" | "false" | "0" => Ok(false),
        _ => Err(unknown(
            "boolean",
            text,
            "on, off, yes, no, true, false, 1, 0",
        )),
    }
}

/// A root pitch class: a letter, optionally with an accidental (`F#`, `Bb`,
/// `c sharp`).
pub fn parse_root(name: &str) -> Result<String, String> {
    match root_class(name) {
        Some(_) => Ok(name.trim().to_string()),
        None => Err(unknown(
            "root note",
            name,
            "A-G, optionally followed by # or b (F#, Bb, c sharp)",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    use crate::Args;

    #[test]
    fn every_canonical_name_round_trips() {
        for waveform in Waveform::all() {
            assert_eq!(parse_waveform(waveform.name()), Ok(waveform));
        }
        for model in VolumeModel::all() {
            assert_eq!(parse_volume(model.name()), Ok(model));
        }
        for ramp in Ramp::all() {
            assert_eq!(parse_ramp(ramp.name()), Ok(*ramp));
        }
        for (name, _) in PRESETS {
            assert_eq!(parse_scale(name), Ok(name.to_string()));
        }
        for root in ["C", "F#", "Bb", "c sharp", "Eb"] {
            assert!(parse_root(root).is_ok(), "{root} must parse");
        }
    }

    #[test]
    fn the_aliases_people_type_still_work() {
        assert_eq!(parse_waveform("sawtooth"), Ok(Waveform::Saw));
        assert_eq!(parse_waveform("  SINE "), Ok(Waveform::Sine));
        assert_eq!(parse_volume("p"), Ok(VolumeModel::Proximity));
        assert_eq!(parse_volume("mix"), Ok(VolumeModel::Blend));
        assert_eq!(
            parse_effects("echo"),
            Ok(EffectMask::parse("delay").unwrap())
        );
        assert_eq!(parse_effects("none"), Ok(EffectMask::NONE));
        assert_eq!(parse_ramp("halftone"), Ok(Ramp::Dots));
        assert_eq!(parse_scale("Penta"), Ok("major pentatonic".to_string()));
        assert_eq!(parse_root("Bb"), Ok("Bb".to_string()));
        assert_eq!(parse_root(" c sharp "), Ok("c sharp".to_string()));
    }

    #[test]
    fn the_on_off_spellings_all_parse() {
        for text in ["on", "ON", "yes", "true", "1", " True "] {
            assert_eq!(parse_on_off(text), Ok(true), "{text}");
        }
        for text in ["off", "OFF", "no", "false", "0"] {
            assert_eq!(parse_on_off(text), Ok(false), "{text}");
        }
        let err = parse_on_off("maybe").unwrap_err();
        assert!(err.contains("unknown boolean 'maybe'"), "{err}");
    }

    #[test]
    fn the_fist_mute_flag_defaults_on_and_takes_off() {
        let args = Args::try_parse_from(["momotone"]).unwrap();
        assert!(args.fist_mute, "the gesture is on by default");
        let args = Args::try_parse_from(["momotone", "--fist-mute", "off"]).unwrap();
        assert!(!args.fist_mute, "--fist-mute off disables it");
        let args = Args::try_parse_from(["momotone", "--fist-mute"]).unwrap();
        assert!(args.fist_mute, "a bare flag means on");
    }

    #[test]
    fn unknown_values_are_rejected_with_the_available_list() {
        let err = parse_waveform("wobble").unwrap_err();
        assert!(err.contains("unknown waveform 'wobble'"), "{err}");
        assert!(err.contains("sine, triangle, square, saw"), "{err}");

        let err = parse_volume("loud").unwrap_err();
        assert!(err.contains("unknown volume model"), "{err}");
        assert!(err.contains("proximity, pinch, blend"), "{err}");

        let err = parse_effects("reverb").unwrap_err();
        assert!(err.contains("lowpass, vibrato, delay, none, all"), "{err}");

        let err = parse_ramp("plaid").unwrap_err();
        assert!(err.contains("unknown ascii ramp"), "{err}");
        assert!(err.contains("blocks"), "{err}");

        let err = parse_scale("lydian").unwrap_err();
        assert!(err.contains("major pentatonic"), "{err}");

        let err = parse_root("H").unwrap_err();
        assert!(err.contains("unknown root note 'H'"), "{err}");
    }

    /// The empty name used to fall through `preset`'s substring matching and
    /// silently select `chromatic`; the parser rejects it instead.
    #[test]
    fn an_empty_scale_is_rejected_not_chromatic() {
        assert!(parse_scale("").is_err());
        assert!(parse_scale("   ").is_err());
    }

    #[test]
    fn the_defaults_parse_through_the_same_parsers() {
        let args = Args::try_parse_from(["momotone"]).unwrap();
        assert_eq!(args.waveform, Waveform::Sine);
        assert_eq!(args.volume, VolumeModel::Proximity);
        assert_eq!(args.effects, EffectMask::parse("lowpass").unwrap());
        assert_eq!(args.ascii_ramp, Ramp::Blocks);
        assert_eq!(args.scale, "major pentatonic");
        assert_eq!(args.root, "C");
    }

    #[test]
    fn a_bad_typed_value_fails_at_parse_time_not_at_startup() {
        let error = Args::try_parse_from(["momotone", "--waveform", "wobble"]).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("wobble"), "{message}");
        assert!(message.contains("sine"), "{message}");
    }

    #[test]
    fn the_typed_flags_accept_their_aliases() {
        let args = Args::try_parse_from([
            "momotone",
            "--waveform",
            "sawtooth",
            "--volume",
            "mix",
            "--effects",
            "all",
            "--ascii-ramp",
            "halftone",
            "--scale",
            "minor-pentatonic",
            "--root",
            "Bb",
        ])
        .unwrap();
        assert_eq!(args.waveform, Waveform::Saw);
        assert_eq!(args.volume, VolumeModel::Blend);
        assert_eq!(args.effects, EffectMask::ALL);
        assert_eq!(args.ascii_ramp, Ramp::Dots);
        assert_eq!(args.scale, "minor pentatonic");
        assert_eq!(args.root, "Bb");
    }
}
