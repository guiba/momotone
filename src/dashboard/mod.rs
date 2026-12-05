//! The iced dashboard: a native HUD window replacing the OpenCV `imshow` view.
//!
//! Layout is two columns:
//!   * left  - the hand skeleton on a dark stage (the webcam feed is off by
//!     default; the `feed` button puts it back)
//!   * right - a telemetry rail with a **basic** view (note, volume, confidence,
//!     status) and an **advanced** view (performance, hand geometry, rolling
//!     history, event log)
//!
//! The header carries a Start/Stop button that pauses the pipeline thread: no
//! capture, no inference, and the sinks are released so the note goes silent.
//!
//! The pipeline thread writes a `FrameMetrics` into an `Arc<Mutex<_>>`; the UI
//! clones it on a 33 ms tick, so the camera loop never blocks on rendering.

pub mod gauges;
pub mod metrics;
pub mod skeleton;

use std::sync::{Arc, Mutex};
use std::time::Duration;

use crossbeam_channel::Sender;
use iced::widget::image::Handle;
use iced::widget::{
    button, canvas, column, container, pick_list, row, rule, space, text, Column, Row, Scrollable,
};
use iced::{alignment, Background, Border, Color, Element, Length, Shadow, Size, Theme};
use iced::{time, Subscription};

use crate::core::effects::{
    Effect, CUTOFF_MAX_HARMONICS, CUTOFF_MIN_HARMONICS, DELAY_MAX_MS, VIBRATO_MAX_CENTS,
};
use crate::core::geometry::FINGER_NAMES;
use crate::core::instrument::{InstrumentConfig, VolumeModel, Waveform};
use crate::core::runtime::UiCommand;
use crate::core::telemetry::Latency;
use crate::dashboard::gauges::{Meter, Sparkline, WaveformIcon};
use crate::dashboard::metrics::{note_frequency, note_name, FrameMetrics};
use crate::dashboard::skeleton::Skeleton;
use crate::presentation::ascii::Ramp;

/// Number of samples kept for the rolling sparklines (~4 s at 30 fps).
const HISTORY: usize = 120;
const UI_TICK_MS: u64 = 33;
const BG: Color = Color::from_rgb8(16, 19, 24);
const CARD: Color = Color::from_rgb8(24, 28, 34);
const CARD_BORDER: Color = Color::from_rgb8(46, 53, 62);
/// Hover and press feedback for the tile buttons; between CARD and CARD_BORDER.
const CARD_HOVER: Color = Color::from_rgb8(33, 39, 47);
const CARD_PRESSED: Color = Color::from_rgb8(19, 22, 27);
const MUTED: Color = Color::from_rgb8(140, 150, 160);
const TEXT: Color = Color::from_rgb8(236, 240, 245);
const VOLUME: Color = Color::from_rgb8(6, 214, 160);
const CONFIDENCE: Color = Color::from_rgb8(78, 161, 255);
const NOTE: Color = Color::from_rgb8(255, 209, 102);
const ALARM: Color = Color::from_rgb8(255, 107, 107);
const PROXIMITY: Color = Color::from_rgb8(122, 200, 220);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Tab {
    Basic,
    Advanced,
}

#[derive(Debug, Clone)]
enum Message {
    Tick,
    ToggleRun,
    ShowBasic,
    ShowAdvanced,
    ToggleBox,
    ToggleLabels,
    ToggleFeed,
    ToggleAscii,
    PickRamp(String),
    ClearHistory,
    PickScale(String),
    PickRoot(String),
    PickOctaves(usize),
    PickWaveform(Waveform),
    PickVolume(String),
    ToggleEffect(String),
    /// Trade the pitch and modulator roles between the two hand slots.
    SwapHands,
}

pub struct Dashboard {
    shared: Arc<Mutex<FrameMetrics>>,
    /// The pipeline's control channel. Every toggle the stage makes is sent as a
    /// command rather than written into a shared flag.
    control: Sender<UiCommand>,
    /// Mirrors the Start/Stop button so the header can show its own state without
    /// asking the pipeline.
    active: bool,
    /// The instrument the pickers are editing. Sent to the pipeline on every change.
    instrument: InstrumentConfig,
    /// The glyph ramp the ASCII art renders with.
    ramp: Ramp,
    tab: Tab,
    metrics: FrameMetrics,
    frame_image: Option<Handle>,
    volume_history: Vec<f32>,
    confidence_history: Vec<f32>,
    proximity_history: Vec<f32>,
    show_box: bool,
    show_labels: bool,
}

impl Dashboard {
    fn new(
        shared: Arc<Mutex<FrameMetrics>>,
        control: Sender<UiCommand>,
        instrument: InstrumentConfig,
        ramp: Ramp,
    ) -> Self {
        Dashboard {
            shared,
            control,
            active: true,
            instrument,
            ramp,
            tab: Tab::Basic,
            metrics: FrameMetrics::default(),
            frame_image: None,
            volume_history: Vec::new(),
            confidence_history: Vec::new(),
            proximity_history: Vec::new(),
            show_box: false,
            show_labels: false,
        }
    }

    fn update(&mut self, message: Message) {
        match message {
            Message::Tick => {
                if let Ok(mut shared) = self.shared.lock() {
                    // Only build an image handle when the feed is actually shown:
                    // a 640x480 RGBA frame is 1.2 MB per tick otherwise. Take
                    // ownership of the pixels so the clone below carries an empty
                    // buffer either way.
                    let feed = shared.status.feed;
                    if feed && !shared.scene.pixels.is_empty() {
                        let (width, height) = shared.hand.frame_size;
                        self.frame_image = Some(Handle::from_rgba(
                            width as u32,
                            height as u32,
                            std::mem::take(&mut shared.scene.pixels),
                        ));
                    } else {
                        shared.scene.pixels.clear();
                    }
                    self.metrics = shared.clone();
                    if tracing::enabled!(tracing::Level::DEBUG) {
                        tracing::debug!(
                            "ui tick: feed {}, ascii {}, image {}, ascii {}x{} cells, trail {} lit",
                            self.metrics.status.feed,
                            self.metrics.status.ascii,
                            self.frame_image.is_some(),
                            self.metrics.scene.ascii.cols,
                            self.metrics.scene.ascii.rows,
                            self.metrics
                                .sound
                                .trail
                                .iter()
                                .filter(|&&l| l > 0.0)
                                .count(),
                        );
                    }
                }
                push(&mut self.volume_history, self.metrics.sound.volume);
                push(&mut self.confidence_history, self.metrics.hand.confidence);
                push(&mut self.proximity_history, self.metrics.sound.proximity);
            }
            Message::ToggleRun => {
                self.active = !self.active;
                let _ = self.control.send(if self.active {
                    UiCommand::Start
                } else {
                    UiCommand::Stop
                });
            }
            Message::ShowBasic => self.tab = Tab::Basic,
            Message::ShowAdvanced => self.tab = Tab::Advanced,
            Message::ToggleBox => self.show_box = !self.show_box,
            Message::ToggleLabels => self.show_labels = !self.show_labels,
            Message::ToggleFeed => {
                // Flip the pipeline's state, not a local copy: the budget guard can
                // clear `feed` without a click, and a mirror here would drift.
                let next = !self.metrics.status.feed;
                let _ = self.control.send(UiCommand::SetFeed(next));
            }
            Message::ToggleAscii => {
                let next = !self.metrics.status.ascii;
                let _ = self.control.send(UiCommand::SetAscii(next));
            }
            Message::PickRamp(name) => {
                if let Some(ramp) = Ramp::parse(&name) {
                    self.ramp = ramp;
                    let _ = self.control.send(UiCommand::SetRamp(ramp));
                }
            }
            Message::ClearHistory => {
                self.volume_history.clear();
                self.confidence_history.clear();
            }
            Message::PickScale(name) => self.apply(|config| config.set_scale(&name)),
            Message::PickRoot(name) => self.apply(|config| config.set_root(&name)),
            Message::PickOctaves(n) => self.apply(|config| config.set_octaves(n)),
            Message::PickWaveform(waveform) => self.apply(|config| config.set_waveform(waveform)),
            Message::PickVolume(name) => {
                if let Some(model) = VolumeModel::parse(&name) {
                    let _ = self.control.send(UiCommand::SetVolume(model));
                }
            }
            // The chain's parameters are continuous, so switching a stage on or off
            // joins a note that is already sounding rather than waiting for the next
            // attack. The state shown here is the pipeline's, not a local copy: the
            // budget guard and the frame loop are the ones that decide.
            Message::ToggleEffect(name) => {
                if let Some(effect) = Effect::parse(&name) {
                    let on = !self.metrics.sound.modulation.enabled.is_on(effect);
                    let _ = self.control.send(UiCommand::SetEffect(effect, on));
                }
            }
            Message::SwapHands => {
                let _ = self.control.send(UiCommand::SwapHands);
            }
        }
    }

    /// Write a picker change into the local copy and hand it to the pipeline. A
    /// click on the value that is already selected sends nothing at all.
    fn apply(&mut self, change: impl Fn(&mut InstrumentConfig) -> bool) {
        if change(&mut self.instrument) {
            let _ = self
                .control
                .send(UiCommand::SetInstrument(self.instrument.clone()));
        }
    }

    fn subscription(&self) -> Subscription<Message> {
        time::every(Duration::from_millis(UI_TICK_MS)).map(|_| Message::Tick)
    }

    fn theme(&self) -> Theme {
        Theme::Dark
    }

    fn view(&self) -> Element<'_, Message> {
        let running = self.active;
        // The picture subsystems are whatever the pipeline is actually running, which
        // need not be what the user asked for: the budget guard can shed them.
        let feed = self.metrics.status.feed;
        let ascii = self.metrics.status.ascii;

        let header = row![
            text("Hand Gesture HUD").size(20),
            text(format!(
                "{} · {} · {} {} · {}x{} · {} · vol {} · trail {:.0} ms{}",
                self.metrics.status.mode,
                self.metrics.status.sink,
                self.metrics.status.scale,
                self.metrics.status.root,
                self.metrics.scene.layout.rows,
                self.metrics.scene.layout.cols,
                self.metrics.status.waveform,
                self.metrics.status.volume_model,
                self.metrics.sound.fade_ms,
                if ascii {
                    format!(
                        " · ascii {} {}x{}",
                        self.ramp.name(),
                        self.metrics.scene.ascii.cols,
                        self.metrics.scene.ascii.rows
                    )
                } else {
                    String::new()
                }
            ))
            .size(12)
            .color(MUTED),
            space::horizontal(),
            big_button(
                if running { "Stop" } else { "Start" },
                Message::ToggleRun,
                if running { ALARM } else { VOLUME },
            ),
            small_button(if feed { "hide feed" } else { "feed" }, Message::ToggleFeed,),
            small_button(
                if ascii { "hide ascii" } else { "ascii" },
                Message::ToggleAscii,
            ),
            small_button("box", Message::ToggleBox),
            small_button("labels", Message::ToggleLabels),
            small_button("clear", Message::ClearHistory),
        ]
        .spacing(10)
        .align_y(alignment::Vertical::Center);

        // The stage is the dominant panel: it fills the whole middle band, and
        // `Skeleton` maps the frame's coordinate space into a letterboxed
        // rectangle inside it.
        let stage = container(
            canvas(Skeleton {
                image: self.frame_image.clone(),
                show_feed: feed,
                ascii: self.metrics.scene.ascii.clone(),
                show_ascii: ascii,
                ramp: self.ramp,
                frequency: self.metrics.sound.frequency,
                landmarks: self.metrics.hand.landmarks.clone(),
                modulator_landmarks: self.metrics.modulator.landmarks.clone(),
                modulator_box: self.metrics.modulator.hand_box,
                frame_size: self.metrics.hand.frame_size,
                hand_box: self.metrics.hand.hand_box,
                show_box: self.show_box,
                show_labels: self.show_labels,
                detected: self.metrics.hand.detected,
                lost_ms: self.metrics.hand.lost_ms,
                modulator_lost_ms: self.metrics.modulator.lost_ms,
                trail: self.metrics.sound.trail.clone(),
                layout: self.metrics.scene.layout.clone(),
                current_note: self.metrics.sound.note,
                volume: self.metrics.sound.volume,
            })
            .width(Length::Fill)
            .height(Length::Fill),
        )
        .padding(8)
        .width(Length::Fill)
        .height(Length::Fill)
        .style(|_theme| container::Style {
            text_color: Some(TEXT),
            background: Some(Background::Color(BG)),
            border: Border {
                color: CARD_BORDER,
                width: 1.0,
                radius: 12.0.into(),
            },
            shadow: Shadow::default(),
            snap: false,
        });

        let tabs = row![
            tab_button("basic", self.tab == Tab::Basic, Message::ShowBasic),
            tab_button("advanced", self.tab == Tab::Advanced, Message::ShowAdvanced),
        ]
        .spacing(8);

        let cards: Column<'_, Message> = match self.tab {
            Tab::Basic => column![
                instrument_card(&self.instrument),
                note_card(&self.metrics),
                hands_card(&self.metrics),
                loudness_card(&self.metrics),
                effects_card(&self.metrics),
                render_card(self.ramp, ascii),
                meter_card("Volume", self.metrics.sound.volume, VOLUME),
                meter_card("Confidence", self.metrics.hand.confidence, CONFIDENCE),
                status_card(&self.metrics),
            ]
            .spacing(10),
            Tab::Advanced => column![
                perf_card(&self.metrics),
                geometry_card(&self.metrics),
                sparkline_card("VOLUME", &self.volume_history, (0.0, 1.0), VOLUME),
                sparkline_card("PROXIMITY", &self.proximity_history, (0.0, 1.0), PROXIMITY),
                sparkline_card(
                    "CONFIDENCE",
                    &self.confidence_history,
                    (0.0, 1.0),
                    CONFIDENCE
                ),
                log_card(&self.metrics),
            ]
            .spacing(10),
        };

        // The rail scrolls, so the advanced tab can hold more cards than the
        // window height allows.
        let rail = column![tabs, cards].spacing(10).width(320);

        // `height(Length::Fill)` is what makes the stage take the whole middle
        // band: a `row!` defaults to `Length::Shrink`, which would collapse the
        // stage to the intrinsic height of the rail cards.
        let body = row![stage, Scrollable::new(rail).height(Length::Fill)]
            .spacing(12)
            .height(Length::Fill);

        column![header, rule::horizontal(1), body]
            .padding(14)
            .spacing(10)
            .into()
    }
}

fn app_title(_state: &Dashboard) -> String {
    "Hand Gesture HUD".to_string()
}

/// The Start/Stop control: deliberately chunky, it is the primary action.
fn big_button<'a>(label: &'a str, message: Message, color: Color) -> Element<'a, Message> {
    button(text(label).size(15))
        .on_press(message)
        .padding(12)
        .style(move |_theme, _status| button::Style {
            background: Some(Background::Color(color)),
            text_color: Color::from_rgb8(255, 255, 255),
            border: Border {
                color,
                width: 1.0,
                radius: 10.0.into(),
            },
            shadow: Shadow::default(),
            snap: false,
        })
        .into()
}

/// Secondary toggles: readable but not competing with Start/Stop.
fn small_button<'a>(label: &'a str, message: Message) -> Element<'a, Message> {
    button(text(label).size(13))
        .on_press(message)
        .padding(8)
        .style(move |_theme, _status| button::Style {
            background: Some(Background::Color(CARD)),
            text_color: TEXT,
            border: Border {
                color: CARD_BORDER,
                width: 1.0,
                radius: 8.0.into(),
            },
            shadow: Shadow::default(),
            snap: false,
        })
        .into()
}

/// The effect chain, as the frame loop last computed it: which stages are in, and
/// how far the hand has taken each one. The parameters keep tracking the hand even
/// when a stage is switched off - the mask decides what the voice runs, not what is
/// measured - so the bars show what the stage *would* do, and the label says whether
/// it is in the chain at all.
fn effects_card(metrics: &FrameMetrics) -> Element<'_, Message> {
    let modulation = metrics.sound.modulation;
    let bar = |value: f32, low: f32, high: f32| (value - low) / (high - low);
    // The knee is a multiple of the pitch that is sounding, so the meter is more
    // useful in harmonics than in hertz: 2x means "everything above the second
    // harmonic is gone", whichever note is playing.
    let reference = metrics
        .sound
        .frequency
        .or_else(|| metrics.sound.note.map(note_frequency))
        .unwrap_or(261.6);
    let harmonics = modulation.cutoff_hz / reference;
    let buttons = Effect::all()
        .into_iter()
        .map(|effect| {
            effect_button(
                effect.name(),
                modulation.enabled.is_on(effect),
                Message::ToggleEffect(effect.name().to_string()),
            )
        })
        .collect::<Vec<_>>();

    card(
        "EFFECTS",
        column![
            Row::with_children(buttons).spacing(6),
            canvas(Meter {
                value: bar(harmonics, CUTOFF_MIN_HARMONICS, CUTOFF_MAX_HARMONICS),
                color: PROXIMITY,
            })
            .width(Length::Fill)
            .height(14),
            kv(
                "tone",
                format!(
                    "{:.1}x harmonics ({:.0} Hz) {}",
                    harmonics,
                    modulation.cutoff_hz,
                    if modulation.enabled.is_on(Effect::Lowpass) {
                        ""
                    } else {
                        "(off)"
                    }
                ),
            ),
            canvas(Meter {
                value: modulation.vibrato_cents / VIBRATO_MAX_CENTS,
                color: NOTE,
            })
            .width(Length::Fill)
            .height(14),
            kv(
                "vibrato",
                format!(
                    "{:.0} cents @ {:.1} Hz{}",
                    modulation.vibrato_cents,
                    modulation.vibrato_hz,
                    if modulation.enabled.is_on(Effect::Vibrato) {
                        ""
                    } else {
                        " (off)"
                    }
                ),
            ),
            canvas(Meter {
                value: modulation.delay_ms / DELAY_MAX_MS,
                color: CONFIDENCE,
            })
            .width(Length::Fill)
            .height(14),
            kv(
                "delay",
                format!(
                    "{:.0} ms · feedback {:.2}{}",
                    modulation.delay_ms,
                    modulation.feedback,
                    if modulation.enabled.is_on(Effect::Delay) {
                        ""
                    } else {
                        " (off)"
                    }
                ),
            ),
        ]
        .spacing(6),
    )
}

/// Effect toggles: lit when the stage is in the chain, dimmed when it is not.
fn effect_button<'a>(label: &'a str, on: bool, message: Message) -> Element<'a, Message> {
    button(text(label).size(13))
        .on_press(message)
        .padding(8)
        .style(move |_theme, _status| button::Style {
            background: Some(Background::Color(if on { VOLUME } else { CARD })),
            text_color: if on { TEXT } else { MUTED },
            border: Border {
                color: if on { VOLUME } else { CARD_BORDER },
                width: 1.0,
                radius: 8.0.into(),
            },
            shadow: Shadow::default(),
            snap: false,
        })
        .into()
}

fn tab_button<'a>(label: &'a str, selected: bool, message: Message) -> Element<'a, Message> {
    button(text(label).size(13))
        .on_press(message)
        .padding(8)
        .style(move |_theme, _status| button::Style {
            background: Some(Background::Color(if selected { CARD_BORDER } else { CARD })),
            text_color: if selected { TEXT } else { MUTED },
            border: Border {
                color: CARD_BORDER,
                width: 1.0,
                radius: 8.0.into(),
            },
            shadow: Shadow::default(),
            snap: false,
        })
        .into()
}

/// The dashboard talks to the pipeline only through the control channel: it never
/// reaches into the frame loop's state.
pub fn run(
    shared: Arc<Mutex<FrameMetrics>>,
    control: Sender<UiCommand>,
    instrument: InstrumentConfig,
    ramp: Ramp,
) -> iced::Result {
    iced::application(
        move || Dashboard::new(shared.clone(), control.clone(), instrument.clone(), ramp),
        Dashboard::update,
        Dashboard::view,
    )
    .subscription(Dashboard::subscription)
    .theme(Dashboard::theme)
    .title(app_title)
    .window_size(Size::new(1300.0, 860.0))
    .run()
}

fn push(history: &mut Vec<f32>, value: f32) {
    if history.len() >= HISTORY {
        history.remove(0);
    }
    history.push(value);
}

fn card<'a>(title: &'a str, body: impl Into<Element<'a, Message>>) -> Element<'a, Message> {
    container(column![text(title).size(11).color(MUTED), body.into()].spacing(6))
        .padding(12)
        .width(Length::Fill)
        .style(|_theme| container::Style {
            text_color: Some(TEXT),
            background: Some(Background::Color(CARD)),
            border: Border {
                color: CARD_BORDER,
                width: 1.0,
                radius: 10.0.into(),
            },
            shadow: Shadow::default(),
            snap: false,
        })
        .into()
}

fn kv<'a>(key: &'a str, value: String) -> Element<'a, Message> {
    row![
        text(key).size(11).color(MUTED),
        space::horizontal(),
        text(value).size(13).color(TEXT),
    ]
    .spacing(8)
    .into()
}

/// The timbre picker: four tiles, each drawing one cycle of its waveform instead
/// of naming it. The selected tile is traced in the accent green behind an accent
/// border; the others are muted grey. Clicking a tile sends the same
/// `PickWaveform` command the old pick_list sent, and `set_waveform` makes a click
/// on the selected tile a no-op.
fn waveform_selector(selected: Waveform) -> Element<'static, Message> {
    Row::with_children(
        Waveform::all()
            .into_iter()
            .map(|waveform| waveform_button(waveform, waveform == selected))
            .collect::<Vec<_>>(),
    )
    .spacing(6)
    .into()
}

fn waveform_button(waveform: Waveform, selected: bool) -> Element<'static, Message> {
    button(
        canvas(WaveformIcon {
            waveform,
            color: if selected { VOLUME } else { MUTED },
        })
        .width(Length::Fill)
        .height(30),
    )
    .on_press(Message::PickWaveform(waveform))
    .padding(4)
    .style(move |_theme, status| {
        let (background, border) = match (selected, status) {
            (_, button::Status::Pressed) => (CARD_PRESSED, CARD_BORDER),
            (true, _) => (CARD_HOVER, VOLUME),
            (false, button::Status::Hovered) => (CARD_HOVER, CARD_BORDER),
            (false, _) => (CARD, CARD_BORDER),
        };
        button::Style {
            background: Some(Background::Color(background)),
            text_color: TEXT,
            border: Border {
                color: border,
                width: if selected { 1.5 } else { 1.0 },
                radius: 8.0.into(),
            },
            shadow: Shadow::default(),
            snap: false,
        }
    })
    .into()
}

/// The instrument controls: scale, root, octave span and timbre. Each pick writes
/// straight into the shared config and the pipeline re-keys on its next frame, so
/// nothing here needs a restart.
fn instrument_card<'a>(config: &InstrumentConfig) -> Element<'a, Message> {
    let scales: Vec<String> = crate::core::scale::PRESETS
        .iter()
        .map(|(name, _)| name.to_string())
        .collect();
    let roots: Vec<String> = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ]
    .iter()
    .map(|&name| name.to_string())
    .collect();
    let octaves: Vec<usize> = (1..=6).collect();

    card(
        "INSTRUMENT",
        column![
            row![
                pick_list(
                    scales,
                    Some(config.scale.name.to_string()),
                    Message::PickScale
                )
                .width(Length::Fill),
                pick_list(roots, Some(config.root_name.clone()), Message::PickRoot)
                    .width(Length::Fill),
            ]
            .spacing(6),
            pick_list(octaves, Some(config.octaves), Message::PickOctaves).width(Length::Fill),
            waveform_selector(config.waveform),
            kv(
                "keyboard",
                format!(
                    "{} x {} - {} cells",
                    config.layout.rows,
                    config.layout.cols,
                    config.layout.len()
                ),
            ),
        ]
        .spacing(8),
    )
}

/// The ASCII charset picker. Every ramp is the same nine brightness buckets, so
/// the preview line is just the ramp's own glyphs, dark to light.
fn render_card<'a>(ramp: Ramp, show_ascii: bool) -> Element<'a, Message> {
    card(
        "RENDER",
        column![
            pick_list(
                Ramp::names(),
                Some(ramp.name().to_string()),
                Message::PickRamp
            )
            .width(Length::Fill),
            text(ramp.preview()).size(16),
            kv(
                "backdrop",
                if show_ascii {
                    format!("on - {} ramp", ramp.name())
                } else {
                    "off - press the ascii button".to_string()
                },
            ),
        ]
        .spacing(8),
    )
}

fn note_card(metrics: &FrameMetrics) -> Element<'_, Message> {
    let head: Element<'_, Message> = if metrics.status.paused {
        text("stopped").size(22).color(MUTED).into()
    } else {
        match metrics.sound.note {
            Some(note) => row![
                text(note_name(note)).size(30).color(NOTE),
                space::horizontal(),
                text(format!("MIDI {note}")).size(12).color(MUTED),
            ]
            .spacing(10)
            .align_y(alignment::Vertical::Center)
            .into(),
            None => match metrics.sound.frequency {
                Some(freq) => row![
                    text(format!("{freq:.0} Hz")).size(24).color(NOTE),
                    space::horizontal(),
                    text("signal").size(12).color(MUTED),
                ]
                .spacing(10)
                .align_y(alignment::Vertical::Center)
                .into(),
                None => text("no gesture").size(18).color(ALARM).into(),
            },
        }
    };

    card(
        "OUTPUT",
        column![
            head,
            kv("volume", format!("{:.0}%", metrics.sound.volume * 100.0)),
        ]
        .spacing(6),
    )
}

/// Which signal is making the note loud, and how close the hand actually is. The
/// picker re-keys the model live; the meter and the ratio show the raw proximity
/// whatever model is selected, so a run can be calibrated by reading it.
fn loudness_card<'a>(metrics: &FrameMetrics) -> Element<'a, Message> {
    let models: Vec<String> = VolumeModel::all()
        .iter()
        .map(|model| model.name().to_string())
        .collect();
    let model = if metrics.status.volume_model.is_empty() {
        "proximity".to_string()
    } else {
        metrics.status.volume_model.clone()
    };
    card(
        "LOUDNESS",
        column![
            pick_list(models, Some(model), Message::PickVolume).width(Length::Fill),
            canvas(Meter {
                value: metrics.sound.proximity,
                color: PROXIMITY,
            })
            .width(Length::Fill)
            .height(14),
            kv(
                "proximity",
                format!(
                    "{:.0} % · {:.3} palm/frame",
                    metrics.sound.proximity * 100.0,
                    metrics.sound.proximity_ratio
                ),
            ),
            kv(
                "approach",
                format!(
                    "{:+.2} {}",
                    metrics.sound.approach,
                    if metrics.sound.approach > 0.05 {
                        "closing in"
                    } else if metrics.sound.approach < -0.05 {
                        "backing off"
                    } else {
                        "steady"
                    }
                ),
            ),
        ]
        .spacing(8),
    )
}

fn meter_card<'a>(title: &'a str, value: f32, color: Color) -> Element<'a, Message> {
    column![
        text(title).size(11).color(MUTED),
        canvas(Meter { value, color })
            .width(Length::Fill)
            .height(14),
        text(format!("{:.0}%", value * 100.0)).size(13).color(TEXT),
    ]
    .spacing(6)
    .into()
}

/// One stage's tail, as a single line: the median, the worst frame in the last
/// four seconds, and whether the stage is blowing the 33 ms frame budget.
fn stage_line<'a>(name: &'a str, latency: &Latency) -> Element<'a, Message> {
    // p95 is the honest test: a stage whose 95th percentile exceeds the frame
    // interval is dropping frames often enough to hear.
    let over_budget = latency.p95 > 33.0;
    row![
        text(name).size(11).color(MUTED),
        space::horizontal(),
        text(format!(
            "p50 {:.1}  p95 {:.1}  p99 {:.1}  max {:.1} ms{}",
            latency.p50,
            latency.p95,
            latency.p99,
            latency.max,
            if over_budget { "  • over budget" } else { "" }
        ))
        .size(12)
        .color(if over_budget { ALARM } else { TEXT }),
    ]
    .spacing(8)
    .into()
}

fn perf_card<'a>(metrics: &'a FrameMetrics) -> Element<'a, Message> {
    card(
        "PERFORMANCE",
        column![
            kv("fps", format!("{:.1}", metrics.perf.fps)),
            kv("inference", format!("{:.2} ms", metrics.perf.frame_ms)),
            kv("capture", format!("{:.2} ms", metrics.perf.capture_ms)),
            kv("latency", format!("{:.2} ms", metrics.perf.latency_ms)),
            kv("detector", format!("{:.0} µs", metrics.perf.detector_us)),
            kv(
                "landmarker",
                format!("{:.0} µs", metrics.perf.landmarker_us)
            ),
            kv("frames", format!("{}", metrics.perf.frames)),
            kv(
                "dropped",
                format!(
                    "{} of {} frames",
                    metrics.perf.dropped, metrics.perf.captured
                ),
            ),
            kv("uptime", format!("{} s", metrics.perf.uptime_ms / 1000)),
            // Averages hide the tail; the percentiles are what show a regression.
            stage_line("capture", &metrics.perf.profile.capture),
            stage_line("inference", &metrics.perf.profile.inference),
            stage_line("camera→UI", &metrics.perf.profile.end_to_end),
            stage_line("dispatch", &metrics.perf.profile.dispatch),
            kv(
                "tail window",
                format!("{} inference samples", metrics.perf.profile.inference.count),
            ),
        ]
        .spacing(4),
    )
}

fn status_card<'a>(metrics: &'a FrameMetrics) -> Element<'a, Message> {
    let status = if metrics.status.paused {
        "paused".to_string()
    } else if metrics.hand.detected {
        "tracking".to_string()
    } else {
        format!("lost {} ms", metrics.hand.lost_ms)
    };

    card(
        "STATUS",
        column![
            kv("state", status),
            kv(
                "pitch anchor",
                format!(
                    "tip {:.0}, {:.0} / {:.0} x {:.0} px",
                    metrics.hand.tip_x,
                    metrics.hand.tip_y,
                    metrics.hand.frame_size.0,
                    metrics.hand.frame_size.1
                ),
            ),
            kv(
                "cell",
                format!(
                    "deg {} · octave {}",
                    metrics.hand.grid_col,
                    metrics
                        .scene
                        .layout
                        .octaves
                        .get(metrics.hand.grid_row)
                        .map_or(0, |o| o - 1)
                ),
            ),
            kv("landmarks", format!("{}", metrics.hand.landmark_count)),
        ]
        .spacing(4),
    )
}

/// The two hands and which is doing what. The modulator's numbers are the raw
/// sources behind the effect chain, so this card is where a player checks that the
/// second hand is actually being seen before blaming the sound.
fn hands_card<'a>(metrics: &'a FrameMetrics) -> Element<'a, Message> {
    let modulator = &metrics.modulator;
    let state = if modulator.detected {
        format!(
            "seen ({:.2}) {:.0} px away",
            modulator.confidence, modulator.gap_px
        )
    } else {
        format!("lost for {} ms", modulator.lost_ms)
    };

    card(
        "HANDS",
        column![
            kv(
                "pitch",
                if metrics.hand.detected {
                    "playing"
                } else {
                    "searching"
                }
                .to_string(),
            ),
            kv("modulator", state),
            canvas(Meter {
                value: modulator.gap_level,
                color: PROXIMITY,
            })
            .width(Length::Fill)
            .height(14),
            kv(
                "gap",
                format!(
                    "{:.2}x touching ({:.0} px)",
                    modulator.gap_ratio, modulator.gap_px
                ),
            ),
            small_button("swap hands", Message::SwapHands),
        ]
        .spacing(6),
    )
}

fn geometry_card<'a>(metrics: &'a FrameMetrics) -> Element<'a, Message> {
    let fingers: Vec<Element<'a, Message>> = metrics
        .hand
        .geometry
        .extension
        .iter()
        .enumerate()
        .map(|(i, value)| {
            row![
                text(FINGER_NAMES[i]).size(10).color(MUTED),
                canvas(Meter {
                    value: (*value / 1.2).clamp(0.0, 1.0),
                    color: Color::from_rgb8(120, 170, 220),
                })
                .width(Length::Fill)
                .height(8),
                text(format!("{:.2}", value)).size(10).color(TEXT),
            ]
            .spacing(6)
            .into()
        })
        .collect();

    card(
        "HAND GEOMETRY",
        column![
            kv("spread", format!("{:.2}", metrics.hand.geometry.spread)),
            kv("tilt", format!("{:.0}°", metrics.hand.geometry.tilt_deg)),
            kv("jitter", format!("{:.1} px", metrics.hand.jitter_px)),
            kv(
                "palm",
                format!("{:.0} px", metrics.hand.geometry.palm_length)
            ),
            Column::with_children(fingers),
        ]
        .spacing(4),
    )
}

fn sparkline_card<'a>(
    title: &'a str,
    samples: &'a [f32],
    range: (f32, f32),
    color: Color,
) -> Element<'a, Message> {
    card(
        title,
        canvas(Sparkline {
            samples: samples.to_vec(),
            range,
            color,
        })
        .width(Length::Fill)
        .height(60),
    )
}

fn log_card<'a>(metrics: &'a FrameMetrics) -> Element<'a, Message> {
    let lines: Vec<Element<'a, Message>> = metrics
        .status
        .log
        .iter()
        .rev()
        .take(6)
        .map(|entry| {
            text(format!("{}s  {}", entry.uptime_ms / 1000, entry.detail))
                .size(11)
                .color(MUTED)
                .into()
        })
        .collect();

    card("EVENT LOG", Column::with_children(lines))
}
