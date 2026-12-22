//! Quiet clicks of the gears, without any recorded sound.

use std::f32::consts::TAU;

const PITCH: f32 = 1550.0;
const LOUDNESS: f32 = 0.055;
/// Decay rate in 1/s.
const DECAY: f32 = 700.0;
const TEETH: f32 = 12.0;

/// Tells when a tooth of the first gear passes.
#[derive(Debug, Default)]
pub struct Teeth {
    last: Option<i32>,
}

impl Teeth {
    pub fn passes(&mut self, angle: f32) -> bool {
        let tooth = (angle * TEETH / TAU).floor() as i32;
        self.last.replace(tooth).is_some_and(|last| last != tooth)
    }
}

/// One sine that fades.
#[derive(Debug, Default)]
pub struct Click {
    phase: f32,
    loudness: f32,
}

impl Click {
    pub fn strike(&mut self) {
        self.loudness = LOUDNESS;
    }

    pub fn silence(&mut self) {
        self.loudness = 0.0;
    }

    pub fn next(&mut self, rate: f32) -> f32 {
        self.phase = (self.phase + TAU * PITCH / rate) % TAU;
        let sample = self.phase.sin() * self.loudness;
        self.loudness *= (-DECAY / rate).exp();
        sample
    }
}

/// Opens the sound device with the first click.
pub struct Audio {
    pub enabled: bool,
    teeth: Teeth,
    output: Option<output::Output>,
    failed: bool,
}

impl Default for Audio {
    fn default() -> Self {
        Self { enabled: true, teeth: Teeth::default(), output: None, failed: false }
    }
}

impl Audio {
    pub fn reset(&mut self) {
        self.teeth = Teeth::default();
    }

    /// Follow the first gear.
    pub fn frame(&mut self, angle: f32, paused: bool) {
        let passes = self.teeth.passes(angle);
        let audible = self.enabled && !paused;
        if passes && audible && self.output.is_none() && !self.failed {
            match output::Output::open() {
                Ok(output) => self.output = Some(output),
                Err(error) => {
                    log::warn!("no sound: {error}");
                    self.failed = true;
                }
            }
        }
        if let Some(output) = &mut self.output {
            if passes && audible {
                output.strike();
            } else if !audible {
                output.silence();
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod output {
    use std::sync::{
        atomic::{AtomicU32, Ordering::Relaxed},
        Arc,
    };

    use cpal::{
        traits::{DeviceTrait, HostTrait, StreamTrait},
        FromSample, SampleFormat, SizedSample,
    };

    use super::Click;

    /// Values of the wish that the sound thread fulfills.
    const NOTHING: u32 = 0;
    const STRIKE: u32 = 1;
    const SILENCE: u32 = 2;

    pub struct Output {
        wish: Arc<AtomicU32>,
        _stream: cpal::Stream,
    }

    impl Output {
        pub fn open() -> Result<Self, String> {
            let device = cpal::default_host().default_output_device().ok_or("no sound device")?;
            let config = device.default_output_config().map_err(|e| e.to_string())?;
            let wish = Arc::new(AtomicU32::new(NOTHING));
            let shared = Arc::clone(&wish);
            let stream = match config.sample_format() {
                SampleFormat::F32 => stream::<f32>(&device, config.config(), shared),
                SampleFormat::I16 => stream::<i16>(&device, config.config(), shared),
                SampleFormat::I32 => stream::<i32>(&device, config.config(), shared),
                SampleFormat::U16 => stream::<u16>(&device, config.config(), shared),
                format => Err(format!("unsupported sample format {format}")),
            }?;
            stream.play().map_err(|e| e.to_string())?;
            Ok(Self { wish, _stream: stream })
        }

        pub fn strike(&mut self) {
            self.wish.store(STRIKE, Relaxed);
        }

        pub fn silence(&mut self) {
            self.wish.store(SILENCE, Relaxed);
        }
    }

    fn stream<T: SizedSample + FromSample<f32>>(
        device: &cpal::Device,
        config: cpal::StreamConfig,
        wish: Arc<AtomicU32>,
    ) -> Result<cpal::Stream, String> {
        let rate = config.sample_rate as f32;
        let channels = usize::from(config.channels).max(1);
        let mut click = Click::default();
        let fill = move |samples: &mut [T], _: &cpal::OutputCallbackInfo| {
            match wish.swap(NOTHING, Relaxed) {
                STRIKE => click.strike(),
                SILENCE => click.silence(),
                _ => {}
            }
            for frame in samples.chunks_mut(channels) {
                frame.fill(T::from_sample(click.next(rate)));
            }
        };
        let failed = |error| log::warn!("sound: {error}");
        device.build_output_stream(config, fill, failed, None).map_err(|e| e.to_string())
    }
}

#[cfg(target_arch = "wasm32")]
mod output {
    use wasm_bindgen::JsValue;
    use web_sys::{AudioContext, GainNode, OscillatorNode};

    use super::{DECAY, LOUDNESS, PITCH};

    /// A steady tone whose loudness the browser fades.
    pub struct Output {
        context: AudioContext,
        gain: GainNode,
        _tone: OscillatorNode,
    }

    impl Output {
        pub fn open() -> Result<Self, String> {
            Self::connect().map_err(|error| format!("{error:?}"))
        }

        fn connect() -> Result<Self, JsValue> {
            let context = AudioContext::new()?;
            let tone = context.create_oscillator()?;
            let gain = context.create_gain()?;
            tone.frequency().set_value(PITCH);
            gain.gain().set_value(0.0);
            tone.connect_with_audio_node(&gain)?;
            gain.connect_with_audio_node(&context.destination())?;
            tone.start()?;
            Ok(Self { context, gain, _tone: tone })
        }

        pub fn strike(&mut self) {
            // Browsers keep it suspended until the page was clicked.
            let _ = self.context.resume();
            let now = self.context.current_time();
            let gain = self.gain.gain();
            let faded = gain
                .cancel_scheduled_values(now)
                .and_then(|gain| gain.set_value_at_time(LOUDNESS, now))
                .and_then(|gain| gain.set_target_at_time(0.0, now, 1.0 / f64::from(DECAY)));
            if let Err(error) = faded {
                log::warn!("sound: {error:?}");
            }
        }

        pub fn silence(&mut self) {
            let _ = self.gain.gain().cancel_scheduled_values(self.context.current_time());
            self.gain.gain().set_value(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_click_is_a_short_quiet_tone() {
        let rate = 48_000.0;
        let mut click = Click::default();
        assert_eq!(click.next(rate), 0.0);
        click.strike();
        let samples: Vec<f32> = (0..4800).map(|_| click.next(rate)).collect();
        let peak = |range: std::ops::Range<usize>| {
            samples[range].iter().fold(0.0f32, |peak, sample| peak.max(sample.abs()))
        };
        assert!((0.04..=0.055).contains(&peak(0..48)));
        // Ten milliseconds are seven time constants.
        assert!((1e-5..1.2e-4).contains(&peak(480..528)), "{}", peak(480..528));
        // 1550 Hz crosses zero upwards 31 times in 20 ms.
        let crossings = samples[..960].windows(2).filter(|w| w[0] <= 0.0 && w[1] > 0.0).count();
        assert!((30..=32).contains(&crossings), "{crossings}");
    }

    #[test]
    fn every_tooth_clicks_once_both_ways() {
        let mut teeth = Teeth::default();
        let turn = |teeth: &mut Teeth, range: &mut dyn Iterator<Item = i32>| {
            range.filter(|i| teeth.passes((*i as f32 + 0.5) * TAU / 1000.0)).count()
        };
        assert_eq!(turn(&mut teeth, &mut (0..1000)), 11);
        assert_eq!(turn(&mut teeth, &mut (0..1000).rev()), 11);
    }
}
