//! `#![no_std]` software synthesizers for the Torus Games GBA Stereo `DirectSound` engine.
//!
//! Provides two complementary synthesis backends:
//! - [`AccuracySynth`]: Hardware-faithful 17.15 fixed-point stereo `DirectSound` mixer matching
//!   the IWRAM ARM assembly (`(pcm_i8 * gain) >> 13`, saturating 8-bit Left/Right accumulation,
//!   `256 / N` headroom table, and loop-count decrement).
//! - [`StudioSynth`]: High-fidelity `48,000 Hz` `f32` stereo renderer with linear interpolation,
//!   smooth stereo imaging, and guaranteed finite non-NaN output.

use crate::detect::Revision;
use crate::parse::{Sample, TorusAudio};
use crate::seq::SongPlayer;
use crate::{HARDWARE_RATE_LOW_HZ, SCALE_LOW, TICK_SAMPLES};

/// Fixed-point fractional bit width used by the IWRAM ARM mixer (17.15 format).
pub const FP15_SHIFT: u32 = 15;

/// Unity sample step in 17.15 fixed point (`1 << 15 = 32,768`).
pub const FP15_ONE: u32 = 1 << FP15_SHIFT;

/// Default group master volume (`0..=64`).
pub const DEFAULT_MASTER_VOLUME: u8 = 64;

/// Exact 72-entry 6-octave Amiga period table (finetune 0, C-0 = `1712` through B-5 = `28`).
pub const AMIGA_PERIODS_FT0: [u16; 72] = [
    1712, 1616, 1524, 1440, 1356, 1280, 1208, 1140, 1076, 1016, 960, 906, 856, 808, 762, 720, 678,
    640, 604, 570, 538, 508, 480, 453, 428, 404, 381, 360, 339, 320, 302, 285, 269, 254, 240, 226,
    214, 202, 190, 180, 169, 160, 151, 142, 134, 127, 120, 113, 107, 101, 95, 90, 84, 80, 75, 71,
    67, 63, 60, 56, 53, 50, 47, 45, 42, 40, 37, 35, 33, 31, 30, 28,
];

/// Exact 16-entry per-channel headroom lookup table (`256 / N`) from the driver binary.
pub const HEADROOM_TABLE: [u8; 16] = [
    0, 0, 128, 85, 64, 51, 42, 36, 32, 28, 25, 23, 21, 19, 18, 17,
];

/// Finetune period scale factors in Q16 (`2^(-ft / 96)` for signed 4-bit `ft` in `0..=15`).
const FINETUNE_Q16: [u32; 16] = [
    65536, 65065, 64597, 64132, 63671, 63213, 62758, 62307, 69433, 68933, 68437, 67945, 67456,
    66971, 66489, 66011,
];

/// Resolves a 1-based tracker `note` and 4-bit `finetune` (`0..=15`) to an Amiga period.
///
/// For [`Revision::Rev0`] (4-octave table starting at C-1 = `856`), `note` is shifted up by
/// one octave (`+12` semitones) into the 6-octave table. Returns `0` for `note == 0`.
#[must_use]
pub const fn note_to_period(note: u8, finetune: u8, revision: Revision) -> u16 {
    if note == 0 {
        return 0;
    }
    let idx0 = (note - 1) as usize;
    let idx = match revision {
        Revision::Rev0 => idx0 + 12,
        Revision::Rev1 | Revision::Rev2 => idx0,
    };
    let clamped = if idx >= AMIGA_PERIODS_FT0.len() {
        AMIGA_PERIODS_FT0.len() - 1
    } else {
        idx
    };
    let base = AMIGA_PERIODS_FT0[clamped] as u32;
    let ft = (finetune & 0x0F) as usize;
    if ft == 0 {
        base as u16
    } else {
        ((base * FINETUNE_Q16[ft] + 32_768) >> 16) as u16
    }
}

/// Computes the 17.15 fixed-point sample increment matching `SWI 6 Div(scale << 16, period)`.
#[must_use]
pub const fn compute_pitch_step(period: u16, scale: u8) -> u32 {
    if period == 0 {
        return 0;
    }
    ((scale as u32) << 16) / (period as u32)
}

/// Converts an Amiga `period` and driver `scale` / `sample_rate_hz` to effective playback Hz.
#[must_use]
pub fn period_to_playback_hz(period: u16, scale: u8, sample_rate_hz: u32) -> f64 {
    if period == 0 || sample_rate_hz == 0 {
        return 0.0;
    }
    let step = compute_pitch_step(period, scale) as f64;
    (step / FP15_ONE as f64) * (sample_rate_hz as f64)
}

/// Computes the hardware mixer gain word `((channel_vol * master_vol * headroom) >> 5)`.
#[must_use]
pub const fn compute_voice_gain(channel_vol: u8, master_vol: u8, num_channels: usize) -> i16 {
    let ch_v = if channel_vol > 64 { 64 } else { channel_vol as u32 };
    let mast_v = if master_vol > 64 { 64 } else { master_vol as u32 };
    let headroom: u32 = if num_channels <= 1 {
        256
    } else if num_channels < HEADROOM_TABLE.len() {
        HEADROOM_TABLE[num_channels] as u32
    } else {
        256 / (num_channels as u32)
    };
    ((ch_v * mast_v * headroom) >> 5) as i16
}

/// Clamps an accumulated 8-bit `DirectSound` FIFO sample to `[-128, 127]` and scales to `i16`.
#[must_use]
pub const fn finalize_sample_dma8(accum_i8: i32) -> i16 {
    let clamped = if accum_i8 < -128 {
        -128
    } else if accum_i8 > 127 {
        127
    } else {
        accum_i8
    };
    (clamped as i16) << 8
}

/// Per-channel hardware playback voice state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TorusVoice {
    /// Current sample position in 17.15 fixed point.
    pub pos_fp15: u32,
    /// Per-sample phase increment in 17.15 fixed point.
    pub step_fp15: u32,
    /// Current channel volume (`0..=64`).
    pub volume: u8,
    /// Remaining loop count (`0` = infinite loop; `1` = stop at end; `N > 1` = decrement on wrap).
    pub loop_count: u8,
    /// Zero-based channel index (even = Left `FIFO_A`, odd = Right `FIFO_B`).
    pub channel: u8,
    /// Whether the voice is currently active.
    pub active: bool,
}

impl TorusVoice {
    /// Creates an inactive voice bound to `channel`.
    #[must_use]
    pub const fn inactive(channel: u8) -> Self {
        Self {
            pos_fp15: 0,
            step_fp15: 0,
            volume: 0,
            loop_count: 0,
            channel,
            active: false,
        }
    }

    /// Triggers `sample` at the given Amiga `period`, `volume` (`0..=64`), `channel`, and `scale`.
    #[must_use]
    pub const fn trigger(
        sample: &Sample<'_>,
        period: u16,
        volume: u8,
        channel: u8,
        scale: u8,
    ) -> Self {
        let vol = if volume > 64 { 64 } else { volume };
        Self {
            pos_fp15: 0,
            step_fp15: compute_pitch_step(period, scale),
            volume: vol,
            loop_count: sample.header.loop_count,
            channel,
            active: !sample.pcm.is_empty() && period != 0,
        }
    }

    /// Returns `true` if this voice is routed to the Right channel (`FIFO_B`, odd channel index).
    #[must_use]
    pub const fn is_right_channel(&self) -> bool {
        (self.channel & 1) != 0
    }
}

/// Hardware-faithful Torus Games Stereo `DirectSound` mixer (`12,797 Hz` or `15,280 Hz`).
#[derive(Debug, Clone, Copy)]
pub struct AccuracySynth {
    sample_rate_hz: u32,
    scale: u8,
    master_volume: u8,
}

impl Default for AccuracySynth {
    fn default() -> Self {
        Self::new(HARDWARE_RATE_LOW_HZ, SCALE_LOW)
    }
}

impl AccuracySynth {
    /// Creates a new hardware-accurate synthesizer at `sample_rate_hz` with pitch `scale`.
    #[must_use]
    pub const fn new(sample_rate_hz: u32, scale: u8) -> Self {
        Self {
            sample_rate_hz: if sample_rate_hz == 0 {
                HARDWARE_RATE_LOW_HZ
            } else {
                sample_rate_hz
            },
            scale: if scale == 0 { SCALE_LOW } else { scale },
            master_volume: DEFAULT_MASTER_VOLUME,
        }
    }

    /// Returns the configured output sample rate in Hz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Returns the pitch scale constant (`139` for Mode 0, `117` for Mode 1).
    #[must_use]
    pub const fn scale(&self) -> u8 {
        self.scale
    }

    /// Sets the master volume (`0..=64`).
    pub fn set_master_volume(&mut self, volume: u8) {
        self.master_volume = volume.min(64);
    }

    /// Mixes a single [`TorusVoice`] into 8-bit signed Left/Right FIFO scratch buffers,
    /// reproducing the exact IWRAM ARM assembly arithmetic.
    pub fn mix_voice_dma8(
        &self,
        sample: &Sample<'_>,
        voice: &mut TorusVoice,
        num_channels: usize,
        left_dma8: &mut [i8],
        right_dma8: &mut [i8],
    ) {
        let frames = left_dma8.len().min(right_dma8.len());
        if !voice.active || sample.pcm.is_empty() || frames == 0 {
            return;
        }
        let target = if voice.is_right_channel() {
            &mut right_dma8[..frames]
        } else {
            &mut left_dma8[..frames]
        };

        let gain = i32::from(compute_voice_gain(
            voice.volume,
            self.master_volume,
            num_channels,
        ));
        let pcm = sample.pcm;
        let looped = sample.header.is_looped();
        let loop_end = (sample.header.loop_end() as usize).min(pcm.len());
        let loop_len = (sample.header.loop_length as usize).min(loop_end);
        let loop_end_fp = (loop_end as u32) << FP15_SHIFT;
        let loop_len_fp = (loop_len as u32) << FP15_SHIFT;
        let end_fp = (pcm.len() as u32) << FP15_SHIFT;

        for out in target.iter_mut() {
            if !voice.active {
                break;
            }
            if looped && loop_len > 0 {
                if voice.pos_fp15 >= loop_end_fp {
                    voice.pos_fp15 = voice.pos_fp15.wrapping_sub(loop_len_fp);
                    if voice.loop_count > 0 {
                        voice.loop_count -= 1;
                        if voice.loop_count == 0 {
                            voice.active = false;
                            break;
                        }
                    }
                }
            } else if voice.pos_fp15 >= end_fp {
                voice.active = false;
                break;
            }

            let idx = (voice.pos_fp15 >> FP15_SHIFT) as usize;
            let Some(&raw_byte) = pcm.get(idx) else {
                voice.active = false;
                break;
            };
            let s = i32::from(raw_byte as i8);
            let contrib = (s * gain) >> 13;
            let mixed = (i32::from(*out) + contrib).clamp(-128, 127);
            *out = mixed as i8;

            voice.pos_fp15 = voice.pos_fp15.wrapping_add(voice.step_fp15);
        }
    }

    /// Renders a single [`TorusVoice`] directly into 16-bit stereo PCM output buffers.
    pub fn render_voice_stereo_i16(
        &self,
        sample: &Sample<'_>,
        voice: &mut TorusVoice,
        num_channels: usize,
        left_out: &mut [i16],
        right_out: &mut [i16],
    ) {
        let frames = left_out.len().min(right_out.len());
        let mut offset = 0usize;
        let mut l_buf = [0i8; TICK_SAMPLES];
        let mut r_buf = [0i8; TICK_SAMPLES];

        while offset < frames {
            let chunk = (frames - offset).min(TICK_SAMPLES);
            l_buf[..chunk].fill(0);
            r_buf[..chunk].fill(0);
            self.mix_voice_dma8(
                sample,
                voice,
                num_channels,
                &mut l_buf[..chunk],
                &mut r_buf[..chunk],
            );
            for i in 0..chunk {
                left_out[offset + i] = finalize_sample_dma8(i32::from(l_buf[i]));
                right_out[offset + i] = finalize_sample_dma8(i32::from(r_buf[i]));
            }
            offset += chunk;
        }
    }

    /// Renders `ticks` hardware Timer 2 ticks (`ticks * 256` stereo frames) of a [`SongPlayer`].
    pub fn render_song_ticks_i16(
        &self,
        audio: &TorusAudio<'_>,
        player: &mut SongPlayer,
        left_out: &mut [i16],
        right_out: &mut [i16],
    ) -> usize {
        let total_frames = left_out.len().min(right_out.len());
        let mut offset = 0usize;
        let mut l_buf = [0i8; TICK_SAMPLES];
        let mut r_buf = [0i8; TICK_SAMPLES];
        let num_ch = usize::from(player.num_channels()).max(1);

        while offset < total_frames {
            player.step_tick(audio);
            let chunk = (total_frames - offset).min(TICK_SAMPLES);
            l_buf[..chunk].fill(0);
            r_buf[..chunk].fill(0);

            for c in 0..num_ch {
                if let Some((voice, sample)) = player.channel_voice_and_sample(audio, c) {
                    self.mix_voice_dma8(
                        &sample,
                        voice,
                        num_ch,
                        &mut l_buf[..chunk],
                        &mut r_buf[..chunk],
                    );
                }
            }
            for i in 0..chunk {
                left_out[offset + i] = finalize_sample_dma8(i32::from(l_buf[i]));
                right_out[offset + i] = finalize_sample_dma8(i32::from(r_buf[i]));
            }
            offset += chunk;
        }
        offset
    }
}

/// High-fidelity `48,000 Hz` stereo `f32` synthesizer with linear interpolation.
#[derive(Debug, Clone, Copy)]
pub struct StudioSynth {
    sample_rate_hz: u32,
    master_gain: f32,
}

impl Default for StudioSynth {
    fn default() -> Self {
        Self::new(48_000)
    }
}

impl StudioSynth {
    /// Creates a new studio synthesizer targeting `sample_rate_hz` (typically `48,000 Hz`).
    #[must_use]
    pub const fn new(sample_rate_hz: u32) -> Self {
        Self {
            sample_rate_hz: if sample_rate_hz == 0 {
                48_000
            } else {
                sample_rate_hz
            },
            master_gain: 1.0,
        }
    }

    /// Returns the configured output sample rate in Hz.
    #[must_use]
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Sets the linear master output gain (clamped to `[0.0, 2.0]`, non-finite ignored).
    pub fn set_master_gain(&mut self, gain: f32) {
        if gain.is_finite() {
            self.master_gain = gain.clamp(0.0, 2.0);
        }
    }

    /// Renders a single [`Sample`] with linear interpolation into stereo `f32` buffers.
    ///
    /// - `pos`: fractional sample cursor updated in place.
    /// - `playback_hz`: source playback rate in Hz (e.g. from [`period_to_playback_hz`]).
    /// - `volume`: channel volume (`0..=64`).
    /// - `pan`: stereo pan in `[-1.0, 1.0]` (`-1.0` = hard Left, `0.0` = center, `+1.0` = hard Right).
    #[allow(clippy::too_many_arguments)]
    pub fn render_voice_f32(
        &self,
        sample: &Sample<'_>,
        pos: &mut f64,
        playback_hz: f64,
        volume: u8,
        pan: f32,
        left_out: &mut [f32],
        right_out: &mut [f32],
    ) {
        let frames = left_out.len().min(right_out.len());
        if sample.pcm.is_empty()
            || frames == 0
            || !playback_hz.is_finite()
            || playback_hz <= 0.0
            || !pos.is_finite()
            || *pos < 0.0
        {
            return;
        }

        let pcm = sample.pcm;
        let len = pcm.len();
        let looped = sample.header.is_looped();
        let loop_end = (sample.header.loop_end() as usize).min(len);
        let loop_len = (sample.header.loop_length as usize).min(loop_end);
        let step = playback_hz / f64::from(self.sample_rate_hz);

        let vol_norm = f32::from(volume.min(64)) / 64.0 * self.master_gain;
        let p = if pan.is_finite() {
            pan.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let gain_l = vol_norm * (0.5 * (1.0 - p)).min(1.0);
        let gain_r = vol_norm * (0.5 * (1.0 + p)).min(1.0);

        for i in 0..frames {
            if looped && loop_len > 0 {
                while *pos >= loop_end as f64 {
                    *pos -= loop_len as f64;
                }
            } else if *pos >= len as f64 {
                break;
            }

            let idx0 = *pos as usize;
            let frac = (*pos - idx0 as f64) as f32;
            let idx1 = if idx0 + 1 < len {
                idx0 + 1
            } else if looped && loop_len > 0 {
                loop_end - loop_len
            } else {
                idx0
            };

            let s0 = f32::from(pcm[idx0] as i8) / 128.0;
            let s1 = f32::from(pcm[idx1] as i8) / 128.0;
            let interp = s0 + (s1 - s0) * frac;

            left_out[i] = (left_out[i] + interp * gain_l).clamp(-1.0, 1.0);
            right_out[i] = (right_out[i] + interp * gain_r).clamp(-1.0, 1.0);

            *pos += step;
        }
    }

    /// Renders a [`SongPlayer`] at `self.sample_rate_hz()` (default `48,000 Hz`) into stereo `f32`
    /// output buffers, advancing the sequencer at `50.0 Hz` (`12,797 Hz / 256` ticks/sec).
    pub fn render_song_f32(
        &self,
        audio: &TorusAudio<'_>,
        player: &mut SongPlayer,
        left_out: &mut [f32],
        right_out: &mut [f32],
    ) -> usize {
        let total_frames = left_out.len().min(right_out.len());
        left_out[..total_frames].fill(0.0);
        right_out[..total_frames].fill(0.0);

        let frames_per_tick = ((u64::from(self.sample_rate_hz) * TICK_SAMPLES as u64)
            / u64::from(HARDWARE_RATE_LOW_HZ))
            .max(1) as usize;
        let num_ch = usize::from(player.num_channels()).max(1);
        let ch_scale = 1.0 / (num_ch as f32 * 0.5).max(1.0);

        let mut offset = 0usize;
        while offset < total_frames {
            player.step_tick(audio);
            let chunk = (total_frames - offset).min(frames_per_tick);

            for c in 0..num_ch {
                if let Some((voice, sample)) = player.channel_voice_and_sample(audio, c) {
                    let hz = (f64::from(voice.step_fp15) / f64::from(FP15_ONE))
                        * f64::from(HARDWARE_RATE_LOW_HZ);
                    let mut pos = f64::from(voice.pos_fp15) / f64::from(FP15_ONE);
                    // Subtle stereo separation (70% L/R) for pleasant studio listening.
                    let pan = if voice.is_right_channel() { 0.7 } else { -0.7 };
                    let scaled_vol =
                        ((f32::from(voice.volume) * ch_scale).clamp(0.0, 64.0)) as u8;
                    self.render_voice_f32(
                        &sample,
                        &mut pos,
                        hz,
                        scaled_vol,
                        pan,
                        &mut left_out[offset..offset + chunk],
                        &mut right_out[offset..offset + chunk],
                    );
                    let max_fp = (sample.pcm.len() as u64) << FP15_SHIFT;
                    let new_fp = (pos * f64::from(FP15_ONE)) as u64;
                    if !sample.header.is_looped() && new_fp >= max_fp {
                        voice.active = false;
                    } else {
                        voice.pos_fp15 = new_fp.min(u64::from(u32::MAX)) as u32;
                    }
                }
            }
            offset += chunk;
        }
        offset
    }
}
