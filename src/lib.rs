//! Clean-room `#![no_std]` parser, software synthesizers, ProTracker-derived sequencer,
//! WAV16 exporter, and `SoundFont` 2.04 builder for the Torus Games GBA Stereo `DirectSound`
//! audio engine.
//!
//! # Architecture Overview
//! - Stereo `DirectSound` output: `FIFO_A` (`0x040000A0`, Left, DMA1) and `FIFO_B`
//!   (`0x040000A4`, Right, DMA2 at `+0x200` byte offset), configured with
//!   `SOUNDCNT_H = 0x880E` (`Rev1`/`Rev2`) or `0xBB0E` (`Rev0`).
//! - Dual-rate hardware sample clock (Timer 0 + Timer 2 tick interrupt at 256 samples/tick):
//!   - Low rate (`Mode 0`): `TM0CNT_L = 0xFAE1` (`12,797.27 Hz`), `TM2CNT_L = 0xEB84` (`50.0 Hz`),
//!     pitch scale `139`.
//!   - High rate (`Mode 1`): `TM0CNT_L = 0xFBB6` (`15,279.80 Hz`), `TM2CNT_L = 0xEED8` (`59.69 Hz`),
//!     pitch scale `117`.
//! - Self-contained `MUSC` soundbank container holding a song table, a music sample table,
//!   and an SFX sample table, each preceded by a 32-bit entry count.
//! - Signed 8-bit PCM samples described by 12-byte descriptors (`Rev0`: signed 32-bit relative
//!   offset; `Rev1`/`Rev2`: packed signed 24-bit relative offset + 8-bit loop-count flags),
//!   mixed with 17.15 fixed-point resampling and `256 / N` per-channel headroom scaling.
//! - Fixed-stride 4-byte-per-cell ProTracker-derived patterns (64 rows per pattern, up to
//!   16 channels, hard-panned Left/Right by channel parity) with standard effects (`0`–`F`).
//!
//! # Quickstart
//!
//! ```rust
//! use torus_gba_audio::{
//!     AccuracySynth, Sample, SampleHeader, SampleKind, StudioSynth, TorusVoice,
//!     HARDWARE_RATE_LOW_HZ, SCALE_LOW,
//! };
//!
//! let pcm: [u8; 16] = [0, 24, 48, 72, 96, 120, 96, 72, 48, 24, 0, 232, 208, 184, 208, 232];
//! let sample = Sample {
//!     header: SampleHeader {
//!         pcm_offset: 0,
//!         length: pcm.len() as u32,
//!         loop_start: 0,
//!         loop_length: pcm.len() as u32,
//!         finetune: 0,
//!         volume: 64,
//!         loop_count: 0, // infinite loop
//!         kind: SampleKind::Music,
//!     },
//!     rom_offset: 0,
//!     pcm: &pcm,
//! };
//!
//! // Hardware-faithful 12,797 Hz stereo DirectSound synthesis
//! let synth = AccuracySynth::new(HARDWARE_RATE_LOW_HZ, SCALE_LOW);
//! let mut voice = TorusVoice::trigger(&sample, 428, 64, 0, SCALE_LOW);
//! let mut left_i16 = [0i16; 32];
//! let mut right_i16 = [0i16; 32];
//! synth.render_voice_stereo_i16(&sample, &mut voice, 4, &mut left_i16, &mut right_i16);
//! assert!(left_i16.iter().any(|&s| s != 0));
//!
//! // 48 kHz studio-quality stereo f32 rendering
//! let studio = StudioSynth::new(48_000);
//! let mut pos = 0.0f64;
//! let mut left_f32 = [0.0f32; 32];
//! let mut right_f32 = [0.0f32; 32];
//! studio.render_voice_f32(&sample, &mut pos, 8_287.0, 64, -0.5, &mut left_f32, &mut right_f32);
//! assert!(left_f32.iter().all(|s| s.is_finite()));
//! assert!(left_f32.iter().any(|&s| s != 0.0));
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod detect;
pub mod parse;
pub mod seq;
pub mod synth;

#[cfg(feature = "alloc")]
pub mod export;

pub use detect::{
    detect, detect_details, Detection, Revision, MUSC_MAGIC, PERIOD_TABLE_PREFIX, TIMER_TABLE_BYTES,
};
pub use parse::{
    parse, Error, Result, Sample, SampleHeader, SampleKind, Song, TorusAudio, MAX_GBA_ROM_BYTES,
    MAX_SAMPLES, MAX_SONGS,
};
pub use seq::{
    Cell, PatternRowIter, PatternView, SongPlayer, MAX_CHANNELS, PATTERN_ROWS,
};
pub use synth::{
    compute_pitch_step, compute_voice_gain, finalize_sample_dma8, note_to_period,
    period_to_playback_hz, AccuracySynth, StudioSynth, TorusVoice, AMIGA_PERIODS_FT0,
    DEFAULT_MASTER_VOLUME, FP15_ONE, FP15_SHIFT, HEADROOM_TABLE,
};

#[cfg(feature = "alloc")]
pub use export::{
    build_sf2, export_wav, export_wav_native, export_wav_stereo_i16, MAX_TOTAL_PCM_BYTES,
    MAX_WAV_SAMPLE_RATE_HZ, SF2_MAX_INAM_BYTES,
};

/// GBA ROM base address in the ARM7TDMI memory map.
pub const GBA_ROM_BASE: u32 = 0x0800_0000;

/// Hardware sample rate in Hz for Mode 0 (`TM0CNT_L = 0xFAE1` -> `16,777,216 / 1311 = 12,797.27 Hz`).
pub const HARDWARE_RATE_LOW_HZ: u32 = 12_797;

/// Hardware sample rate in Hz for Mode 1 (`TM0CNT_L = 0xFBB6` -> `16,777,216 / 1098 = 15,279.80 Hz`).
pub const HARDWARE_RATE_HIGH_HZ: u32 = 15_280;

/// Timer 0 reload (`TM0CNT_L`) for Mode 0 (`12,797 Hz`).
pub const TIMER0_RELOAD_LOW: u16 = 0xFAE1;

/// Timer 0 reload (`TM0CNT_L`) for Mode 1 (`15,280 Hz`).
pub const TIMER0_RELOAD_HIGH: u16 = 0xFBB6;

/// Timer 2 reload (`TM2CNT_L`, `/64` prescaler) for Mode 0 (`50.0 Hz` tick).
pub const TIMER2_RELOAD_LOW: u16 = 0xEB84;

/// Timer 2 reload (`TM2CNT_L`, `/64` prescaler) for Mode 1 (`59.69 Hz` tick).
pub const TIMER2_RELOAD_HIGH: u16 = 0xEED8;

/// Pitch scale byte for Mode 0 (`12,797 Hz` -> `139 * 2 * 12,797 = 3,557,566 Hz` Amiga clock).
pub const SCALE_LOW: u8 = 139;

/// Pitch scale byte for Mode 1 (`15,280 Hz` -> `117 * 2 * 15,280 = 3,575,520 Hz` Amiga clock).
pub const SCALE_HIGH: u8 = 117;

/// `SOUNDCNT_H` configuration for `Rev1`/`Rev2` stereo `DirectSound` output.
pub const SOUNDCNT_H_STEREO: u16 = 0x880E;

/// `SOUNDCNT_H` configuration for `Rev0` stereo `DirectSound` output.
pub const SOUNDCNT_H_REV0: u16 = 0xBB0E;

/// Number of stereo sample frames rendered per Timer 2 tick (`0x100`).
pub const TICK_SAMPLES: usize = 256;

/// Default Amiga period used when triggering SFX samples (`480`).
pub const SFX_DEFAULT_PERIOD: u16 = 480;

/// Native music sample rate in Hz for C-2 (`period = 428` at Mode 0 clock `3,557,566 Hz`).
pub const NATIVE_MUSIC_RATE_HZ: u32 = 8_312;

/// Native SFX sample rate in Hz (`period = 480` at Mode 0 clock `3,557,566 Hz`).
pub const NATIVE_SFX_RATE_HZ: u32 = 7_412;

/// MIDI root key corresponding to C-2 (`period = 428`, MIDI note `60`).
pub const ROOT_KEY: u8 = 60;
