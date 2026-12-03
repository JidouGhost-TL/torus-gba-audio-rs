//! Zero-allocation ProTracker-derived pattern decoder and tick sequencer for Torus Games songs.
//!
//! Each pattern consists of [`PATTERN_ROWS`] (`64`) rows, with `num_channels` 4-byte cells per
//! row:
//! - Byte 0: high nibble = ProTracker effect (`0x0..=0xF`)
//! - Byte 1: 1-based sample number (`0` = keep current sample)
//! - Byte 2: 1-based note index (`0` = none; `1..=48` for `Rev0`, `1..=72` for `Rev1`/`Rev2`)
//! - Byte 3: effect parameter (`0x00..=0xFF`; note that Pattern Break `Dxx` stores the target
//!   row as a plain binary byte `0..63`, unlike original ProTracker's BCD encoding)

use crate::detect::Revision;
use crate::parse::{Sample, Song, TorusAudio};
use crate::synth::{compute_pitch_step, note_to_period, TorusVoice};
use crate::{HARDWARE_RATE_HIGH_HZ, HARDWARE_RATE_LOW_HZ, SCALE_HIGH, SCALE_LOW};

/// Number of rows in every Torus Games tracker pattern.
pub const PATTERN_ROWS: usize = 64;

/// Maximum number of music channels supported by [`SongPlayer`].
pub const MAX_CHANNELS: usize = 16;

/// Default ProTracker song speed (ticks per row).
pub const DEFAULT_SPEED: u8 = 6;

/// Standard 32-entry ProTracker sine wave table (`0..=255`) for vibrato and tremolo.
const SINE_TABLE: [u8; 32] = [
    0, 24, 49, 74, 97, 120, 141, 161, 180, 197, 212, 224, 235, 244, 250, 253, 255, 253, 250, 244,
    235, 224, 212, 197, 180, 161, 141, 120, 97, 74, 49, 24,
];

/// A single decoded 4-byte pattern cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Cell {
    /// ProTracker effect command (`0x0..=0xF`, from high nibble of byte 0).
    pub effect: u8,
    /// 1-based music sample index (`0` = no sample change).
    pub sample: u8,
    /// 1-based note index (`0` = no note trigger).
    pub note: u8,
    /// Effect parameter byte (`0x00..=0xFF`).
    pub param: u8,
}

impl Cell {
    /// Decodes a 4-byte cell slice.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 4]) -> Self {
        Self {
            effect: bytes[0] >> 4,
            sample: bytes[1],
            note: bytes[2],
            param: bytes[3],
        }
    }
}

/// Zero-copy view of a 64-row tracker pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatternView<'a> {
    data: &'a [u8],
    num_channels: u8,
}

impl<'a> PatternView<'a> {
    /// Creates a new pattern view from raw bytes and channel count.
    #[must_use]
    pub const fn new(data: &'a [u8], num_channels: u8) -> Self {
        Self { data, num_channels }
    }

    /// Returns the number of channels per row.
    #[must_use]
    pub const fn num_channels(&self) -> u8 {
        self.num_channels
    }

    /// Returns the cell at `(row, channel)`, or `None` if out of bounds.
    #[must_use]
    pub fn cell(&self, row: usize, channel: usize) -> Option<Cell> {
        if row >= PATTERN_ROWS || channel >= usize::from(self.num_channels) {
            return None;
        }
        let off = (row * usize::from(self.num_channels) + channel) * 4;
        let b = self.data.get(off..off + 4)?;
        Some(Cell::from_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Returns an iterator over all cells in `row`.
    #[must_use]
    pub fn row_cells(&self, row: usize) -> PatternRowIter<'a> {
        let ch = usize::from(self.num_channels);
        let start = if row < PATTERN_ROWS {
            row * ch * 4
        } else {
            self.data.len()
        };
        let end = start.saturating_add(ch * 4).min(self.data.len());
        PatternRowIter {
            slice: self.data.get(start..end).unwrap_or(&[]),
            pos: 0,
        }
    }
}

/// Zero-allocation iterator over the cells of a single pattern row.
#[derive(Debug, Clone)]
pub struct PatternRowIter<'a> {
    slice: &'a [u8],
    pos: usize,
}

impl Iterator for PatternRowIter<'_> {
    type Item = Cell;

    fn next(&mut self) -> Option<Self::Item> {
        let b = self.slice.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(Cell::from_bytes([b[0], b[1], b[2], b[3]]))
    }
}

impl core::iter::FusedIterator for PatternRowIter<'_> {}

#[derive(Debug, Clone, Copy)]
struct ChannelState {
    voice: TorusVoice,
    sample_index: Option<usize>,
    finetune: u8,
    base_note: u8,
    period: u16,
    target_period: u16,
    porta_speed: u8,
    vibrato_param: u8,
    vibrato_pos: u8,
    tremolo_param: u8,
    tremolo_pos: u8,
    sample_offset_bytes: u32,
    sample_loop_count: u8,
    effect: u8,
    param: u8,
    base_volume: u8,
}

impl ChannelState {
    const fn empty(channel: u8) -> Self {
        Self {
            voice: TorusVoice::inactive(channel),
            sample_index: None,
            finetune: 0,
            base_note: 0,
            period: 0,
            target_period: 0,
            porta_speed: 0,
            vibrato_param: 0,
            vibrato_pos: 0,
            tremolo_param: 0,
            tremolo_pos: 0,
            sample_offset_bytes: 0,
            sample_loop_count: 0,
            effect: 0,
            param: 0,
            base_volume: 64,
        }
    }
}

/// Stateful `#![no_std]` ProTracker-derived song sequencer driving up to [`MAX_CHANNELS`] voices.
#[derive(Debug, Clone)]
pub struct SongPlayer {
    song_index: usize,
    revision: Revision,
    num_orders: u8,
    num_channels: u8,
    order: u8,
    row: u8,
    speed: u8,
    tick: u8,
    scale: u8,
    jump_order: Option<u8>,
    break_row: Option<u8>,
    channels: [ChannelState; MAX_CHANNELS],
}

impl SongPlayer {
    /// Creates a new [`SongPlayer`] positioned at order `0`, row `0` of `song`.
    #[must_use]
    pub fn new(song: &Song<'_>, scale: u8) -> Self {
        let mut channels = [ChannelState::empty(0); MAX_CHANNELS];
        for (i, ch) in channels.iter_mut().enumerate() {
            *ch = ChannelState::empty(i as u8);
        }
        let ch_count = song.num_channels.min(MAX_CHANNELS as u8);
        Self {
            song_index: song.index,
            revision: song.revision,
            num_orders: song.num_orders,
            num_channels: ch_count,
            order: 0,
            row: 0,
            speed: DEFAULT_SPEED,
            tick: 0,
            scale: if scale == 0 { SCALE_LOW } else { scale },
            jump_order: None,
            break_row: None,
            channels,
        }
    }

    /// Returns the active song index.
    #[must_use]
    pub const fn song_index(&self) -> usize {
        self.song_index
    }

    /// Returns the current order index.
    #[must_use]
    pub const fn order(&self) -> u8 {
        self.order
    }

    /// Returns the current row (`0..64`).
    #[must_use]
    pub const fn row(&self) -> u8 {
        self.row
    }

    /// Returns the current speed (ticks per row).
    #[must_use]
    pub const fn speed(&self) -> u8 {
        self.speed
    }

    /// Returns the number of channels in the active song.
    #[must_use]
    pub const fn num_channels(&self) -> u8 {
        self.num_channels
    }

    /// Returns the pitch scale constant (`139` for Mode 0, `117` for Mode 1).
    #[must_use]
    pub const fn scale(&self) -> u8 {
        self.scale
    }

    /// Returns the hardware sample rate in Hz for this player's pitch scale
    /// ([`HARDWARE_RATE_HIGH_HZ`] for [`SCALE_HIGH`], otherwise [`HARDWARE_RATE_LOW_HZ`]).
    #[must_use]
    pub const fn hardware_rate_hz(&self) -> u32 {
        if self.scale == SCALE_HIGH {
            HARDWARE_RATE_HIGH_HZ
        } else {
            HARDWARE_RATE_LOW_HZ
        }
    }

    /// Returns the active voice and its music sample for `channel`, if playing.
    #[must_use]
    pub fn channel_voice_and_sample<'a>(
        &mut self,
        audio: &'a TorusAudio<'a>,
        channel: usize,
    ) -> Option<(&mut TorusVoice, Sample<'a>)> {
        let ch = self.channels.get_mut(channel)?;
        if !ch.voice.active {
            return None;
        }
        let sample = audio.music_sample(ch.sample_index?)?;
        if sample.pcm.is_empty() {
            return None;
        }
        Some((&mut ch.voice, sample))
    }

    /// Advances the sequencer by one hardware Timer 2 tick (`256` output samples).
    pub fn step_tick(&mut self, audio: &TorusAudio<'_>) {
        if self.tick == 0 {
            self.process_row(audio);
        } else {
            self.process_tick_effects();
        }

        self.tick = self.tick.saturating_add(1);
        let speed = self.speed.max(1);
        if self.tick >= speed {
            self.tick = 0;
            self.advance_row();
        }
    }

    fn advance_row(&mut self) {
        if let Some(target_order) = self.jump_order.take() {
            self.order = if target_order < self.num_orders {
                target_order
            } else {
                0
            };
            self.row = self.break_row.take().map_or(0, |r| if r < 64 { r } else { 0 });
            return;
        }
        if let Some(target_row) = self.break_row.take() {
            self.order = self.order.wrapping_add(1);
            if self.order >= self.num_orders {
                self.order = 0;
            }
            self.row = if target_row < 64 { target_row } else { 0 };
            return;
        }
        self.row = self.row.wrapping_add(1);
        if usize::from(self.row) >= PATTERN_ROWS {
            self.row = 0;
            self.order = self.order.wrapping_add(1);
            if self.order >= self.num_orders {
                self.order = 0;
            }
        }
    }

    fn process_row(&mut self, audio: &TorusAudio<'_>) {
        let Some(song) = audio.song(self.song_index) else {
            return;
        };
        let Some(pat) = song.pattern_at_order(usize::from(self.order)) else {
            return;
        };

        let ch_count = usize::from(self.num_channels);
        for c in 0..ch_count {
            let Some(cell) = pat.cell(usize::from(self.row), c) else {
                continue;
            };
            let ch = &mut self.channels[c];
            let prev_effect = ch.effect;
            let prev_param = ch.param;
            ch.effect = cell.effect;
            ch.param = cell.param;

            // Restore base pitch when Arpeggio (0xy) or Vibrato (4xy/6xy) ends or starts a new row.
            if ch.period != 0
                && ((prev_effect == 0x0 && prev_param != 0)
                    || prev_effect == 0x4
                    || prev_effect == 0x6)
            {
                ch.voice.step_fp15 = compute_pitch_step(ch.period, self.scale);
            }
            // Restore base volume when Tremolo (7xy) ends or starts a new row.
            if prev_effect == 0x7 {
                ch.voice.volume = ch.base_volume;
            }

            // Sample change (1-based)
            if cell.sample != 0 {
                let s_idx = usize::from(cell.sample - 1);
                if let Some(samp) = audio.music_sample(s_idx) {
                    ch.sample_index = Some(s_idx);
                    ch.finetune = samp.header.finetune & 0x0F;
                    ch.sample_loop_count = samp.header.loop_count;
                    ch.base_volume = samp.header.volume.min(64);
                    ch.voice.volume = ch.base_volume;
                }
            }

            // Effect 9xx: Sample offset (stored before trigger)
            if cell.effect == 0x9 && cell.param != 0 {
                ch.sample_offset_bytes = u32::from(cell.param) << 8;
            }

            // Note trigger (1-based)
            if cell.note != 0 {
                let period = note_to_period(cell.note, ch.finetune, self.revision);
                if period != 0 {
                    ch.base_note = cell.note;
                    ch.target_period = period;
                    if cell.effect != 0x3 && cell.effect != 0x5 {
                        ch.period = period;
                        ch.vibrato_pos = 0;
                        ch.tremolo_pos = 0;
                        if let Some(s_idx) = ch.sample_index {
                            if let Some(samp) = audio.music_sample(s_idx) {
                                ch.sample_loop_count = samp.header.loop_count;
                                ch.voice = TorusVoice::trigger(
                                    &samp,
                                    period,
                                    ch.voice.volume,
                                    c as u8,
                                    self.scale,
                                );
                                if cell.effect == 0x9 && ch.sample_offset_bytes < samp.header.length {
                                    ch.voice.pos_fp15 = ch.sample_offset_bytes << 15;
                                }
                            }
                        }
                    }
                }
            }

            // Row-0 effects
            match cell.effect {
                0x3 if cell.param != 0 => ch.porta_speed = cell.param,
                0x4 => {
                    if cell.param & 0xF0 != 0 {
                        ch.vibrato_param = (ch.vibrato_param & 0x0F) | (cell.param & 0xF0);
                    }
                    if cell.param & 0x0F != 0 {
                        ch.vibrato_param = (ch.vibrato_param & 0xF0) | (cell.param & 0x0F);
                    }
                }
                0x7 => {
                    if cell.param & 0xF0 != 0 {
                        ch.tremolo_param = (ch.tremolo_param & 0x0F) | (cell.param & 0xF0);
                    }
                    if cell.param & 0x0F != 0 {
                        ch.tremolo_param = (ch.tremolo_param & 0xF0) | (cell.param & 0x0F);
                    }
                }
                0xB => self.jump_order = Some(cell.param),
                0xC => {
                    let v = cell.param.min(64);
                    ch.base_volume = v;
                    ch.voice.volume = v;
                }
                // Pattern Break: Torus Games encodes target row as plain binary (0..63), not BCD.
                0xD => self.break_row = Some(cell.param),
                0xE => match cell.param >> 4 {
                    0x1 => {
                        ch.period = ch.period.saturating_sub(u16::from(cell.param & 0x0F)).max(28);
                        ch.voice.step_fp15 = compute_pitch_step(ch.period, self.scale);
                    }
                    0x2 => {
                        ch.period = ch.period.saturating_add(u16::from(cell.param & 0x0F)).min(1712);
                        ch.voice.step_fp15 = compute_pitch_step(ch.period, self.scale);
                    }
                    0xA => {
                        ch.base_volume = ch.base_volume.saturating_add(cell.param & 0x0F).min(64);
                        ch.voice.volume = ch.base_volume;
                    }
                    0xB => {
                        ch.base_volume = ch.base_volume.saturating_sub(cell.param & 0x0F);
                        ch.voice.volume = ch.base_volume;
                    }
                    _ => {}
                },
                0xF if cell.param > 0 && cell.param <= 31 => {
                    self.speed = cell.param;
                }
                _ => {}
            }
        }
    }

    fn process_tick_effects(&mut self) {
        let ch_count = usize::from(self.num_channels);
        for c in 0..ch_count {
            let ch = &mut self.channels[c];
            if ch.period == 0 {
                continue;
            }
            match ch.effect {
                0x0 if ch.param != 0 && ch.base_note != 0 => {
                    let semi = match self.tick % 3 {
                        0 => 0,
                        1 => ch.param >> 4,
                        _ => ch.param & 0x0F,
                    };
                    let p = note_to_period(
                        ch.base_note.saturating_add(semi),
                        ch.finetune,
                        self.revision,
                    );
                    if p != 0 {
                        ch.voice.step_fp15 = compute_pitch_step(p, self.scale);
                    }
                }
                0x1 => {
                    ch.period = ch.period.saturating_sub(u16::from(ch.param)).max(28);
                    ch.voice.step_fp15 = compute_pitch_step(ch.period, self.scale);
                }
                0x2 => {
                    ch.period = ch.period.saturating_add(u16::from(ch.param)).min(1712);
                    ch.voice.step_fp15 = compute_pitch_step(ch.period, self.scale);
                }
                0x3 | 0x5 => {
                    if ch.target_period != 0 && ch.porta_speed != 0 {
                        let spd = u16::from(ch.porta_speed);
                        if ch.period < ch.target_period {
                            ch.period = ch.period.saturating_add(spd).min(ch.target_period);
                        } else if ch.period > ch.target_period {
                            ch.period = ch.period.saturating_sub(spd).max(ch.target_period);
                        }
                        ch.voice.step_fp15 = compute_pitch_step(ch.period, self.scale);
                    }
                    if ch.effect == 0x5 {
                        apply_volume_slide(ch, ch.param);
                    }
                }
                0x4 | 0x6 => {
                    let speed = ch.vibrato_param >> 4;
                    let depth = u16::from(ch.vibrato_param & 0x0F);
                    let idx = usize::from(ch.vibrato_pos & 31);
                    let delta = (u16::from(SINE_TABLE[idx]) * depth) >> 7;
                    let eff_period = if ch.vibrato_pos & 32 != 0 {
                        ch.period.saturating_sub(delta).max(28)
                    } else {
                        ch.period.saturating_add(delta).min(1712)
                    };
                    ch.voice.step_fp15 = compute_pitch_step(eff_period, self.scale);
                    ch.vibrato_pos = ch.vibrato_pos.wrapping_add(speed) & 63;
                    if ch.effect == 0x6 {
                        apply_volume_slide(ch, ch.param);
                    }
                }
                0x7 => {
                    let speed = ch.tremolo_param >> 4;
                    let depth = u16::from(ch.tremolo_param & 0x0F);
                    let idx = usize::from(ch.tremolo_pos & 31);
                    let delta = ((u16::from(SINE_TABLE[idx]) * depth) >> 6) as u8;
                    ch.voice.volume = if ch.tremolo_pos & 32 != 0 {
                        ch.base_volume.saturating_sub(delta)
                    } else {
                        ch.base_volume.saturating_add(delta).min(64)
                    };
                    ch.tremolo_pos = ch.tremolo_pos.wrapping_add(speed) & 63;
                }
                0xA => apply_volume_slide(ch, ch.param),
                0xE => match ch.param >> 4 {
                    0x9 => {
                        let interval = ch.param & 0x0F;
                        if interval != 0 && self.tick % interval == 0 {
                            ch.voice.pos_fp15 = 0;
                            ch.voice.loop_count = ch.sample_loop_count;
                            ch.voice.active = true;
                        }
                    }
                    0xC if self.tick == (ch.param & 0x0F) => {
                        ch.base_volume = 0;
                        ch.voice.volume = 0;
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }
}

fn apply_volume_slide(ch: &mut ChannelState, param: u8) {
    let up = param >> 4;
    let down = param & 0x0F;
    if up != 0 {
        ch.base_volume = ch.base_volume.saturating_add(up).min(64);
    } else if down != 0 {
        ch.base_volume = ch.base_volume.saturating_sub(down);
    }
    ch.voice.volume = ch.base_volume;
}
