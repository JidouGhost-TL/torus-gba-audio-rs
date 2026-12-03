//! Zero-allocation `#![no_std]` ROM parser for the Torus Games `MUSC` soundbank container.

use core::fmt;

use crate::detect::{detect_details, read_i32_le, read_u16_le, read_u32_le, Detection, Revision};
use crate::seq::PatternView;

/// Maximum GBA ROM image size in bytes (32 MiB).
pub const MAX_GBA_ROM_BYTES: usize = 0x0200_0000;

/// Maximum number of songs accepted in a single `MUSC` container.
pub const MAX_SONGS: usize = 256;

/// Maximum number of music or SFX samples accepted per table in a `MUSC` container.
pub const MAX_SAMPLES: usize = 1024;

/// Convenience result alias for `torus-gba-audio`.
pub type Result<T> = core::result::Result<T, Error>;

/// Errors returned by parsing and export operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// No structurally valid Torus Games `MUSC` soundbank was detected in the input slice.
    NotDetected,
    /// The input slice exceeds the 32 MiB GBA ROM address space.
    InvalidRom,
    /// The soundbank contains no exportable samples.
    EmptyBank,
    /// Total decoded 16-bit PCM bytes would exceed the configured safety limit.
    AllocationLimitExceeded {
        /// Requested PCM byte count.
        requested: usize,
        /// Hard upper limit in bytes.
        limit: usize,
    },
    /// `SoundFont` table entry or generator count exceeds the 16-bit SF2 limit.
    TableLimitExceeded,
    /// RIFF or `SoundFont` container size overflowed 32-bit bounds.
    SizeOverflow,
    /// Requested WAV sample rate is zero or exceeds the supported upper bound (`192,000 Hz`).
    InvalidSampleRate(u32),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotDetected => {
                write!(f, "Torus Games MUSC stereo DirectSound bank not detected")
            }
            Self::InvalidRom => write!(f, "ROM slice exceeds 32 MiB GBA ROM address space"),
            Self::EmptyBank => write!(f, "soundbank contains no exportable samples"),
            Self::AllocationLimitExceeded { requested, limit } => write!(
                f,
                "allocation limit exceeded: requested {requested} bytes (limit {limit})"
            ),
            Self::TableLimitExceeded => write!(f, "SoundFont table entry limit exceeded"),
            Self::SizeOverflow => write!(f, "RIFF or SoundFont size overflow"),
            Self::InvalidSampleRate(rate) => write!(f, "invalid WAV sample rate: {rate} Hz"),
        }
    }
}

impl core::error::Error for Error {}

/// Distinguishes music instrument samples from sound effect (SFX) samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleKind {
    /// Sample from the music sample table (played by tracker songs).
    Music,
    /// Sample from the SFX sample table (triggered directly at default period `480`).
    Sfx,
}

/// Decoded 12-byte Torus Games sample descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SampleHeader {
    /// Absolute byte offset of the signed 8-bit PCM payload within the ROM slice.
    pub pcm_offset: usize,
    /// Sample length in bytes (`raw_halfwords * 2`).
    pub length: u32,
    /// Loop start offset in bytes (`raw_halfwords * 2`).
    pub loop_start: u32,
    /// Loop length in bytes (`raw_halfwords * 2`; looped when `> 2`).
    pub loop_length: u32,
    /// ProTracker finetune index (`0..=15`, signed 4-bit where `8..=15` represent `-8..=-1`).
    pub finetune: u8,
    /// Default channel volume (`0..=64`).
    pub volume: u8,
    /// Loop count (`0` = infinite loop when `loop_length > 2`; `1` = play once; `N > 1` = N loops).
    pub loop_count: u8,
    /// Whether this sample originates from the music or SFX sample table.
    pub kind: SampleKind,
}

impl SampleHeader {
    /// Returns `true` if the sample has a valid hardware loop region (`loop_length > 2`).
    #[must_use]
    pub const fn is_looped(&self) -> bool {
        self.loop_length > 2
    }

    /// Returns the exclusive loop end offset in bytes, clamped to `length`.
    #[must_use]
    pub const fn loop_end(&self) -> u32 {
        let end = self.loop_start.saturating_add(self.loop_length);
        if end > self.length {
            self.length
        } else {
            end
        }
    }
}

/// A parsed signed 8-bit PCM sample borrowing its payload directly from the ROM slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sample<'a> {
    /// Decoded sample descriptor fields.
    pub header: SampleHeader,
    /// Byte offset of the 12-byte descriptor within the ROM slice.
    pub rom_offset: usize,
    /// Signed 8-bit PCM sample data (`i8` stored as raw `u8` bytes).
    pub pcm: &'a [u8],
}

/// A parsed tracker song borrowing its order table and pattern data from the ROM slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Song<'a> {
    /// Zero-based song index in the `MUSC` song table.
    pub index: usize,
    /// Byte offset of the song header within the ROM slice.
    pub rom_offset: usize,
    /// Engine revision of the owning soundbank (`Rev0` uses 6-byte header, `Rev1`/`Rev2` 8-byte).
    pub revision: Revision,
    /// Number of entries in the song order table.
    pub num_orders: u8,
    /// Number of distinct patterns stored in the song.
    pub num_patterns: u8,
    /// Number of music channels mixed per row (`4` for `Rev0`, `1..=16` for `Rev1`/`Rev2`).
    pub num_channels: u8,
    /// Raw little-endian `u16` order table bytes (`num_orders * 2` bytes).
    pub orders_raw: &'a [u8],
    /// Slice starting at `rom_offset` through the end of the ROM, used to resolve pattern offsets.
    pub song_data: &'a [u8],
}

impl<'a> Song<'a> {
    /// Returns the pattern byte offset (relative to `rom_offset`) for `order_index`.
    #[must_use]
    pub fn order_offset(&self, order_index: usize) -> Option<usize> {
        if order_index >= usize::from(self.num_orders) {
            return None;
        }
        read_u16_le(self.orders_raw, order_index * 2).map(usize::from)
    }

    /// Returns a zero-copy [`PatternView`] for the pattern referenced by `order_index`.
    #[must_use]
    pub fn pattern_at_order(&self, order_index: usize) -> Option<PatternView<'a>> {
        let rel = self.order_offset(order_index)?;
        let ch = usize::from(self.num_channels);
        let pat_bytes = 64usize.checked_mul(ch)?.checked_mul(4)?;
        let end = rel.checked_add(pat_bytes)?;
        let bytes = self.song_data.get(rel..end)?;
        Some(PatternView::new(bytes, self.num_channels))
    }
}

/// Zero-allocation parsed view of a Torus Games `MUSC` soundbank inside a GBA ROM.
#[derive(Debug, Clone, Copy)]
pub struct TorusAudio<'a> {
    rom: &'a [u8],
    detection: Detection,
}

impl<'a> TorusAudio<'a> {
    /// Returns the underlying [`Detection`] metadata.
    #[must_use]
    pub const fn detection(&self) -> Detection {
        self.detection
    }

    /// Returns the detected engine [`Revision`].
    #[must_use]
    pub const fn revision(&self) -> Revision {
        self.detection.revision
    }

    /// Returns the number of songs in the soundbank.
    #[must_use]
    pub const fn song_count(&self) -> usize {
        self.detection.song_count as usize
    }

    /// Returns the number of music samples in the soundbank.
    #[must_use]
    pub const fn music_sample_count(&self) -> usize {
        self.detection.music_sample_count as usize
    }

    /// Returns the number of SFX samples in the soundbank.
    #[must_use]
    pub const fn sfx_sample_count(&self) -> usize {
        self.detection.sfx_sample_count as usize
    }

    /// Returns the `index`-th tracker [`Song`], or `None` if out of bounds.
    #[must_use]
    pub fn song(&self, index: usize) -> Option<Song<'a>> {
        if index >= self.song_count() {
            return None;
        }
        let ptr_off = self.detection.song_table_offset.checked_add(4)?.checked_add(index * 4)?;
        let rel = usize::try_from(read_u32_le(self.rom, ptr_off)?).ok()?;
        let song_off = self.detection.song_table_offset.checked_add(rel)?;
        let num_orders = *self.rom.get(song_off.checked_add(4)?)?;
        let num_patterns = *self.rom.get(song_off.checked_add(5)?)?;
        let (order_off, num_channels) = match self.detection.revision {
            Revision::Rev0 => (6usize, 4u8),
            Revision::Rev1 | Revision::Rev2 => (8usize, *self.rom.get(song_off.checked_add(6)?)?),
        };
        let orders_start = song_off.checked_add(order_off)?;
        let orders_end = orders_start.checked_add(usize::from(num_orders) * 2)?;
        let orders_raw = self.rom.get(orders_start..orders_end)?;
        let song_data = self.rom.get(song_off..)?;
        Some(Song {
            index,
            rom_offset: song_off,
            revision: self.detection.revision,
            num_orders,
            num_patterns,
            num_channels,
            orders_raw,
            song_data,
        })
    }

    /// Returns an iterator over all songs in the soundbank.
    pub fn songs(&self) -> impl Iterator<Item = Song<'a>> + '_ {
        (0..self.song_count()).filter_map(move |i| self.song(i))
    }

    /// Returns the `index`-th music [`Sample`], or `None` if out of bounds.
    #[must_use]
    pub fn music_sample(&self, index: usize) -> Option<Sample<'a>> {
        if index >= self.music_sample_count() {
            return None;
        }
        self.read_sample(
            self.detection.music_sample_table_offset,
            index,
            SampleKind::Music,
        )
    }

    /// Returns an iterator over all music samples in the soundbank.
    pub fn music_samples(&self) -> impl Iterator<Item = Sample<'a>> + '_ {
        (0..self.music_sample_count()).filter_map(move |i| self.music_sample(i))
    }

    /// Returns the `index`-th SFX [`Sample`], or `None` if out of bounds.
    #[must_use]
    pub fn sfx_sample(&self, index: usize) -> Option<Sample<'a>> {
        if index >= self.sfx_sample_count() {
            return None;
        }
        self.read_sample(
            self.detection.sfx_sample_table_offset,
            index,
            SampleKind::Sfx,
        )
    }

    /// Returns an iterator over all SFX samples in the soundbank.
    pub fn sfx_samples(&self) -> impl Iterator<Item = Sample<'a>> + '_ {
        (0..self.sfx_sample_count()).filter_map(move |i| self.sfx_sample(i))
    }

    fn read_sample(&self, table_offset: usize, index: usize, kind: SampleKind) -> Option<Sample<'a>> {
        let desc_off = table_offset.checked_add(4)?.checked_add(index.checked_mul(12)?)?;
        let w0 = read_i32_le(self.rom, desc_off)?;
        let len_half = read_u16_le(self.rom, desc_off + 4)?;
        let finetune = *self.rom.get(desc_off + 6)?;
        let volume = *self.rom.get(desc_off + 7)?;
        let loop_start_half = read_u16_le(self.rom, desc_off + 8)?;
        let loop_len_half = read_u16_le(self.rom, desc_off + 10)?;

        let byte_len = u32::from(len_half) * 2;
        let loop_start = u32::from(loop_start_half) * 2;
        let loop_length = u32::from(loop_len_half) * 2;

        let (rel, loop_count): (i64, u8) = match self.detection.revision {
            Revision::Rev0 => (i64::from(w0), if kind == SampleKind::Sfx { 1 } else { 0 }),
            Revision::Rev1 | Revision::Rev2 => (i64::from(w0 >> 8), (w0 & 0xFF) as u8),
        };

        let (pcm_offset, pcm) = if byte_len == 0 {
            (desc_off, &self.rom[desc_off..desc_off])
        } else {
            let pcm_off_i64 = i64::try_from(desc_off).ok()?.checked_add(rel)?;
            let pcm_off = usize::try_from(pcm_off_i64).ok()?;
            let end = pcm_off.checked_add(byte_len as usize)?;
            (pcm_off, self.rom.get(pcm_off..end)?)
        };

        Some(Sample {
            header: SampleHeader {
                pcm_offset,
                length: byte_len,
                loop_start,
                loop_length,
                finetune,
                volume,
                loop_count,
                kind,
            },
            rom_offset: desc_off,
            pcm,
        })
    }
}

/// Parses a GBA ROM slice (or standalone `MUSC` soundbank) into a zero-allocation [`TorusAudio`] view.
///
/// # Errors
/// - [`Error::InvalidRom`] if `rom.len() > MAX_GBA_ROM_BYTES`.
/// - [`Error::NotDetected`] if no valid Torus Games `MUSC` soundbank is found.
pub fn parse(rom: &[u8]) -> Result<TorusAudio<'_>> {
    if rom.len() > MAX_GBA_ROM_BYTES {
        return Err(Error::InvalidRom);
    }
    let detection = detect_details(rom).ok_or(Error::NotDetected)?;
    Ok(TorusAudio { rom, detection })
}
