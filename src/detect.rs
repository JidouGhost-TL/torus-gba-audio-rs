//! Clean-room binary detection for the Torus Games GBA Stereo `DirectSound` audio engine.
//!
//! Detection locates a 4-byte-aligned `MUSC` soundbank container and structurally validates
//! its song, music-sample, and SFX-sample tables, relative sample offsets, and order tables
//! before reporting a match.

use crate::parse::{MAX_GBA_ROM_BYTES, MAX_SAMPLES, MAX_SONGS};

/// Four-byte soundbank container magic (`"MUSC"`).
pub const MUSC_MAGIC: [u8; 4] = *b"MUSC";

/// Exact 8-byte dual-rate timer table (`[0xFAE1, 0xEB84, 0xFBB6, 0xEED8]`) present in `Rev2` ROMs.
pub const TIMER_TABLE_BYTES: [u8; 8] = [0xE1, 0xFA, 0x84, 0xEB, 0xB6, 0xFB, 0xD8, 0xEE];

/// Exact 24-byte prefix of the 6-octave Amiga period table (`1712, 1616, ..., 906`).
pub const PERIOD_TABLE_PREFIX: [u8; 24] = [
    0xB0, 0x06, 0x50, 0x06, 0xF4, 0x05, 0xA0, 0x05, 0x4C, 0x05, 0x00, 0x05, 0xB8, 0x04, 0x74, 0x04,
    0x34, 0x04, 0xF8, 0x03, 0xC0, 0x03, 0x8A, 0x03,
];

/// Detected revision of the Torus Games GBA audio engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Revision {
    /// Early 4-channel fixed engine (`SOUNDCNT_H = 0xBB0E`, 4-octave period table starting at
    /// C-1 = 856, full signed 32-bit sample relative offsets, 6-byte song header).
    Rev0,
    /// Variable-channel engine (`SOUNDCNT_H = 0x880E`, 6-octave period table starting at
    /// C-0 = 1712, packed 24-bit relative sample offset + 8-bit loop count, hardcoded single
    /// `0xFAE1`/`0xEB84` timer reloads).
    Rev1,
    /// Variable-channel dual-rate engine (`SOUNDCNT_H = 0x880E`, same `MUSC` container as `Rev1`,
    /// with the 2-entry `0xFAE1/0xEB84` & `0xFBB6/0xEED8` timer table).
    Rev2,
}

/// Detailed detection metadata for a Torus Games `MUSC` soundbank inside a GBA ROM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Detection {
    /// Detected engine revision.
    pub revision: Revision,
    /// Byte offset of the `MUSC` container header within the ROM.
    pub musc_offset: usize,
    /// Byte offset of the song table (`u32 count` followed by `count` relative `u32` offsets).
    pub song_table_offset: usize,
    /// Byte offset of the music sample table (`u32 count` followed by 12-byte descriptors).
    pub music_sample_table_offset: usize,
    /// Byte offset of the SFX sample table (`u32 count` followed by 12-byte descriptors).
    pub sfx_sample_table_offset: usize,
    /// Number of songs declared in the song table.
    pub song_count: u32,
    /// Number of music samples declared in the music sample table.
    pub music_sample_count: u32,
    /// Number of SFX samples declared in the SFX sample table.
    pub sfx_sample_count: u32,
    /// Byte offset of the 8-byte dual-rate timer table, if present in the ROM.
    pub timer_table_offset: Option<usize>,
    /// Byte offset of the 6-octave period table prefix, if present in the ROM.
    pub period_table_offset: Option<usize>,
}

/// Maximum number of `"MUSC"` candidate offsets structurally validated per ROM scan.
const MAX_MUSC_CANDIDATES: usize = 256;

/// Returns `true` if `rom` contains a structurally valid Torus Games `MUSC` soundbank.
#[must_use]
pub fn detect(rom: &[u8]) -> bool {
    detect_details(rom).is_some()
}

/// Scans `rom` for a structurally valid Torus Games `MUSC` soundbank and returns its metadata.
#[must_use]
pub fn detect_details(rom: &[u8]) -> Option<Detection> {
    if rom.len() < 32 || rom.len() > MAX_GBA_ROM_BYTES {
        return None;
    }

    let max_pos = rom.len() - 16;
    let mut candidates = 0usize;
    for (idx, chunk) in rom.chunks_exact(4).enumerate() {
        let pos = idx * 4;
        if pos > max_pos {
            break;
        }
        if chunk == MUSC_MAGIC {
            if let Some(det) = validate_musc_at(rom, pos) {
                return Some(det);
            }
            candidates += 1;
            if candidates >= MAX_MUSC_CANDIDATES {
                break;
            }
        }
    }
    None
}

pub(crate) fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let slice = buf.get(off..off.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

pub(crate) fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let slice = buf.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

pub(crate) fn read_i32_le(buf: &[u8], off: usize) -> Option<i32> {
    let slice = buf.get(off..off.checked_add(4)?)?;
    Some(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn find_subslice_aligned(haystack: &[u8], needle: &[u8], align: usize) -> Option<usize> {
    let &first = needle.first()?;
    if haystack.len() < needle.len() || align == 0 {
        return None;
    }
    let mut i = 0usize;
    let limit = haystack.len() - needle.len();
    while i <= limit {
        if haystack[i] == first && haystack[i..i + needle.len()] == *needle {
            return Some(i);
        }
        i += align;
    }
    None
}

fn validate_sample_table(
    rom: &[u8],
    musc_offset: usize,
    table_offset: usize,
    count: u32,
    is_rev0: bool,
) -> Option<usize> {
    let count_usize = usize::try_from(count).ok()?;
    if count_usize > MAX_SAMPLES {
        return None;
    }
    let entries_start = table_offset.checked_add(4)?;
    let entries_bytes = count_usize.checked_mul(12)?;
    let table_end = entries_start.checked_add(entries_bytes)?;
    if table_end > rom.len() {
        return None;
    }

    let mut non_empty_valid = 0usize;
    for i in 0..count_usize {
        let desc_off = entries_start + i * 12;
        let w0 = read_i32_le(rom, desc_off)?;
        let len_half = read_u16_le(rom, desc_off + 4)?;
        let finetune = *rom.get(desc_off + 6)?;
        let volume = *rom.get(desc_off + 7)?;
        let loop_start_half = read_u16_le(rom, desc_off + 8)?;
        let loop_len_half = read_u16_le(rom, desc_off + 10)?;

        let byte_len = usize::from(len_half) * 2;
        if byte_len == 0 {
            continue;
        }
        if finetune > 15 || volume > 64 {
            return None;
        }
        let loop_start = usize::from(loop_start_half) * 2;
        let loop_len = usize::from(loop_len_half) * 2;
        if loop_len > 2 && loop_start.checked_add(loop_len)? > byte_len.saturating_add(4) {
            return None;
        }

        let rel: i64 = if is_rev0 {
            i64::from(w0)
        } else {
            i64::from(w0 >> 8)
        };
        let pcm_off_i64 = i64::try_from(desc_off).ok()?.checked_add(rel)?;
        let pcm_off = usize::try_from(pcm_off_i64).ok()?;
        let pcm_end = pcm_off.checked_add(byte_len)?;
        if pcm_off < musc_offset + 16 || pcm_end > rom.len() {
            return None;
        }
        // Reject PCM payloads overlapping the sample descriptor table itself so Rev0
        // signed 32-bit offsets shifted by >> 8 cannot alias table bytes as Rev1.
        if pcm_off < table_end && table_offset < pcm_end {
            return None;
        }
        non_empty_valid += 1;
    }

    Some(non_empty_valid)
}

fn validate_song_table(
    rom: &[u8],
    song_table_offset: usize,
    song_count: u32,
    is_rev0: bool,
) -> Option<()> {
    let count_usize = usize::try_from(song_count).ok()?;
    if count_usize > MAX_SONGS {
        return None;
    }
    let ptrs_start = song_table_offset.checked_add(4)?;
    let ptrs_bytes = count_usize.checked_mul(4)?;
    if ptrs_start.checked_add(ptrs_bytes)? > rom.len() {
        return None;
    }

    for i in 0..count_usize {
        let rel = usize::try_from(read_u32_le(rom, ptrs_start + i * 4)?).ok()?;
        let song_off = song_table_offset.checked_add(rel)?;
        let num_orders = usize::from(*rom.get(song_off.checked_add(4)?)?);
        let num_patterns = usize::from(*rom.get(song_off.checked_add(5)?)?);
        if num_orders == 0 || num_patterns == 0 {
            return None;
        }
        let (order_table_off, num_channels) = if is_rev0 {
            (6usize, 4usize)
        } else {
            let ch = usize::from(*rom.get(song_off.checked_add(6)?)?);
            if ch == 0 || ch > 16 {
                return None;
            }
            (8usize, ch)
        };
        let expected_first_pat = order_table_off.checked_add(num_orders.checked_mul(2)?)?;
        let first_pat_off = usize::from(read_u16_le(rom, song_off.checked_add(order_table_off)?)?);
        let pattern_bytes = 64usize.checked_mul(num_channels)?.checked_mul(4)?;

        // Every order offset must lie at or after the order table and fit a full 64-row pattern.
        if first_pat_off < expected_first_pat {
            return None;
        }
        let mut saw_first_aligned = false;
        for o in 0..num_orders {
            let ord_off = usize::from(read_u16_le(rom, song_off + order_table_off + o * 2)?);
            if ord_off < expected_first_pat {
                return None;
            }
            if ord_off == expected_first_pat {
                saw_first_aligned = true;
            }
            if song_off.checked_add(ord_off)?.checked_add(pattern_bytes)? > rom.len() {
                return None;
            }
        }
        if !saw_first_aligned && (first_pat_off - expected_first_pat) % pattern_bytes != 0 {
            return None;
        }
    }

    Some(())
}

fn validate_musc_at(rom: &[u8], musc_offset: usize) -> Option<Detection> {
    let song_rel = usize::try_from(read_u32_le(rom, musc_offset + 4)?).ok()?;
    let mus_rel = usize::try_from(read_u32_le(rom, musc_offset + 8)?).ok()?;
    let sfx_rel = usize::try_from(read_u32_le(rom, musc_offset + 12)?).ok()?;

    // All three table offsets must be 4-byte aligned and after the 16-byte header.
    if song_rel < 16 || mus_rel < 16 || sfx_rel < 16 {
        return None;
    }
    if (song_rel & 3) != 0 || (mus_rel & 3) != 0 || (sfx_rel & 3) != 0 {
        return None;
    }

    let song_table_offset = musc_offset.checked_add(song_rel)?;
    let music_sample_table_offset = musc_offset.checked_add(mus_rel)?;
    let sfx_sample_table_offset = musc_offset.checked_add(sfx_rel)?;

    let song_count = read_u32_le(rom, song_table_offset)?;
    let music_sample_count = read_u32_le(rom, music_sample_table_offset)?;
    let sfx_sample_count = read_u32_le(rom, sfx_sample_table_offset)?;

    if usize::try_from(song_count).ok()? > MAX_SONGS
        || usize::try_from(music_sample_count).ok()? > MAX_SAMPLES
        || usize::try_from(sfx_sample_count).ok()? > MAX_SAMPLES
    {
        return None;
    }
    if song_count == 0 && music_sample_count == 0 && sfx_sample_count == 0 {
        return None;
    }

    // Try Rev1/Rev2 variable-channel layout first, then Rev0 fixed 4-channel layout.
    let is_rev0 = if let (Some(m_valid), Some(x_valid), Some(())) = (
        validate_sample_table(rom, musc_offset, music_sample_table_offset, music_sample_count, false),
        validate_sample_table(rom, musc_offset, sfx_sample_table_offset, sfx_sample_count, false),
        validate_song_table(rom, song_table_offset, song_count, false),
    ) {
        if m_valid + x_valid == 0 {
            return None;
        }
        false
    } else if let (Some(m_valid), Some(x_valid), Some(())) = (
        validate_sample_table(rom, musc_offset, music_sample_table_offset, music_sample_count, true),
        validate_sample_table(rom, musc_offset, sfx_sample_table_offset, sfx_sample_count, true),
        validate_song_table(rom, song_table_offset, song_count, true),
    ) {
        if m_valid + x_valid == 0 {
            return None;
        }
        true
    } else {
        return None;
    };

    let timer_table_offset = find_subslice_aligned(rom, &TIMER_TABLE_BYTES, 4);
    let period_table_offset = find_subslice_aligned(rom, &PERIOD_TABLE_PREFIX, 2);

    let revision = if is_rev0 {
        Revision::Rev0
    } else if timer_table_offset.is_some() {
        Revision::Rev2
    } else {
        Revision::Rev1
    };

    Some(Detection {
        revision,
        musc_offset,
        song_table_offset,
        music_sample_table_offset,
        sfx_sample_table_offset,
        song_count,
        music_sample_count,
        sfx_sample_count,
        timer_table_offset,
        period_table_offset,
    })
}
