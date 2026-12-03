//! 16-bit PCM WAV encoder and `SoundFont` 2.04 (`.sf2`) builder (requires `alloc`).

use alloc::vec::Vec;

use crate::parse::{Error, Result, Sample, SampleKind, TorusAudio};
use crate::{NATIVE_MUSIC_RATE_HZ, NATIVE_SFX_RATE_HZ, ROOT_KEY};

/// Maximum total decoded 16-bit PCM bytes allowed in a single export (32 MiB).
pub const MAX_TOTAL_PCM_BYTES: usize = 32 * 1024 * 1024;

/// Maximum accepted WAV sample rate in Hz (`192,000 Hz`).
pub const MAX_WAV_SAMPLE_RATE_HZ: u32 = 192_000;

/// Maximum byte length of the `INAM` `SoundFont` bank name (per SF2 2.04 specification).
pub const SF2_MAX_INAM_BYTES: usize = 255;

const WAV_HEADER_BYTES: usize = 44;
const WAV_RIFF_OVERHEAD: u32 = 36;
const SF2_SAMPLE_PAD: u32 = 46;
const SF2_SAMPLE_PAD_BYTES: [u8; 92] = [0u8; 92];
const SF2_GEN_INSTRUMENT: u16 = 41;
const SF2_GEN_SAMPLE_ID: u16 = 53;
const SF2_GEN_SAMPLE_MODES: u16 = 54;

/// Encodes a Torus signed 8-bit PCM [`Sample`] as a 16-bit signed mono PCM RIFF WAVE file.
///
/// A `sample_rate` of `0` falls back to [`NATIVE_MUSIC_RATE_HZ`] (`8,312 Hz`) for music
/// samples and [`NATIVE_SFX_RATE_HZ`] (`7,412 Hz`) for SFX samples.
///
/// # Errors
/// - [`Error::InvalidSampleRate`] if `sample_rate > MAX_WAV_SAMPLE_RATE_HZ`.
/// - [`Error::AllocationLimitExceeded`] if expanded 16-bit PCM exceeds [`MAX_TOTAL_PCM_BYTES`].
/// - [`Error::SizeOverflow`] if RIFF chunk sizes overflow 32-bit bounds.
pub fn export_wav(sample: &Sample<'_>, sample_rate: u32) -> Result<Vec<u8>> {
    let rate = if sample_rate == 0 {
        match sample.header.kind {
            SampleKind::Music => NATIVE_MUSIC_RATE_HZ,
            SampleKind::Sfx => NATIVE_SFX_RATE_HZ,
        }
    } else {
        sample_rate
    };
    if rate > MAX_WAV_SAMPLE_RATE_HZ {
        return Err(Error::InvalidSampleRate(rate));
    }

    let data_bytes = sample.pcm.len().checked_mul(2).ok_or(Error::SizeOverflow)?;
    if data_bytes > MAX_TOTAL_PCM_BYTES {
        return Err(Error::AllocationLimitExceeded {
            requested: data_bytes,
            limit: MAX_TOTAL_PCM_BYTES,
        });
    }
    let data_bytes_u32 = u32::try_from(data_bytes).map_err(|_| Error::SizeOverflow)?;
    let riff_size = WAV_RIFF_OVERHEAD
        .checked_add(data_bytes_u32)
        .ok_or(Error::SizeOverflow)?;
    let byte_rate = rate.checked_mul(2).ok_or(Error::SizeOverflow)?;
    let total_len = WAV_HEADER_BYTES
        .checked_add(data_bytes)
        .ok_or(Error::SizeOverflow)?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());

    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes_u32.to_le_bytes());
    for &b in sample.pcm {
        let s16 = i16::from(b as i8) << 8;
        out.extend_from_slice(&s16.to_le_bytes());
    }
    Ok(out)
}

/// Encodes a [`Sample`] as a 16-bit mono WAV at its native Amiga/GBA sample rate.
///
/// # Errors
/// Propagates any error from [`export_wav`].
pub fn export_wav_native(sample: &Sample<'_>) -> Result<Vec<u8>> {
    export_wav(sample, 0)
}

/// Encodes interleaved stereo 16-bit PCM (`left`, `right`) as a RIFF WAVE file.
///
/// # Errors
/// - [`Error::InvalidSampleRate`] if `sample_rate == 0` or `> MAX_WAV_SAMPLE_RATE_HZ`.
/// - [`Error::AllocationLimitExceeded`] if payload exceeds [`MAX_TOTAL_PCM_BYTES`].
/// - [`Error::SizeOverflow`] if RIFF chunk sizes overflow 32-bit bounds.
pub fn export_wav_stereo_i16(left: &[i16], right: &[i16], sample_rate: u32) -> Result<Vec<u8>> {
    if sample_rate == 0 || sample_rate > MAX_WAV_SAMPLE_RATE_HZ {
        return Err(Error::InvalidSampleRate(sample_rate));
    }
    let frames = left.len().min(right.len());
    let data_bytes = frames.checked_mul(4).ok_or(Error::SizeOverflow)?;
    if data_bytes > MAX_TOTAL_PCM_BYTES {
        return Err(Error::AllocationLimitExceeded {
            requested: data_bytes,
            limit: MAX_TOTAL_PCM_BYTES,
        });
    }
    let data_bytes_u32 = u32::try_from(data_bytes).map_err(|_| Error::SizeOverflow)?;
    let riff_size = WAV_RIFF_OVERHEAD
        .checked_add(data_bytes_u32)
        .ok_or(Error::SizeOverflow)?;
    let byte_rate = sample_rate.checked_mul(4).ok_or(Error::SizeOverflow)?;
    let total_len = WAV_HEADER_BYTES
        .checked_add(data_bytes)
        .ok_or(Error::SizeOverflow)?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());

    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes_u32.to_le_bytes());
    for i in 0..frames {
        out.extend_from_slice(&left[i].to_le_bytes());
        out.extend_from_slice(&right[i].to_le_bytes());
    }
    Ok(out)
}

struct UniqueSample<'a> {
    pcm_offset: usize,
    pcm: &'a [u8],
    start: u32,
    end: u32,
}

struct ShdrEntry {
    bank_idx: u16,
    prog_idx: u16,
    start: u32,
    end: u32,
    loop_start: u32,
    loop_end: u32,
    sample_rate: u32,
    pitch_correction: i8,
    looped: bool,
    is_sfx: bool,
    ordinal: usize,
}

/// Maps a ProTracker 4-bit signed finetune nibble (`0..=7` -> `0..=+7`, `8..=15` -> `-8..=-1`,
/// in 1/8 semitone = 12.5-cent steps) to SF2 2.04 `chPitchCorrection` cents (`-100..=+88`).
const fn finetune_to_cents(finetune: u8) -> i8 {
    let ft = finetune & 0x0F;
    let signed: i16 = if ft >= 8 {
        (ft as i16) - 16
    } else {
        ft as i16
    };
    let rounded = if signed >= 0 {
        (signed * 25 + 1) / 2
    } else {
        (signed * 25 - 1) / 2
    };
    if rounded < -100 {
        -100
    } else if rounded > 100 {
        100
    } else {
        rounded as i8
    }
}

/// Compiles all non-empty music and SFX samples in `audio` into a `SoundFont` 2.04 (`.sf2`) bank.
///
/// - Bank `0+`: Music instrument samples (`NATIVE_MUSIC_RATE_HZ`, `ROOT_KEY = 60`), spanning
///   additional banks if more than 128 music samples are present.
/// - Bank `max(1, ceil(music_count / 128))+`: SFX samples (`NATIVE_SFX_RATE_HZ`, `ROOT_KEY = 60`),
///   guaranteed never to collide with music `(wBank, wPreset)` pairs.
/// - Deduplicates aliased PCM slices by `(pcm_offset, len)` and caps total expanded 16-bit PCM
///   at [`MAX_TOTAL_PCM_BYTES`] (`32 MiB`).
///
/// # Errors
/// - [`Error::EmptyBank`] if `audio` contains no non-empty samples.
/// - [`Error::AllocationLimitExceeded`] if expanded PCM exceeds [`MAX_TOTAL_PCM_BYTES`].
/// - [`Error::TableLimitExceeded`] if sample/generator tables exceed 16-bit SF2 bounds.
/// - [`Error::SizeOverflow`] if RIFF chunk sizes overflow 32-bit bounds.
pub fn build_sf2<'a>(audio: &TorusAudio<'a>, bank_name: &str) -> Result<Vec<u8>> {
    let mut unique: Vec<UniqueSample<'a>> = Vec::new();
    let mut entries: Vec<ShdrEntry> = Vec::new();
    let mut cursor_samples: u32 = 0;
    let mut total_pcm_bytes: usize = 0;

    let mut music_prog: u16 = 0;
    let mut sfx_prog: u16 = 0;

    let mut push_sample = |sample: Sample<'a>, is_sfx: bool, ordinal: usize| -> Result<()> {
            if sample.pcm.is_empty() {
                return Ok(());
            }
            let (start, end) = if let Some(u) = unique
                .iter()
                .find(|u| u.pcm_offset == sample.header.pcm_offset && u.pcm.len() == sample.pcm.len())
            {
                (u.start, u.end)
            } else {
                let add_bytes = sample
                    .pcm
                    .len()
                    .checked_mul(2)
                    .and_then(|b| b.checked_add(SF2_SAMPLE_PAD_BYTES.len()))
                    .ok_or(Error::SizeOverflow)?;
                total_pcm_bytes = total_pcm_bytes
                    .checked_add(add_bytes)
                    .ok_or(Error::SizeOverflow)?;
                if total_pcm_bytes > MAX_TOTAL_PCM_BYTES {
                    return Err(Error::AllocationLimitExceeded {
                        requested: total_pcm_bytes,
                        limit: MAX_TOTAL_PCM_BYTES,
                    });
                }
                let len_u32 = u32::try_from(sample.pcm.len()).map_err(|_| Error::SizeOverflow)?;
                let s = cursor_samples;
                let e = s.checked_add(len_u32).ok_or(Error::SizeOverflow)?;
                cursor_samples = e
                    .checked_add(SF2_SAMPLE_PAD)
                    .ok_or(Error::SizeOverflow)?;
                unique.push(UniqueSample {
                    pcm_offset: sample.header.pcm_offset,
                    pcm: sample.pcm,
                    start: s,
                    end: e,
                });
                (s, e)
            };

            let looped = sample.header.is_looped();
            let (loop_start, loop_end) = if looped {
                let ls = start
                    .checked_add(sample.header.loop_start)
                    .unwrap_or(start)
                    .min(end);
                let le = start
                    .checked_add(sample.header.loop_end())
                    .unwrap_or(end)
                    .min(end);
                if le > ls {
                    (ls, le)
                } else {
                    (start, end)
                }
            } else {
                (start, end)
            };

            let (bank_idx, prog_idx, rate) = if is_sfx {
                let sfx_base_bank = music_prog.div_ceil(128).max(1);
                let b = sfx_base_bank
                    .checked_add(sfx_prog / 128)
                    .ok_or(Error::TableLimitExceeded)?;
                let p = sfx_prog % 128;
                sfx_prog = sfx_prog.checked_add(1).ok_or(Error::TableLimitExceeded)?;
                (b, p, NATIVE_SFX_RATE_HZ)
            } else {
                let b = music_prog / 128;
                let p = music_prog % 128;
                music_prog = music_prog.checked_add(1).ok_or(Error::TableLimitExceeded)?;
                (b, p, NATIVE_MUSIC_RATE_HZ)
            };

            entries.push(ShdrEntry {
                bank_idx,
                prog_idx,
                start,
                end,
                loop_start,
                loop_end,
                sample_rate: rate,
                pitch_correction: finetune_to_cents(sample.header.finetune),
                looped,
                is_sfx,
                ordinal,
            });
            Ok(())
        };

    for (i, s) in audio.music_samples().enumerate() {
        push_sample(s, false, i)?;
    }
    for (i, s) in audio.sfx_samples().enumerate() {
        push_sample(s, true, i)?;
    }

    if entries.is_empty() {
        return Err(Error::EmptyBank);
    }

    let n = entries.len();
    if n > usize::from(u16::MAX) / 2 {
        return Err(Error::TableLimitExceeded);
    }

    // INFO chunk
    let mut info_body = Vec::new();
    write_subchunk(&mut info_body, b"ifil", &[2, 0, 4, 0])?;
    write_zstr_subchunk(&mut info_body, b"isng", b"EMU8000")?;
    let trimmed_name = if bank_name.is_empty() {
        "Torus GBA Bank"
    } else {
        bank_name
    };
    let name_bytes = &trimmed_name.as_bytes()[..trimmed_name.len().min(SF2_MAX_INAM_BYTES)];
    write_zstr_subchunk(&mut info_body, b"INAM", name_bytes)?;

    // sdta chunk
    let smpl_bytes = (cursor_samples as usize)
        .checked_mul(2)
        .ok_or(Error::SizeOverflow)?;
    let smpl_bytes_u32 = u32::try_from(smpl_bytes).map_err(|_| Error::SizeOverflow)?;
    let sdta_list_size = 4u32
        .checked_add(8)
        .and_then(|v| v.checked_add(smpl_bytes_u32))
        .ok_or(Error::SizeOverflow)?;

    // pdta subchunks
    let mut phdr = Vec::with_capacity((n + 1) * 38);
    let mut pbag = Vec::with_capacity((n + 1) * 4);
    let mut pmod = Vec::with_capacity(10);
    let mut pgen = Vec::with_capacity((n + 1) * 4);
    let mut inst = Vec::with_capacity((n + 1) * 22);
    let mut ibag = Vec::with_capacity((n + 1) * 4);
    let mut imod = Vec::with_capacity(10);
    let mut igen = Vec::with_capacity((n * 2 + 1) * 4);
    let mut shdr = Vec::with_capacity((n + 1) * 46);

    let mut igen_idx: u16 = 0;

    for (idx, e) in entries.iter().enumerate() {
        let idx_u16 = u16::try_from(idx).map_err(|_| Error::TableLimitExceeded)?;
        let mut label = [0u8; 20];
        format_sample_label(&mut label, e.is_sfx, e.ordinal);

        // phdr (38 bytes)
        phdr.extend_from_slice(&label);
        phdr.extend_from_slice(&e.prog_idx.to_le_bytes());
        phdr.extend_from_slice(&e.bank_idx.to_le_bytes());
        phdr.extend_from_slice(&idx_u16.to_le_bytes());
        phdr.extend_from_slice(&0u32.to_le_bytes());
        phdr.extend_from_slice(&0u32.to_le_bytes());
        phdr.extend_from_slice(&0u32.to_le_bytes());

        // pbag (4 bytes)
        pbag.extend_from_slice(&idx_u16.to_le_bytes());
        pbag.extend_from_slice(&0u16.to_le_bytes());

        // pgen (4 bytes): instrument -> idx
        pgen.extend_from_slice(&SF2_GEN_INSTRUMENT.to_le_bytes());
        pgen.extend_from_slice(&idx_u16.to_le_bytes());

        // inst (22 bytes)
        inst.extend_from_slice(&label);
        inst.extend_from_slice(&idx_u16.to_le_bytes());

        // ibag (4 bytes)
        ibag.extend_from_slice(&igen_idx.to_le_bytes());
        ibag.extend_from_slice(&0u16.to_le_bytes());

        if e.looped {
            igen.extend_from_slice(&SF2_GEN_SAMPLE_MODES.to_le_bytes());
            igen.extend_from_slice(&1u16.to_le_bytes());
            igen_idx = igen_idx.checked_add(1).ok_or(Error::TableLimitExceeded)?;
        }
        igen.extend_from_slice(&SF2_GEN_SAMPLE_ID.to_le_bytes());
        igen.extend_from_slice(&idx_u16.to_le_bytes());
        igen_idx = igen_idx.checked_add(1).ok_or(Error::TableLimitExceeded)?;

        // shdr (46 bytes)
        shdr.extend_from_slice(&label);
        shdr.extend_from_slice(&e.start.to_le_bytes());
        shdr.extend_from_slice(&e.end.to_le_bytes());
        shdr.extend_from_slice(&e.loop_start.to_le_bytes());
        shdr.extend_from_slice(&e.loop_end.to_le_bytes());
        shdr.extend_from_slice(&e.sample_rate.to_le_bytes());
        shdr.push(ROOT_KEY);
        shdr.push(e.pitch_correction as u8); // chPitchCorrection (cents)
        shdr.extend_from_slice(&0u16.to_le_bytes());
        shdr.extend_from_slice(&1u16.to_le_bytes()); // monoSample
    }

    // Terminal records (EOP / EOI / EOS)
    let n_u16 = u16::try_from(n).map_err(|_| Error::TableLimitExceeded)?;
    write_terminal_name(&mut phdr, b"EOP");
    phdr.extend_from_slice(&0u16.to_le_bytes());
    phdr.extend_from_slice(&0u16.to_le_bytes());
    phdr.extend_from_slice(&n_u16.to_le_bytes());
    phdr.extend_from_slice(&[0u8; 12]);

    pbag.extend_from_slice(&n_u16.to_le_bytes());
    pbag.extend_from_slice(&0u16.to_le_bytes());
    pmod.extend_from_slice(&[0u8; 10]);
    pgen.extend_from_slice(&[0u8; 4]);

    write_terminal_name(&mut inst, b"EOI");
    inst.extend_from_slice(&n_u16.to_le_bytes());

    ibag.extend_from_slice(&igen_idx.to_le_bytes());
    ibag.extend_from_slice(&0u16.to_le_bytes());
    imod.extend_from_slice(&[0u8; 10]);
    igen.extend_from_slice(&[0u8; 4]);

    write_terminal_name(&mut shdr, b"EOS");
    shdr.extend_from_slice(&[0u8; 26]);

    let mut pdta_body = Vec::new();
    write_subchunk(&mut pdta_body, b"phdr", &phdr)?;
    write_subchunk(&mut pdta_body, b"pbag", &pbag)?;
    write_subchunk(&mut pdta_body, b"pmod", &pmod)?;
    write_subchunk(&mut pdta_body, b"pgen", &pgen)?;
    write_subchunk(&mut pdta_body, b"inst", &inst)?;
    write_subchunk(&mut pdta_body, b"ibag", &ibag)?;
    write_subchunk(&mut pdta_body, b"imod", &imod)?;
    write_subchunk(&mut pdta_body, b"igen", &igen)?;
    write_subchunk(&mut pdta_body, b"shdr", &shdr)?;

    let info_list_size = u32::try_from(4 + info_body.len()).map_err(|_| Error::SizeOverflow)?;
    let pdta_list_size = u32::try_from(4 + pdta_body.len()).map_err(|_| Error::SizeOverflow)?;
    let riff_size = 4u32
        .checked_add(8)
        .and_then(|v| v.checked_add(info_list_size))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(sdta_list_size))
        .and_then(|v| v.checked_add(8))
        .and_then(|v| v.checked_add(pdta_list_size))
        .ok_or(Error::SizeOverflow)?;

    let total_cap = (riff_size as usize)
        .checked_add(8)
        .ok_or(Error::SizeOverflow)?;
    let mut out = Vec::with_capacity(total_cap);

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"sfbk");

    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&info_list_size.to_le_bytes());
    out.extend_from_slice(b"INFO");
    out.extend_from_slice(&info_body);

    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&sdta_list_size.to_le_bytes());
    out.extend_from_slice(b"sdta");
    out.extend_from_slice(b"smpl");
    out.extend_from_slice(&smpl_bytes_u32.to_le_bytes());
    for u in &unique {
        for &b in u.pcm {
            let s16 = i16::from(b as i8) << 8;
            out.extend_from_slice(&s16.to_le_bytes());
        }
        out.extend_from_slice(&SF2_SAMPLE_PAD_BYTES);
    }

    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&pdta_list_size.to_le_bytes());
    out.extend_from_slice(b"pdta");
    out.extend_from_slice(&pdta_body);

    Ok(out)
}

fn write_subchunk(dst: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) -> Result<()> {
    let len = u32::try_from(data.len()).map_err(|_| Error::SizeOverflow)?;
    dst.extend_from_slice(tag);
    dst.extend_from_slice(&len.to_le_bytes());
    dst.extend_from_slice(data);
    Ok(())
}

fn write_zstr_subchunk(dst: &mut Vec<u8>, tag: &[u8; 4], text: &[u8]) -> Result<()> {
    let raw_len = text.len().checked_add(1).ok_or(Error::SizeOverflow)?;
    let padded_len = if raw_len % 2 == 1 {
        raw_len.checked_add(1).ok_or(Error::SizeOverflow)?
    } else {
        raw_len
    };
    let len = u32::try_from(padded_len).map_err(|_| Error::SizeOverflow)?;
    dst.extend_from_slice(tag);
    dst.extend_from_slice(&len.to_le_bytes());
    dst.extend_from_slice(text);
    dst.push(0);
    if padded_len > raw_len {
        dst.push(0);
    }
    Ok(())
}

fn write_terminal_name(dst: &mut Vec<u8>, label: &[u8]) {
    let mut buf = [0u8; 20];
    let n = label.len().min(20);
    buf[..n].copy_from_slice(&label[..n]);
    dst.extend_from_slice(&buf);
}

fn format_sample_label(dst: &mut [u8; 20], is_sfx: bool, ordinal: usize) {
    let prefix: &[u8] = if is_sfx { b"SFX_" } else { b"MUS_" };
    dst[..prefix.len()].copy_from_slice(prefix);
    let mut pos = prefix.len();
    let mut digits = [0u8; 10];
    let mut dlen = 0usize;
    let mut v = ordinal;
    if v == 0 {
        digits[0] = b'0';
        dlen = 1;
    } else {
        while v > 0 && dlen < digits.len() {
            digits[dlen] = b'0' + (v % 10) as u8;
            v /= 10;
            dlen += 1;
        }
    }
    for i in (0..dlen).rev() {
        if pos < 19 {
            dst[pos] = digits[i];
            pos += 1;
        }
    }
}
