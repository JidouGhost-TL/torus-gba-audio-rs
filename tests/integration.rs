//! Integration tests for `torus-gba-audio` covering detection, parsing, synthesis,
//! ProTracker sequencing, WAV16/SF2 export, and malformed-input resilience.

use std::collections::HashSet;

use torus_gba_audio::{
    build_sf2, compute_pitch_step, compute_voice_gain, detect, detect_details, export_wav,
    export_wav_native, export_wav_stereo_i16, finalize_sample_dma8, note_to_period, parse,
    period_to_playback_hz, AccuracySynth, Cell, Error, Revision, Sample, SampleHeader, SampleKind,
    SongPlayer, StudioSynth, TorusVoice, FP15_ONE, HARDWARE_RATE_HIGH_HZ, HARDWARE_RATE_LOW_HZ,
    MUSC_MAGIC, SCALE_HIGH, SCALE_LOW, TIMER_TABLE_BYTES,
};

fn build_synthetic_musc_rom(rev0: bool) -> Vec<u8> {
    let mut rom = vec![0u8; 64 * 1024];
    let musc_off = 0x1000usize;
    rom[musc_off..musc_off + 4].copy_from_slice(&MUSC_MAGIC);

    // Optional Rev2 timer table before MUSC
    if !rev0 {
        rom[0x0400..0x0408].copy_from_slice(&TIMER_TABLE_BYTES);
    }

    // Two 64-byte signed PCM samples right after the 16-byte MUSC header
    let pcm0_off = musc_off + 16;
    let pcm1_off = pcm0_off + 64;
    for i in 0..64 {
        let v = (((i as i32 % 16) - 8) * 12) as i8;
        rom[pcm0_off + i] = v as u8;
        rom[pcm1_off + i] = (v / 2) as u8;
    }

    // Music sample table (2 samples)
    let mus_tbl = musc_off + 0x200;
    rom[mus_tbl..mus_tbl + 4].copy_from_slice(&2u32.to_le_bytes());
    for (idx, (pcm_off, loop_len_h, flags)) in [(pcm0_off, 32u16, 0u8), (pcm1_off, 0u16, 1u8)]
        .into_iter()
        .enumerate()
    {
        let doff = mus_tbl + 4 + idx * 12;
        let rel = (pcm_off as i32) - (doff as i32);
        let w0 = if rev0 {
            rel
        } else {
            (rel << 8) | i32::from(flags)
        };
        rom[doff..doff + 4].copy_from_slice(&w0.to_le_bytes());
        rom[doff + 4..doff + 6].copy_from_slice(&32u16.to_le_bytes()); // 64 bytes
        rom[doff + 6] = 0; // finetune
        rom[doff + 7] = 64; // volume
        rom[doff + 8..doff + 10].copy_from_slice(&0u16.to_le_bytes());
        rom[doff + 10..doff + 12].copy_from_slice(&loop_len_h.to_le_bytes());
    }

    // SFX sample table (1 sample pointing to pcm1_off)
    let sfx_tbl = musc_off + 0x300;
    rom[sfx_tbl..sfx_tbl + 4].copy_from_slice(&1u32.to_le_bytes());
    {
        let doff = sfx_tbl + 4;
        let rel = (pcm1_off as i32) - (doff as i32);
        let w0 = if rev0 { rel } else { (rel << 8) | 1 };
        rom[doff..doff + 4].copy_from_slice(&w0.to_le_bytes());
        rom[doff + 4..doff + 6].copy_from_slice(&32u16.to_le_bytes());
        rom[doff + 6] = 0;
        rom[doff + 7] = 64;
        rom[doff + 8..doff + 10].copy_from_slice(&0u16.to_le_bytes());
        rom[doff + 10..doff + 12].copy_from_slice(&0u16.to_le_bytes());
    }

    // Song table (1 song, 1 order, 4 channels, 1 pattern of 64 rows)
    let song_tbl = musc_off + 0x400;
    rom[song_tbl..song_tbl + 4].copy_from_slice(&1u32.to_le_bytes());
    let song_rel = 8u32;
    rom[song_tbl + 4..song_tbl + 8].copy_from_slice(&song_rel.to_le_bytes());

    let song_off = song_tbl + song_rel as usize;
    rom[song_off + 4] = 1; // num_orders
    rom[song_off + 5] = 1; // num_patterns
    let pat_rel = if rev0 {
        rom[song_off + 6..song_off + 8].copy_from_slice(&8u16.to_le_bytes());
        8usize
    } else {
        rom[song_off + 6] = 4; // num_channels
        rom[song_off + 7] = 0;
        rom[song_off + 8..song_off + 10].copy_from_slice(&10u16.to_le_bytes());
        10usize
    };

    // Row 0: ch0 plays sample 1, note 25 (C-2 in Rev1/2) or note 13 (C-2 in Rev0), effect F06
    // Row 0: ch1 plays sample 2, note 29 (E-2 in Rev1/2) or note 17 (E-2 in Rev0), effect C30
    let pat_off = song_off + pat_rel;
    let note0 = if rev0 { 13 } else { 25 };
    let note1 = if rev0 { 17 } else { 29 };
    rom[pat_off..pat_off + 4].copy_from_slice(&[0xF0, 1, note0, 0x06]);
    rom[pat_off + 4..pat_off + 8].copy_from_slice(&[0xC0, 2, note1, 0x30]);

    // Write MUSC header table offsets
    rom[musc_off + 4..musc_off + 8].copy_from_slice(&((song_tbl - musc_off) as u32).to_le_bytes());
    rom[musc_off + 8..musc_off + 12].copy_from_slice(&((mus_tbl - musc_off) as u32).to_le_bytes());
    rom[musc_off + 12..musc_off + 16].copy_from_slice(&((sfx_tbl - musc_off) as u32).to_le_bytes());

    rom
}

#[test]
fn detect_and_parse_rev2_synthetic() {
    let rom = build_synthetic_musc_rom(false);
    assert!(detect(&rom));
    let det = detect_details(&rom).expect("should detect Rev2");
    assert_eq!(det.revision, Revision::Rev2);
    assert_eq!(det.song_count, 1);
    assert_eq!(det.music_sample_count, 2);
    assert_eq!(det.sfx_sample_count, 1);

    let audio = parse(&rom).expect("should parse Rev2");
    assert_eq!(audio.song_count(), 1);
    assert_eq!(audio.music_sample_count(), 2);
    assert_eq!(audio.sfx_sample_count(), 1);

    let s0 = audio.music_sample(0).expect("sample 0");
    assert_eq!(s0.pcm.len(), 64);
    assert!(s0.header.is_looped());
    assert_eq!(s0.header.loop_count, 0);

    let x0 = audio.sfx_sample(0).expect("sfx 0");
    assert_eq!(x0.pcm.len(), 64);
    assert_eq!(x0.header.loop_count, 1);
    assert_eq!(x0.header.kind, SampleKind::Sfx);

    let song = audio.song(0).expect("song 0");
    let pat = song.pattern_at_order(0).expect("pattern 0");
    assert_eq!(
        pat.cell(0, 0),
        Some(Cell {
            effect: 0xF,
            sample: 1,
            note: 25,
            param: 6,
        })
    );
}

#[test]
fn detect_and_parse_rev0_synthetic() {
    let rom = build_synthetic_musc_rom(true);
    assert!(detect(&rom));
    let det = detect_details(&rom).expect("should detect Rev0");
    assert_eq!(det.revision, Revision::Rev0);

    let audio = parse(&rom).expect("should parse Rev0");
    let song = audio.song(0).expect("song 0");
    assert_eq!(song.num_channels, 4);
    assert_eq!(note_to_period(13, 0, Revision::Rev0), 428);
    assert_eq!(note_to_period(25, 0, Revision::Rev2), 428);
}

#[test]
fn accuracy_and_studio_song_render_non_silent() {
    let rom = build_synthetic_musc_rom(false);
    let audio = parse(&rom).expect("parse");
    let song = audio.song(0).expect("song 0");

    // AccuracySynth render (4 ticks = 1024 stereo frames)
    let acc = AccuracySynth::new(HARDWARE_RATE_LOW_HZ, SCALE_LOW);
    let mut player_acc = SongPlayer::new(&song, SCALE_LOW);
    let mut left_i16 = vec![0i16; 1024];
    let mut right_i16 = vec![0i16; 1024];
    let rendered = acc.render_song_ticks_i16(&audio, &mut player_acc, &mut left_i16, &mut right_i16);
    assert_eq!(rendered, 1024);
    assert!(left_i16.iter().any(|&s| s != 0), "left channel should be non-silent");
    assert!(right_i16.iter().any(|&s| s != 0), "right channel should be non-silent");

    let wav_stereo = export_wav_stereo_i16(&left_i16, &right_i16, HARDWARE_RATE_LOW_HZ)
        .expect("stereo WAV export");
    assert_eq!(&wav_stereo[0..4], b"RIFF");
    assert_eq!(&wav_stereo[8..12], b"WAVE");
    assert_eq!(wav_stereo.len(), 44 + 1024 * 4);

    // StudioSynth 48 kHz f32 render
    let studio = StudioSynth::new(48_000);
    let mut player_st = SongPlayer::new(&song, SCALE_LOW);
    let mut left_f32 = vec![0.0f32; 4096];
    let mut right_f32 = vec![0.0f32; 4096];
    studio.render_song_f32(&audio, &mut player_st, &mut left_f32, &mut right_f32);
    assert!(left_f32.iter().all(|s| s.is_finite()));
    assert!(right_f32.iter().all(|s| s.is_finite()));
    assert!(left_f32.iter().any(|&s| s != 0.0));
    assert!(right_f32.iter().any(|&s| s != 0.0));
}

#[test]
fn wav_and_sf2_export_roundtrip() {
    let rom = build_synthetic_musc_rom(false);
    let audio = parse(&rom).expect("parse");
    let s0 = audio.music_sample(0).expect("sample 0");

    let wav = export_wav_native(&s0).expect("native wav");
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    assert_eq!(wav.len(), 44 + s0.pcm.len() * 2);

    assert_eq!(
        export_wav(&s0, 300_000),
        Err(Error::InvalidSampleRate(300_000))
    );

    let sf2 = build_sf2(&audio, "Test Torus Bank").expect("sf2 build");
    assert_eq!(&sf2[0..4], b"RIFF");
    assert_eq!(&sf2[8..12], b"sfbk");
    assert!(sf2.len() > 256);
}

#[test]
fn untrusted_and_malformed_inputs_never_panic() {
    assert!(!detect(&[]));
    assert!(!detect(&[0u8; 31]));
    assert!(!detect(b"MUSC\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"));
    assert_eq!(parse(&[0u8; 64]).unwrap_err(), Error::NotDetected);

    // Crafted allocation-bomb header with huge counts
    let mut bad = vec![0u8; 1024];
    bad[0..4].copy_from_slice(&MUSC_MAGIC);
    bad[4..8].copy_from_slice(&16u32.to_le_bytes());
    bad[8..12].copy_from_slice(&32u32.to_le_bytes());
    bad[12..16].copy_from_slice(&48u32.to_le_bytes());
    bad[16..20].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    assert!(!detect(&bad));
    assert_eq!(parse(&bad).unwrap_err(), Error::NotDetected);
}

#[test]
fn dsp_math_invariants() {
    assert_eq!(compute_pitch_step(428, SCALE_LOW), (139u32 << 16) / 428);
    assert_eq!(compute_pitch_step(0, SCALE_LOW), 0);
    assert_eq!(compute_voice_gain(64, 64, 4), 8192);
    assert_eq!(finalize_sample_dma8(-200), -128 * 256);
    assert_eq!(finalize_sample_dma8(200), 127 * 256);
    let hz = period_to_playback_hz(428, SCALE_LOW, HARDWARE_RATE_LOW_HZ);
    assert!((hz - 8312.0).abs() < 5.0);

    // Voice loop-count finite stop test
    let pcm = [32u8; 16];
    let samp = Sample {
        header: SampleHeader {
            pcm_offset: 0,
            length: 16,
            loop_start: 0,
            loop_length: 16,
            finetune: 0,
            volume: 64,
            loop_count: 1,
            kind: SampleKind::Sfx,
        },
        rom_offset: 0,
        pcm: &pcm,
    };
    let synth = AccuracySynth::default();
    let mut voice = TorusVoice::trigger(&samp, 428, 64, 0, SCALE_LOW);
    let mut l = [0i16; 256];
    let mut r = [0i16; 256];
    synth.render_voice_stereo_i16(&samp, &mut voice, 4, &mut l, &mut r);
    assert!(!voice.active, "loop_count=1 voice must stop after one pass");
}

#[test]
fn compute_voice_gain_overflow_and_truncation_guards() {
    assert_eq!(compute_voice_gain(64, 64, 1), i16::MAX);
    assert_eq!(compute_voice_gain(64, 64, 0), i16::MAX);
    assert_eq!(compute_voice_gain(64, 64, 256), 128);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(compute_voice_gain(64, 64, 1usize << 32), 128);
}

#[test]
fn studio_synth_huge_pos_and_nan_sanitization() {
    let pcm = [40u8; 16];
    let samp = Sample {
        header: SampleHeader {
            pcm_offset: 0,
            length: 16,
            loop_start: 4,
            loop_length: 8,
            finetune: 0,
            volume: 64,
            loop_count: 0,
            kind: SampleKind::Music,
        },
        rom_offset: 0,
        pcm: &pcm,
    };
    let studio = StudioSynth::new(48_000);
    let mut pos = 1e20_f64;
    let mut left = [f32::NAN; 16];
    let mut right = [f32::INFINITY; 16];
    studio.render_voice_f32(&samp, &mut pos, 8_000.0, 64, 0.0, &mut left, &mut right);
    assert!((4.0..13.0).contains(&pos));
    assert!(left.iter().all(|s| s.is_finite()));
    assert!(right.iter().all(|s| s.is_finite()));
    assert!(left.iter().any(|&s| s != 0.0));

    // Non-finite or negative pos must return safely without panicking.
    for bad_pos in [f64::NAN, f64::INFINITY, -1.0] {
        let mut p = bad_pos;
        let mut l = [0.0f32; 8];
        let mut r = [0.0f32; 8];
        studio.render_voice_f32(&samp, &mut p, 8_000.0, 64, 0.0, &mut l, &mut r);
    }
}

#[test]
fn accuracy_synth_no_u32_fp15_wraparound_on_max_length_samples() {
    let synth = AccuracySynth::default();

    // 1. Max valid 16-bit halfword length: 131_070 bytes at high pitch near end of sample.
    let pcm_max = vec![64u8; 131_070];
    let samp_max = Sample {
        header: SampleHeader {
            pcm_offset: 0,
            length: 131_070,
            loop_start: 0,
            loop_length: 0,
            finetune: 0,
            volume: 64,
            loop_count: 1,
            kind: SampleKind::Sfx,
        },
        rom_offset: 0,
        pcm: &pcm_max,
    };
    let mut voice = TorusVoice {
        pos_fp15: 131_068u32 << 15,
        step_fp15: 4 * FP15_ONE, // high pitch that would wrap u32 on 131_068 + 4 = 131_072
        volume: 64,
        loop_count: 1,
        channel: 0,
        active: true,
    };
    let mut l = [0i8; 16];
    let mut r = [0i8; 16];
    synth.mix_voice_dma8(&samp_max, &mut voice, 4, &mut l, &mut r);
    assert!(!voice.active, "voice must stop at end instead of wrapping u32");
    assert_ne!(l[0], 0);
    assert_eq!(l[1], 0, "no frames should be mixed after reaching sample end");

    // 2. Manually constructed >= 131_072 byte sample must not overflow end_fp to 0.
    let pcm_big = vec![48u8; 131_072];
    let samp_big = Sample {
        header: SampleHeader {
            pcm_offset: 0,
            length: 131_072,
            loop_start: 0,
            loop_length: 0,
            finetune: 0,
            volume: 64,
            loop_count: 1,
            kind: SampleKind::Sfx,
        },
        rom_offset: 0,
        pcm: &pcm_big,
    };
    let mut voice_big = TorusVoice::trigger(&samp_big, 428, 64, 0, SCALE_LOW);
    let mut l2 = [0i8; 32];
    let mut r2 = [0i8; 32];
    synth.mix_voice_dma8(&samp_big, &mut voice_big, 4, &mut l2, &mut r2);
    assert!(voice_big.active);
    assert!(l2.iter().any(|&s| s != 0));
}

#[test]
fn loop_bounds_clamping_and_wrap_in_both_synths() {
    // Sentinel 127 outside loop [2..6), zeros inside loop [2..6).
    let mut pcm = [127u8; 16];
    pcm[2..6].fill(0);
    let samp = Sample {
        header: SampleHeader {
            pcm_offset: 0,
            length: 16,
            loop_start: 2,
            loop_length: 4,
            finetune: 0,
            volume: 64,
            loop_count: 0,
            kind: SampleKind::Music,
        },
        rom_offset: 0,
        pcm: &pcm,
    };

    // StudioSynth: at pos = 5.5, idx1 must wrap to loop_start (2), NOT read pcm[6] (127).
    let studio = StudioSynth::new(48_000);
    let mut pos = 5.5_f64;
    let mut lf = [0.0f32; 8];
    let mut rf = [0.0f32; 8];
    studio.render_voice_f32(&samp, &mut pos, 48_000.0, 64, 0.0, &mut lf, &mut rf);
    assert!(
        lf.iter().all(|&s| s == 0.0),
        "StudioSynth must wrap idx1 to loop_start instead of reading pcm[loop_end]"
    );

    // AccuracySynth: step_fp15 > loop_len_fp must stay inside [2..6) and never die or read 127.
    let acc = AccuracySynth::default();
    let mut voice = TorusVoice {
        pos_fp15: 2 << 15,
        step_fp15: 10 << 15, // > loop_len (4)
        volume: 64,
        loop_count: 0,
        channel: 0,
        active: true,
    };
    let mut l8 = [0i8; 32];
    let mut r8 = [0i8; 32];
    acc.mix_voice_dma8(&samp, &mut voice, 4, &mut l8, &mut r8);
    assert!(voice.active, "infinite looped voice must stay active");
    assert!(
        l8.iter().all(|&s| s == 0),
        "AccuracySynth must wrap modulo loop_len and never read past loop_end"
    );
}

fn find_subchunk<'a>(sf2: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    let mut i = 12usize;
    while i + 8 <= sf2.len() {
        let id = &sf2[i..i + 4];
        let size = u32::from_le_bytes(sf2[i + 4..i + 8].try_into().ok()?) as usize;
        if id == b"LIST" {
            // Descend into LIST chunk (skip 4-byte list type)
            let body_end = (i + 8 + size).min(sf2.len());
            let mut j = i + 12;
            while j + 8 <= body_end {
                let sub_id = &sf2[j..j + 4];
                let sub_size = u32::from_le_bytes(sf2[j + 4..j + 8].try_into().ok()?) as usize;
                if sub_id == tag {
                    return sf2.get(j + 8..j + 8 + sub_size);
                }
                j += 8 + sub_size + (sub_size & 1);
            }
        }
        i += 8 + size + (size & 1);
    }
    None
}

#[test]
fn sf2_no_bank_preset_collision_and_finetune_pitch_correction() {
    // Build a synthetic Rev2 ROM with 130 music samples and 2 SFX samples.
    let mus_count = 130usize;
    let sfx_count = 2usize;
    let mut rom = vec![0u8; 64 * 1024];
    let musc_off = 0x1000usize;
    rom[musc_off..musc_off + 4].copy_from_slice(&MUSC_MAGIC);

    let pcm_off = musc_off + 16;
    for i in 0..32 {
        rom[pcm_off + i] = ((i as i8).wrapping_mul(4)) as u8;
    }

    let mus_tbl = musc_off + 0x100;
    rom[mus_tbl..mus_tbl + 4].copy_from_slice(&(mus_count as u32).to_le_bytes());
    let test_finetunes: [u8; 5] = [0, 1, 7, 8, 15];
    for idx in 0..mus_count {
        let doff = mus_tbl + 4 + idx * 12;
        let rel = (pcm_off as i32) - (doff as i32);
        let w0 = rel << 8;
        rom[doff..doff + 4].copy_from_slice(&w0.to_le_bytes());
        rom[doff + 4..doff + 6].copy_from_slice(&16u16.to_le_bytes()); // 32 bytes
        rom[doff + 6] = if idx < test_finetunes.len() {
            test_finetunes[idx]
        } else {
            0
        };
        rom[doff + 7] = 64;
    }

    let sfx_tbl = (mus_tbl + 4 + mus_count * 12 + 3) & !3;
    rom[sfx_tbl..sfx_tbl + 4].copy_from_slice(&(sfx_count as u32).to_le_bytes());
    for idx in 0..sfx_count {
        let doff = sfx_tbl + 4 + idx * 12;
        let rel = (pcm_off as i32) - (doff as i32);
        let w0 = (rel << 8) | 1;
        rom[doff..doff + 4].copy_from_slice(&w0.to_le_bytes());
        rom[doff + 4..doff + 6].copy_from_slice(&16u16.to_le_bytes());
        rom[doff + 6] = 0;
        rom[doff + 7] = 64;
    }

    let song_tbl = (sfx_tbl + 4 + sfx_count * 12 + 3) & !3;
    rom[song_tbl..song_tbl + 4].copy_from_slice(&0u32.to_le_bytes());

    rom[musc_off + 4..musc_off + 8].copy_from_slice(&((song_tbl - musc_off) as u32).to_le_bytes());
    rom[musc_off + 8..musc_off + 12].copy_from_slice(&((mus_tbl - musc_off) as u32).to_le_bytes());
    rom[musc_off + 12..musc_off + 16].copy_from_slice(&((sfx_tbl - musc_off) as u32).to_le_bytes());

    let audio = parse(&rom).expect("parse 130+2 bank");
    let sf2 = build_sf2(&audio, "Bank Collision Test").expect("build sf2");

    let phdr = find_subchunk(&sf2, b"phdr").expect("phdr chunk");
    let preset_count = phdr.len() / 38 - 1; // exclude EOP
    assert_eq!(preset_count, 132);
    let mut seen = HashSet::new();
    let mut sfx_banks = Vec::new();
    for i in 0..preset_count {
        let rec = &phdr[i * 38..(i + 1) * 38];
        let prog = u16::from_le_bytes([rec[20], rec[21]]);
        let bank = u16::from_le_bytes([rec[22], rec[23]]);
        assert!(
            seen.insert((bank, prog)),
            "duplicate SF2 (wBank={bank}, wPreset={prog})"
        );
        if &rec[0..4] == b"SFX_" {
            sfx_banks.push((bank, prog));
        }
    }
    assert_eq!(sfx_banks, vec![(2, 0), (2, 1)]);

    // Verify shdr chPitchCorrection for finetunes [0, 1, 7, 8, 15] -> [0, +13, +88, -100, -13].
    let shdr = find_subchunk(&sf2, b"shdr").expect("shdr chunk");
    let expected_cents: [i8; 5] = [0, 13, 88, -100, -13];
    for (idx, &exp) in expected_cents.iter().enumerate() {
        let rec = &shdr[idx * 46..(idx + 1) * 46];
        let pitch_corr = rec[41] as i8;
        assert_eq!(
            pitch_corr, exp,
            "shdr[{idx}] chPitchCorrection mismatch for finetune {}",
            test_finetunes[idx]
        );
    }
}

fn build_custom_pattern_rom(num_channels: u8, cells: &[(usize, usize, [u8; 4])], loop_count: u8) -> Vec<u8> {
    let mut rom = vec![0u8; 64 * 1024];
    let musc_off = 0x1000usize;
    rom[musc_off..musc_off + 4].copy_from_slice(&MUSC_MAGIC);
    rom[0x0400..0x0408].copy_from_slice(&TIMER_TABLE_BYTES);

    let pcm_off = musc_off + 16;
    for i in 0..64 {
        rom[pcm_off + i] = (((i as i32 % 16) - 8) * 12) as i8 as u8;
    }

    let mus_tbl = musc_off + 0x200;
    rom[mus_tbl..mus_tbl + 4].copy_from_slice(&1u32.to_le_bytes());
    let doff = mus_tbl + 4;
    let rel = (pcm_off as i32) - (doff as i32);
    let w0 = (rel << 8) | i32::from(loop_count);
    rom[doff..doff + 4].copy_from_slice(&w0.to_le_bytes());
    rom[doff + 4..doff + 6].copy_from_slice(&32u16.to_le_bytes()); // 64 bytes
    rom[doff + 6] = 0;
    rom[doff + 7] = 64;
    rom[doff + 8..doff + 10].copy_from_slice(&0u16.to_le_bytes());
    rom[doff + 10..doff + 12].copy_from_slice(&32u16.to_le_bytes()); // looped 64 bytes

    let sfx_tbl = musc_off + 0x300;
    rom[sfx_tbl..sfx_tbl + 4].copy_from_slice(&0u32.to_le_bytes());

    let song_tbl = musc_off + 0x400;
    rom[song_tbl..song_tbl + 4].copy_from_slice(&1u32.to_le_bytes());
    rom[song_tbl + 4..song_tbl + 8].copy_from_slice(&8u32.to_le_bytes());

    let song_off = song_tbl + 8;
    rom[song_off + 4] = 1; // num_orders
    rom[song_off + 5] = 1; // num_patterns
    rom[song_off + 6] = num_channels;
    rom[song_off + 7] = 0;
    rom[song_off + 8..song_off + 10].copy_from_slice(&10u16.to_le_bytes());

    let pat_off = song_off + 10;
    for &(row, ch, bytes) in cells {
        let off = pat_off + (row * usize::from(num_channels) + ch) * 4;
        rom[off..off + 4].copy_from_slice(&bytes);
    }

    rom[musc_off + 4..musc_off + 8].copy_from_slice(&((song_tbl - musc_off) as u32).to_le_bytes());
    rom[musc_off + 8..musc_off + 12].copy_from_slice(&((mus_tbl - musc_off) as u32).to_le_bytes());
    rom[musc_off + 12..musc_off + 16].copy_from_slice(&((sfx_tbl - musc_off) as u32).to_le_bytes());
    rom
}

#[test]
fn sequencer_restores_arpeggio_vibrato_tremolo_and_e9x_loop_count() {
    // Row 0:
    //   ch0: note 25 (C-2, period 428), sample 1, Arpeggio 047
    //   ch1: note 25, sample 1, Vibrato 448
    //   ch2: note 25, sample 1, Tremolo 748 (with base vol 32 via row 0? Let's set C20 on row 0 ch2 and 748 on row 1, then empty on row 2)
    //   ch3: note 25, sample 1, E92 retrigger (with loop_count = 1 sample)
    let rom = build_custom_pattern_rom(
        4,
        &[
            (0, 0, [0x00, 1, 25, 0x47]), // Arpeggio 047
            (0, 1, [0x40, 1, 25, 0x48]), // Vibrato 448
            (0, 2, [0xC0, 1, 25, 0x20]), // Set volume 32
            (1, 2, [0x70, 0, 0, 0x48]),  // Tremolo 748 on row 1
            (0, 3, [0xE0, 1, 25, 0x92]), // Retrigger every 2 ticks
        ],
        1, // finite loop_count = 1
    );
    let audio = parse(&rom).expect("parse");
    let song = audio.song(0).expect("song");
    let mut player = SongPlayer::new(&song, SCALE_LOW);
    let base_step = compute_pitch_step(428, SCALE_LOW);

    // Step through row 0 (6 ticks: tick 0..5). On tick 5, arpeggio and vibrato have modified step_fp15.
    for _ in 0..6 {
        player.step_tick(&audio);
    }
    assert_eq!(player.row(), 1);
    let arp_step_end_row0 = player.channel_voice_and_sample(&audio, 0).unwrap().0.step_fp15;
    let vib_step_end_row0 = player.channel_voice_and_sample(&audio, 1).unwrap().0.step_fp15;
    assert_ne!(arp_step_end_row0, base_step, "arpeggio should have altered step_fp15");
    assert_ne!(vib_step_end_row0, base_step, "vibrato should have altered step_fp15");

    // E92 retrigger on tick 2 and tick 4 must have preserved loop_count = 1.
    assert_eq!(
        player.channel_voice_and_sample(&audio, 3).unwrap().0.loop_count,
        1,
        "E9x retrigger must restore sample loop_count"
    );

    // Tick 0 of row 1: ch0 and ch1 have empty cells -> must restore base_step!
    player.step_tick(&audio);
    assert_eq!(
        player.channel_voice_and_sample(&audio, 0).unwrap().0.step_fp15,
        base_step,
        "arpeggio end must restore base step_fp15"
    );
    assert_eq!(
        player.channel_voice_and_sample(&audio, 1).unwrap().0.step_fp15,
        base_step,
        "vibrato end must restore base step_fp15"
    );

    // Finish row 1 (ticks 1..5): ch2 runs Tremolo 748, altering voice.volume away from 32.
    for _ in 0..5 {
        player.step_tick(&audio);
    }
    assert_eq!(player.row(), 2);
    let trem_vol_end_row1 = player.channel_voice_and_sample(&audio, 2).unwrap().0.volume;
    assert_ne!(trem_vol_end_row1, 32, "tremolo should have altered volume");

    // Tick 0 of row 2: ch2 has empty cell -> must restore base volume (32)!
    player.step_tick(&audio);
    assert_eq!(
        player.channel_voice_and_sample(&audio, 2).unwrap().0.volume,
        32,
        "tremolo end must restore base volume"
    );
}

#[test]
fn studio_song_render_tracks_loop_count_mode1_rate_and_quiet_multichannel() {
    // 16-channel song with quiet volume = 1 and loop_count = 1 sample.
    let rom = build_custom_pattern_rom(
        16,
        &[(0, 0, [0xC0, 1, 25, 0x01])], // volume = 1 on 16-channel song
        1,                              // loop_count = 1
    );
    let audio = parse(&rom).expect("parse");
    let song = audio.song(0).expect("song");

    let studio = StudioSynth::new(48_000);

    // Mode 0 vs Mode 1 hardware rate check
    let mut player_m0 = SongPlayer::new(&song, SCALE_LOW);
    let mut player_m1 = SongPlayer::new(&song, SCALE_HIGH);
    assert_eq!(player_m0.hardware_rate_hz(), HARDWARE_RATE_LOW_HZ);
    assert_eq!(player_m1.hardware_rate_hz(), HARDWARE_RATE_HIGH_HZ);

    let mut l0 = vec![0.0f32; 48_000 / 2];
    let mut r0 = vec![0.0f32; 48_000 / 2];
    studio.render_song_f32(&audio, &mut player_m0, &mut l0, &mut r0);

    let mut l1 = vec![0.0f32; 48_000 / 2];
    let mut r1 = vec![0.0f32; 48_000 / 2];
    studio.render_song_f32(&audio, &mut player_m1, &mut l1, &mut r1);

    // Quiet volume = 1 on 16 channels must NOT truncate to silence!
    assert!(
        l0.iter().any(|&s| s != 0.0),
        "quiet 16-channel volume=1 must remain audible in StudioSynth"
    );

    // Finite loop_count=1 sample (64 bytes @ ~8.3 kHz = ~7.7 ms) must stop well within 0.5 s!
    assert!(
        player_m0.channel_voice_and_sample(&audio, 0).is_none(),
        "StudioSynth::render_song_f32 must decrement loop_count and deactivate voice"
    );

    // Mode 1 advances more rows than Mode 0 over the same 0.5s buffer.
    assert!(
        player_m1.row() > player_m0.row(),
        "Mode 1 (59.69 Hz) should advance further than Mode 0 (50.0 Hz): m1={} vs m0={}",
        player_m1.row(),
        player_m0.row()
    );
}

#[test]
fn detect_rejects_table_overlap_and_bounds_adversarial_musc_flood() {
    // 1. Rev0 bank where (w0 >> 8) would land inside the sample descriptor table must NOT be
    //    misclassified as Rev1.
    let rom_rev0 = build_synthetic_musc_rom(true);
    let det = detect_details(&rom_rev0).expect("should detect Rev0");
    assert_eq!(det.revision, Revision::Rev0);

    // 2. Adversarial buffer flooded with "MUSC" candidates must terminate quickly and return None.
    let mut flood = vec![0u8; 256 * 1024];
    for chunk in flood.chunks_exact_mut(4) {
        chunk.copy_from_slice(&MUSC_MAGIC);
    }
    assert!(!detect(&flood));
}
