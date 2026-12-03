//! Integration tests for `torus-gba-audio` covering detection, parsing, synthesis,
//! ProTracker sequencing, WAV16/SF2 export, and malformed-input resilience.

use torus_gba_audio::{
    build_sf2, compute_pitch_step, compute_voice_gain, detect, detect_details, export_wav,
    export_wav_native, export_wav_stereo_i16, finalize_sample_dma8, note_to_period, parse,
    period_to_playback_hz, AccuracySynth, Cell, Error, Revision, Sample, SampleHeader, SampleKind,
    SongPlayer, StudioSynth, TorusVoice, HARDWARE_RATE_LOW_HZ, MUSC_MAGIC, SCALE_LOW,
    TIMER_TABLE_BYTES,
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
