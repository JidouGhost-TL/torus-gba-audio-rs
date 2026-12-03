use std::hint::black_box;
use std::time::Instant;

use torus_gba_audio::{
    build_sf2, detect, export_wav_native, parse, AccuracySynth, Sample, SampleHeader, SampleKind,
    StudioSynth, TorusVoice, HARDWARE_RATE_LOW_HZ, MUSC_MAGIC, SCALE_LOW, TIMER_TABLE_BYTES,
};

fn bench_samples<F: FnMut()>(name: &str, frames: usize, iters: usize, mut f: F) {
    for _ in 0..50 {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let ns_per_iter = elapsed.as_nanos() as f64 / iters as f64;
    let msamples_per_sec = ((iters * frames) as f64 / elapsed.as_secs_f64()) / 1_000_000.0;
    println!("{name:<52} {ns_per_iter:10.2} ns/iter ({msamples_per_sec:8.2} MSamples/sec)");
}

fn bench_throughput<F: FnMut()>(name: &str, bytes_per_iter: usize, iters: usize, mut f: F) {
    for _ in 0..5 {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let us_per_iter = elapsed.as_secs_f64() * 1_000_000.0 / iters as f64;
    let mib_per_sec =
        ((iters * bytes_per_iter) as f64 / (1024.0 * 1024.0)) / elapsed.as_secs_f64();
    println!("{name:<52} {us_per_iter:10.2} us/iter ({mib_per_sec:8.2} MiB/s)");
}

fn build_synthetic_16mib_rom() -> Vec<u8> {
    let mut rom = vec![0u8; 16 * 1024 * 1024];
    let musc_off = 15 * 1024 * 1024;
    rom[0x1000..0x1008].copy_from_slice(&TIMER_TABLE_BYTES);
    rom[musc_off..musc_off + 4].copy_from_slice(&MUSC_MAGIC);

    let sample_count = 16usize;
    let sample_len = 2048usize;
    let pcm_base = musc_off + 16;
    for i in 0..sample_count {
        let p = pcm_base + i * sample_len;
        for j in 0..sample_len {
            rom[p + j] = (((j % 32) as i8 - 16) * 7) as u8;
        }
    }

    let mus_tbl = pcm_base + sample_count * sample_len;
    rom[mus_tbl..mus_tbl + 4].copy_from_slice(&(sample_count as u32).to_le_bytes());
    for i in 0..sample_count {
        let doff = mus_tbl + 4 + i * 12;
        let pcm_off = pcm_base + i * sample_len;
        let rel = (pcm_off as i32) - (doff as i32);
        let w0 = rel << 8;
        rom[doff..doff + 4].copy_from_slice(&w0.to_le_bytes());
        rom[doff + 4..doff + 6].copy_from_slice(&((sample_len / 2) as u16).to_le_bytes());
        rom[doff + 6] = 0;
        rom[doff + 7] = 64;
        rom[doff + 8..doff + 10].copy_from_slice(&0u16.to_le_bytes());
        rom[doff + 10..doff + 12].copy_from_slice(&((sample_len / 2) as u16).to_le_bytes());
    }

    let sfx_tbl = (mus_tbl + 4 + sample_count * 12 + 15) & !15;
    rom[sfx_tbl..sfx_tbl + 4].copy_from_slice(&0u32.to_le_bytes());

    let song_tbl = sfx_tbl + 16;
    rom[song_tbl..song_tbl + 4].copy_from_slice(&1u32.to_le_bytes());
    rom[song_tbl + 4..song_tbl + 8].copy_from_slice(&8u32.to_le_bytes());
    let song_off = song_tbl + 8;
    rom[song_off + 4] = 1;
    rom[song_off + 5] = 1;
    rom[song_off + 6] = 4;
    rom[song_off + 8..song_off + 10].copy_from_slice(&10u16.to_le_bytes());

    rom[musc_off + 4..musc_off + 8].copy_from_slice(&((song_tbl - musc_off) as u32).to_le_bytes());
    rom[musc_off + 8..musc_off + 12].copy_from_slice(&((mus_tbl - musc_off) as u32).to_le_bytes());
    rom[musc_off + 12..musc_off + 16].copy_from_slice(&((sfx_tbl - musc_off) as u32).to_le_bytes());
    rom
}

fn main() {
    let rom = build_synthetic_16mib_rom();
    let audio = parse(&rom).expect("synthetic 16 MiB ROM must parse");

    bench_throughput("detect(16 MiB synthetic ROM)", rom.len(), 30, || {
        black_box(detect(black_box(&rom)));
    });

    bench_throughput("parse(16 MiB synthetic ROM)", rom.len(), 30, || {
        black_box(parse(black_box(&rom)).ok());
    });

    let pcm: Vec<u8> = (0..4096).map(|i| (((i % 32) as i8 - 16) * 7) as u8).collect();
    let sample = Sample {
        header: SampleHeader {
            pcm_offset: 0,
            length: pcm.len() as u32,
            loop_start: 0,
            loop_length: pcm.len() as u32,
            finetune: 0,
            volume: 64,
            loop_count: 0,
            kind: SampleKind::Music,
        },
        rom_offset: 0,
        pcm: &pcm,
    };

    let acc = AccuracySynth::new(HARDWARE_RATE_LOW_HZ, SCALE_LOW);
    let mut left_i16 = [0i16; 256];
    let mut right_i16 = [0i16; 256];
    let mut voice = TorusVoice::trigger(&sample, 428, 64, 0, SCALE_LOW);
    bench_samples("AccuracySynth::render_voice_stereo_i16 (256 frames)", 256, 50_000, || {
        acc.render_voice_stereo_i16(
            black_box(&sample),
            black_box(&mut voice),
            4,
            &mut left_i16,
            &mut right_i16,
        );
        black_box((left_i16[0], right_i16[0]));
    });

    let studio = StudioSynth::new(48_000);
    let mut left_f32 = [0.0f32; 256];
    let mut right_f32 = [0.0f32; 256];
    let mut pos = 0.0f64;
    bench_samples("StudioSynth::render_voice_f32 (256 frames @ 48 kHz)", 256, 50_000, || {
        left_f32.fill(0.0);
        right_f32.fill(0.0);
        studio.render_voice_f32(
            black_box(&sample),
            black_box(&mut pos),
            8_312.0,
            64,
            -0.5,
            &mut left_f32,
            &mut right_f32,
        );
        black_box((left_f32[0], right_f32[0]));
    });

    let s0 = audio.music_sample(0).expect("sample 0");
    bench_throughput("export_wav_native (2 KiB sample)", s0.pcm.len(), 2_000, || {
        black_box(export_wav_native(black_box(&s0)).ok());
    });

    bench_throughput("build_sf2 (16 samples)", 16 * 2048, 200, || {
        black_box(build_sf2(black_box(&audio), "Bench Bank").ok());
    });
}
