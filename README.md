# torus-gba-audio

**Clean-room `#![no_std]`, zero-dependency parser, software synthesizers, ProTracker-derived sequencer, WAV16 exporter, and SoundFont 2.04 (`.sf2`) builder for the Torus Games GBA Stereo DirectSound audio engine.**

---

## Features

- **Zero External Dependencies**: Pure Rust (`MSRV 1.81`), empty `[dependencies]`, `#![no_std]` compatible (`alloc` optional), and `#![forbid(unsafe_code)]`.
- **Structural `MUSC` Container Detection**: Single-pass 4-byte-aligned scanner validating the `MUSC` header, song/music-sample/SFX-sample tables, relative PCM offsets, and pattern order tables across `Rev0`, `Rev1`, and `Rev2` builds.
- **Dual Synthesis Engines (`#![no_std]`)**:
  - **`AccuracySynth`**: Hardware-faithful stereo `DirectSound` mixer (`12,797 Hz` Mode 0 / `15,280 Hz` Mode 1, 17.15 fixed-point resampling, `(pcm_i8 * gain) >> 13` saturating 8-bit Left/Right FIFO accumulation, `256 / N` headroom table, and loop-count decrement).
  - **`StudioSynth`**: High-fidelity `48,000 Hz` `f32` stereo renderer with linear interpolation, smooth stereo imaging, and guaranteed finite non-NaN output.
- **Zero-Allocation Pattern Decoder & Sequencer**: `PatternView`, `PatternRowIter`, and `SongPlayer` supporting 4–16 channels, 64-row patterns, and ProTracker effects (`0`–`F`).
- **Hardened WAV16 & SoundFont 2.04 Export (`alloc`)**: Mono & stereo 16-bit PCM WAV encoders plus a single-allocation SF2 2.04 builder with `(pcm_offset, len)` deduplication, a 32 MiB PCM cap (`MAX_TOTAL_PCM_BYTES`), and checked RIFF arithmetic.

---

## Supported Engine Revisions

| Revision | `SOUNDCNT_H` | Sample Offset | Song Header | Period Table |
|---|---|---|---|---|
| `Revision::Rev0` | `0xBB0E` | Full signed `i32` | 6 bytes (fixed 4 ch) | 4-octave (C-1 = 856) |
| `Revision::Rev1` | `0x880E` | Packed `i32 >> 8` + loop count | 8 bytes (variable ch) | 6-octave (C-0 = 1712), single timer |
| `Revision::Rev2` | `0x880E` | Packed `i32 >> 8` + loop count | 8 bytes (variable ch) | 6-octave (C-0 = 1712), dual-rate timer table |

---

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
