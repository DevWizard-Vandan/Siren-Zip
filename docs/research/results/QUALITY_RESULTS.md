# Quality results for the 13-second test clip

## Resolution and sparse-correction checkpoint — October 2, 2026

Matched 1080p H.264, HEVC and AV1 controls score 39.1351, 41.6023 and 43.2864
dB global native RGB PSNR. A 2,272,043-byte sparse AV1 correction archive scores
42.2505 dB, below full-budget 540p AV1 at 42.2906 dB. Its corrections improve
its own lower-budget base by 0.0628 dB but do not justify their byte allocation
against that control. Audio is identical. CPU decoder throughput averages
65.33 fps, but p95 is 52.52 ms, excludes presentation/audio/native enlargement,
and uses OpenCV's default 20-thread setting. This does not establish steady
60-fps playback or low-end feasibility. See
[full evidence and limitations](RESOLUTION_AND_SPARSE_RESULTS.md).

## Matched-size results added October 2, 2026

At a complete ceiling of 2,272,045 bytes, matched H.264, HEVC and AV1 controls
score 40.8251, 41.6247 and 42.2906 dB global native RGB PSNR, versus the current
hybrid's 40.6356 dB. All controls include identical audio and fit within 0.25%
below the ceiling. This comparison does not establish an advantage for the
neural layer. Re-selecting the gate by native pixel error produces a separate
2,272,041-byte file with 40.6741 dB native PSNR. See the
[complete protocol, per-frame findings and reproduction](MATCHED_SIZE_RESULTS.md).

## Hybrid MVP added October 1, 2026

`shangchi_13s_hybrid_mvp.neura` is 2,272,045 bytes (27.81% of source).
It combines a 960×540 H.264 base with 25,842 bytes of trained RGB correction
weights and a 42-byte frame gate. All 332 decoded frames were checked:
**41.61 dB global / 42.07 dB mean frame RGB PSNR at 960×540**, and
**40.64 dB global / 40.90 dB mean when enlarged and compared at native 4K**.
The neural layer contributes only 0.25 dB at 540p and 0.06 dB at native size.
The embedded audio decodes identically to the source. See
[the MVP report](../../architecture/HYBRID_MVP.md) for audio hash representation, full timings,
reproduction commands and remaining limitations. This is a hybrid integration
experiment, not evidence of a compression advantage over a modern codec at
matched total bytes or of source-equivalent 4K reconstruction.

## Test and budget

- Source: `13 secs test video.mkv`, 8,170,505 bytes, 3840×2160 AV1, 332 frames at 23.976 fps.
- Strict 30% size ceiling: 2,451,151 bytes.
- All video scores below compare decoded RGB frames at 960×540 against the same 960×540 source frames. The evaluator is `scripts/evaluate_neura_quality.py`. Higher PSNR means lower pixel error, but it does not fully describe perceived quality.
- The source Opus audio was copied into the `.neura` files without lossy re-encoding. Decoding the new file's audio and the source to 48 kHz stereo PCM produced the same SHA-256: `d8974e9f30a00708fe1de5df6d610baecf176ddd3aaa5f0362371744a46e8324`.

| Output | Bytes | Source size | Mean frame PSNR | Global PSNR | Worst frame PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original `shangchi_13s_compressed.neura` after playback timing fix | 1,260,061 | 15.42% | 29.84 dB | 29.41 dB | 23.28 dB |
| New `shangchi_13s_quality_v2.neura`, two larger NeRV chunks | 2,311,208 | 28.29% | 31.18 dB | 30.70 dB | 27.13 dB |
| Losslessly packed `shangchi_13s_quality_v2_packed.neura` | 1,970,849 | 24.12% | 31.18 dB | 30.70 dB | 27.13 dB |
| Adaptive frame-code `shangchi_13s_adaptive_packed.neura` | 2,007,437 | 24.57% | 32.07 dB | 31.71 dB | 29.03 dB |
| Conventional H.264 reference `runs/codec_reference_under30_optimized.mkv` | 2,422,511 | 29.65% | 42.33 dB | 41.82 dB | 38.14 dB |

The conventional file is a comparison baseline. It is not a neural representation. Its source audio was copied directly.

The adaptive neural file was also checked across all 332 frames at the source's full 3840×2160 dimensions: **31.86 dB mean frame PSNR, 31.52 dB global PSNR, and 28.89 dB worst-frame PSNR**. This native-resolution output is an upscale of a 960×540 learned frame and remains visibly degraded. The earlier quality-v2 file scored 31.00 dB mean frame PSNR, 30.54 dB global PSNR, and 27.04 dB worst-frame PSNR at native resolution.

To separate resolution loss from model error, `scripts/measure_resolution_ceiling.py` downsampled each source frame and enlarged it back to 3840×2160 with bilinear interpolation, matching the player's final enlargement, without any neural coding. Across all 332 frames, the 960×540 path scored **46.95 dB global PSNR**; the 1920×1080 path scored **51.88 dB**. The adaptive neural file's 31.52 dB global score is far below the 960×540 resize-only result. At present, inadequate reconstruction by the learned model is the main measured bottleneck, even though genuine 4K detail also remains a future requirement.

`scripts/measure_quantization_gap.py` then compared the trained floating-point checkpoints with their stored INT8 weights on the same 960×540 source frames. The scores were **31.79 dB before** and **31.78 dB after** quantization. INT8 weight rounding is therefore a negligible part of this example's quality loss; changing the model and its learned representation should take priority over refining the current quantizer.

Version 3 of the NEU2 container compresses quantized neural chunk bytes with Zstandard without changing any decoded neural or audio data. The packed quality-v2 file saved 340,359 bytes, and its decoded test frames and audio payload matched the unpacked version. The adaptive model adds a learned code for each training frame; its packed file is 36,588 bytes larger than packed quality-v2 and improves the 960×540 mean frame PSNR by 0.89 dB. The adaptive file's decoded audio has the same PCM SHA-256 as the source.

## What was fixed

NeRV training uses `frame_index / (num_frames - 1)` as its time coordinate. Playback previously used elapsed time divided by the entire chunk duration. With high-frequency temporal encoding, even this small mismatch produced visibly incorrect intermediate images. Playback now selects the nearest trained frame and uses its exact training coordinate. Multi-chunk boundary selection also advances to the correct next chunk.

The player now renders at the loaded frame rate, avoids costly keyframe seeks for small forward jumps, applies normal video effects at displayed size, and downsamples the split-view source with a suitable filter. These changes should reduce playback lag, though desktop playback frame rate has not been measured after the change.

An offscreen player startup loaded the new `.neura` with the source baseline, enabled split mode, and selected a 42 ms frame timer. Nearby-frame decoding was checked against sequential source frames at indices 0, 2, and 5.

`scripts/benchmark_neura_playback.py` measured the current adaptive file's decoder path after warmup, including RGB output but excluding GUI presentation and audio, on an NVIDIA GeForce RTX 4050 Laptop GPU. At 960×540, 30 sequential frames averaged **22.49 ms** each (44.5 frames/s); at 3840×2160, they averaged **138.65 ms** (7.2 frames/s). Ten frames on the CPU at 960×540 averaged **144.47 ms** (6.9 frames/s). These are measurements of the current implementation on one machine, not generalized hardware limits. The 4K output is still upscaled 960×540 content. A 42 ms GUI timer selection does not establish achieved playback rate, and the prototype does not meet a 60 fps target.

## Current limitation

The adaptive neural file is measurably better than the earlier neural files, but the visual comparison still shows missing faces, textures, and motion detail. It does **not** meet the stated goal of source-comparable video quality below 30% of the source size. The current NeRV encoder maps a time value to a complete raster frame and rescales that frame. It is not a trained continuous spatial field over `(x, y, t)`, so enlarging its output cannot recover missing source detail.

The next research step is to test a coordinate-conditioned spatial and temporal representation with a rate-distortion objective and compare it against a conventional codec at the same total size. A codec-plus-neural-residual hybrid could also meet a practical quality target, but it should be labeled as a hybrid rather than a pure neural representation.
