# `.neura` cold-storage objective and acceptance criteria

## Objective

Investigate whether a self-contained neural video representation can store selected, already-compressed videos in at most **30% of the source file's total bytes** while retaining the source audio and visually indistinguishable video at the source's native resolution and frame rate. A 70% saving is a research target for suitable content, not a guarantee for every video.

This is a perceptual compression objective. A distinct, stronger lossless objective would require identical decoded video samples as well as identical audio samples; the two objectives must not be conflated.

## Acceptance gate for a claimed success

1. **Whole-file size:** Count every byte needed for playback: model weights, grids or latents, audio, metadata, indexes, checksums, and any clip-specific decoder data. The result must be no more than 30% of the already-compressed source file, not of raw frames.
2. **Source geometry and timing:** Decode at the source width, height, frame rate, duration, color characteristics, and audio timing. Resizing a lower-resolution reconstruction to the source dimensions does not count as preserving source detail.
3. **Audio:** Preserve the source's decoded audio samples exactly where the source codec can be copied. Verify sample count, channels, sample rate, and a PCM hash. Test seeking and sync during playback separately.
4. **Video:** Compare the decoded `.neura` output against the decoded source at native resolution over every frame. Report full-sequence and worst-scene metrics, including a perceptual metric such as VMAF, plus side-by-side samples. A metric score alone cannot establish perceptual transparency; conduct blinded source-versus-reconstruction viewing checks on a suitable display.
5. **Cold-storage reliability:** Publish a versioned decoder specification, validate container bounds and checksums, define the color pipeline, and verify deterministic decoding. A clip must remain decodable without an undocumented external model or service.
6. **Fair controls:** Benchmark lossless archival compression of the source and strong conventional video encoders at the same total byte budget. Test several content types, durations, motion levels, and source codecs. State clearly when a candidate fails the quality gate.

When the size and quality constraints cannot both be met, keep the source intact or store an explicitly marked non-qualifying experiment. Do not describe a resized or visibly degraded result as source quality.

## Current measured position

The 13-second AV1 source is 8,170,505 bytes. Lossless Zstandard level 19 produced 8,169,298 bytes (99.99%), and xz level 9 produced 8,170,972 bytes (100.01%). The best current neural file by measured video quality is `shangchi_13s_adaptive_packed.neura` at 2,007,437 bytes (24.57%), with exact decoded audio but visibly degraded video. Across all 332 frames at the source's native 3840×2160 resolution it measured 31.86 dB mean frame PSNR. See [QUALITY_RESULTS.md](../research/results/QUALITY_RESULTS.md) for the comparison. This sample does **not** pass the acceptance gate.

## Research direction

The present NeRV path maps time to a whole frame. A stronger experiment should test content-adaptive spatial and temporal features, hierarchical patch or grid decoding, explicit motion handling, quantization-aware training, and entropy coding optimized jointly with distortion. These are hypotheses to benchmark, not claims of achieved performance. Relevant primary research includes [HiNeRV](https://arxiv.org/abs/2306.09818), [HNeRV](https://arxiv.org/abs/2304.02633), and [NVRC](https://papers.neurips.cc/paper_files/paper/2024/file/eed57814c16645298db3164829e2e45c-Paper-Conference.pdf). For subjective video assessment methods, see [ITU-T P.910](https://www.itu.int/rec/T-REC-P.910).
