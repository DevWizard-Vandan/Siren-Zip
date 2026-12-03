# Resolution and selective-correction experiments

October 2, 2026. One 332-frame SDR clip, one complete byte ceiling. This is an
engineering/research checkpoint, not evidence of general codec superiority,
perceptual equivalence, patentability or HDR capability.

## Comparison conditions

Source: `13 secs test video.mkv`, 8,170,505 bytes, 3840×2160, 24000/1001 fps.
Every archive includes identical copied stereo Opus audio. Whole-file ceiling:
**2,272,045 bytes**, or 27.81% of the already-compressed source. H.264/HEVC/AV1
controls fit within 0.25% below that ceiling. Codec presets and all encoding
attempts are retained in their JSON records and logs.

Area downsampling is used for base encoding. Evaluation independently decodes
every source and reconstruction frame with OpenCV, enlarges each reconstruction
with bilinear interpolation to 3840×2160, and calculates global RGB PSNR from
pooled squared error. Working-resolution scores have different references and
must not be compared across resolutions as if they represented native quality.
No native 4K detail is invented by enlargement.

## Actual results

| Method | Working dimensions | Entire bytes | Native global RGB PSNR |
|---|---|---:|---:|
| Neural hybrid, original gate | 960×540 | 2,272,045 | 40.6356 dB |
| Neural hybrid, native gate | 960×540 | 2,272,041 | 40.6741 dB |
| H.264 control | 960×540 | 2,267,578 | 40.8251 dB |
| HEVC control | 960×540 | 2,270,652 | 41.6247 dB |
| AV1 control | 960×540 | 2,267,454 | 42.2906 dB |
| H.264 control | 1920×1080 | 2,268,251 | 39.1351 dB |
| HEVC control | 1920×1080 | 2,267,022 | 41.6023 dB |
| AV1 control | 1920×1080 | 2,267,020 | **43.2864 dB** |
| AV1 + sparse correction | 960×540 | 2,272,043 | 42.2505 dB |

The separate playable 1080p AV1 reference wrapper is **2,267,282 bytes**
(27.7496% of source). Its video/audio bytes are unchanged from the measured
control. It uses the sparse profile with zero corrections and has no neural
component. Its extra wrapper bytes are charged; it still fits the ceiling.

Increasing base resolution helps AV1 here but hurts H.264. A blanket rule that
higher base resolution always improves quality at a fixed byte budget fails
on this test. HEVC's small decrease also argues for testing resolution jointly
with the codec and rate allocation. These findings are clip-specific.

## Selective residual architecture

```mermaid
flowchart LR
    S[Source frames] --> B[AV1 540p base]
    S --> R[Fit low frequency tile corrections]
    B --> R
    R --> N[Measure native error reduction]
    N --> A[Choose correction records under actual byte ceiling]
    B --> P[Self contained archive]
    A --> P
    O[Copied source Opus] --> P
    P --> D[Decode base and apply selected corrections]
```

Each candidate covers a 16×16 tile with four orthonormal DCT coefficients per
RGB channel: DC, horizontal, vertical and diagonal low-frequency components.
Coefficients use quantization step 4. Each uncompressed record occupies 30
bytes including frame/tile indexes. Records are sorted and compressed with
Zstandard; the decoder uses a fixed basis and no learned model.

The encoder considers the 64 tiles with highest working-error reduction per
frame, retains candidates that also improve native-resolution error, and ranks
them by independently measured native-error reduction. It fits an entropy-coded
prefix using actual complete archive sizes. Neighboring corrections interact
under enlargement, so the combined output is decoded and checked. A safeguard
removes every correction in any frame whose total native error increases.

This heuristic does **not** optimize marginal entropy cost or prove optimal
allocation. Entropy-coded prefix size need not be monotonic, so the prefix
search is a feasible-budget heuristic. DCT residuals, enhancement layers,
distortion-based selection and entropy coding are known techniques. Their use
here does not establish a new invention.

AV1 rate control jumped across the intermediate base target. Eight tight-fit
attempts failed the original 0.25% intermediate tolerance. The completed
experiment allowed a 1% shortfall in the base allocation and selected completed
attempt 3; the unused bytes became available to corrections. The final whole-
file ceiling remains strict. Logs preserve the unsuccessful earlier attempts.

| Sparse archive allocation | Bytes |
|---|---:|
| AV1 base video | 1,968,844 |
| Copied audio | 215,410 |
| Compressed correction records | 86,916 |
| Manifest and ZIP overhead | 873 |
| **Total** | **2,272,043** |

The final file contains 7,139 correction records. Its base scores 42.1877 dB
at native size; corrections add **0.0628 dB**. All 332 frames were audited
twice; none worsens native squared error relative to that file's own base, and
no frames required pruning. This does not mean it beats a base given all the
bytes: the full-budget 540p AV1 control scores **42.2906 dB**, 0.0401 dB higher
using 4,589 fewer archive bytes. The experiment therefore fails the proposed
compression-efficiency test on this clip.

Audio decodes to 5,312,064 float32 PCM bytes with SHA-256
`ece183edbc81f207686567153faf48ee67e0ce1ab57727c7bdb0515e00006b85`, identical
to the source. Archive SHA-256:
`7d8a734e2747b39868032f49b35ce86b8bd244e8d16961cdce5ef8207522c340`.

## Decoder and player checks

After five warmup frames, all remaining 327 sparse-decoder frames averaged
**15.3064 ms (65.33 frames/s)**, with **52.5192 ms p95**. This measures CPU
base-video decoding, RGB conversion and working-resolution corrections.
It excludes native enlargement, audio, GUI, presentation and comparison-source
decoding. OpenCV's default thread setting was 20; this is not a four-thread or
low-end-device measurement. Average throughput above 60 does not prove sustained
60 fps: p95 exceeds the 16.67 ms frame budget, and the source itself is 23.976 fps.

Environment: Python 3.11.9, OpenCV 5.0.0, NumPy 2.4.6, Zstandard 0.25.0 and
FFmpeg 8.0.1 on the current Windows laptop. Encoder thread limit: four.

Offscreen Qt checks exercised paired source/reconstruction images, pause,
paused forward seek and decoder shutdown for the new reference, sparse file,
old neural hybrid and base-only reference mode. These are functional checks,
not desktop visibility or achieved playback-rate measurements. Five-second
seeks took roughly 2.6–9.1 seconds during those checks with the 4K source
comparison enabled; random-access latency needs engineering work.

The format currently extracts compressed base/audio to temporary files and
loads archive payloads for validation. It does not implement scalable streaming
of multi-hour archives, HDR, multiple audio tracks or spatial audio.

## Reproduction and viewing

```powershell
python scripts/benchmark_matched_size.py --output-dir runs/matched_size_1080_2026_10_02 --control-width 1920 --control-height 1080
python scripts/experiment_sparse_residual.py
python scripts/plot_archival_experiments.py
```

The sparse encoder refuses to overwrite its existing output. Use distinct
`--output` and `--output-dir` paths for a new run. Completed control runs verify
their saved payload hashes before resuming. A fresh playable reference can be
created with `scripts/package_control_reference.py --output <new-file.neura>`.

Best measured conventional reference, side by side:

```powershell
python scripts/launch_vlc.py --file "shangchi_13s_av1_1080_reference.neura" --baseline "13 secs test video.mkv"
```

Selective-correction experiment, side by side:

```powershell
python scripts/launch_vlc.py --file "shangchi_13s_sparse_residual.neura" --baseline "13 secs test video.mkv"
```

The earlier `decode_hybrid_mvp.py` / `verify_hybrid_mvp.py` tools support the
neural profile only. The sparse experiment uses its own complete-frame audit
and the unified experimental player. Do not pass the sparse file to those
neural-only tools.

Evidence files:

- `runs/matched_size_1080_2026_10_02/report.json` and `per_frame.csv`.
- `runs/sparse_residual_2026_10_02/report.json`, configuration and candidates.
- `runs/player_smoke_2026_10_02.json`.
- `runs/resolution_sparse_summary_2026_10_02/comparison.png`, `comparison.pdf`
  and `table.json`.

## Next research decision

Neither the current CNN nor this low-frequency sparse layer has justified its
bytes against a full-budget conventional base. Retain them as measured ablations.
Use [public benchmark excerpts](../protocols/PUBLIC_BENCHMARK_PROTOCOL.md) to test whether
this holds across content types; add an explicit video-only evaluation path.
Freeze a compressed-source recipe separately from raw-reference rate–distortion
testing. Then investigate one precisely defined temporal/allocation mechanism
with matched size and decoder-cost controls. Native perceptual quality, temporal
stability, actual playback performance, energy and claim-level prior-art checks
remain essential before publication or patent conclusions.
