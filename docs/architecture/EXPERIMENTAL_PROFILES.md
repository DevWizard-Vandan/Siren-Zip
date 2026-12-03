# Experimental `.neura` profiles and decoder contract

Updated October 2, 2026. These are research formats, not a standardized codec.
ZIP framing does not itself establish a compression contribution.

## Profiles

| Profile | Video representation | Additional reconstruction data | Audio |
|---|---|---|---|
| `siren-hybrid-mvp-v1` | H.264 MP4 base | Fixed CNN architecture, NPZ weights, frame gate | Copied Opus/Ogg |
| `siren-sparse-residual-v1`, version 1 | Conventional MP4 base | Optional sparse DCT records | Copied Opus/Ogg |
| Same sparse profile, version 2 | Conventional MP4 base | Optional sparse DCT records | Copied AAC/M4A or explicitly absent |
| Same sparse profile, version 3 | Explicitly tagged limited-range 8-bit BT.709 MP4 base | DCT records fitted in BT.709 RGB, or zero-record reference | Copied Opus/Ogg, AAC/M4A or absent |
| Same sparse profile, version 6 | BT.709 MP4 base with a rational video start offset | Same residual format as version 5 | Copied Opus in Matroska |

A zero-record sparse archive is a **conventional reference**, not neural video
compression. An archive with DCT corrections is also not a neural model. The
original `NEU2` neural format remains a separate legacy path.

All coded payloads needed to reconstruct an archive are inside it. Playback
still requires the reference decoder application and its normal codec/runtime
libraries. The source file is needed only for comparison/evaluation, not for
reconstructing archived content. No external fitted model is fetched.

## Sparse member layouts

Every sparse archive contains `manifest.json`, `video.mp4` and `residual.bin`.
Only the listed audio members are accepted:

| `audio_codec` | Extra member | Version |
|---|---|---|
| `opus-ogg-copy` | `audio.opus` | 1, 2 or 3 |
| `opus-matroska-copy` | `audio.mka` | 6 |
| `aac-m4a-copy` | `audio.m4a` | 2 or 3 |
| `none` | No audio member | 2 or 3 |

The legacy writer emits version 1 for Opus and version 2 for AAC/silent inputs.
Explicit `bt709-limited-to-full-rgb-v1` writing emits version 3 with a required
`color` object recording matrix, range, primaries, transfer and pixel format.
Source audio is remuxed with codec copy; decoded float32 PCM equality is checked
independently. Neither a filename extension nor a copy command alone proves
that timing, priming and samples survived. A silent source is reported as
audio **not applicable**, not an audio-preservation success. The desktop
exporter tries the existing Opus/Ogg layout first. When an Ogg remux changes
the decoded PCM hash, it can keep Opus in Matroska to retain discard padding.
Version 6 requires the same rational video timeline fields as version 5,
including when the offset is zero.

The manifest records profile/version, original-source SHA-256, working video
width/height, rational fps, frame count, base codec, audio representation,
tile size, quantizer, coefficient order, and each member's byte length and
SHA-256. Additional members, duplicates, incorrect member sizes, corruption
and unsupported layouts are rejected.

## Correction payload

`residual.bin` begins with eight bytes: ASCII `SPR1` and a little-endian uint32
record count. A Zstandard frame follows. Its declared expanded size must equal
`record_count × 30` before decompression. Each record contains:

| Field | Type | Bytes |
|---|---|---:|
| Frame index | Little-endian uint32 | 4 |
| Raster tile index | Little-endian uint16 | 2 |
| Four coefficients for each of R, G and B | Twelve little-endian int16 | 24 |

The tile size is 16×16. Basis coordinates are `(0,0)`, `(0,1)`, `(1,0)` and
`(1,1)` of an orthonormal two-dimensional DCT. Reconstructed coefficients are
stored integers multiplied by 4. The RGB correction is added to the decoded
base, rounded and clipped to uint8. Edge tiles are clipped to frame geometry.
Records must be unique and sorted by frame/tile; absent tiles retain the base.

The decoder uses frame offsets to apply only the current frame's records.
No residual-trained network or serialized executable object is loaded.

## Current limits

The geometry validator limits working video to 4096×2160, fps to 120 and frame
count to one million. Sparse records are capped at one million and raster tile
indexes at 65,536. Manifest size is limited to 16 KiB; member limits are 2 GB
video, 500 MB audio and 32 MB compressed residual. These are implementation
limits, not demonstrated scalability results.

The reader currently loads payloads for verification and extracts compressed
video/audio into temporary files. The player reconstructs bounded queued
frames, but startup is not a constant-memory streaming archive reader. The
current format should not be presented as validated multi-hour, 8K/HDR,
Dolby Vision/Atmos, DTS:X or multitrack cold storage.

The reference player validates source identity for side-by-side comparisons,
uses a background decoder and a three-frame queue, and follows the audio clock
when audio is present. Silent sources use the monotonic wall clock. Late video
frames can be dropped; bounded buffering does not guarantee smooth playback.

### Viewer decoder and RGB compatibility

The experimental archive viewer now defaults to PyAV software decoding,
requesting four codec threads. The local AV1 build selects `libdav1d`.
`--decoder opencv` retains the earlier viewer path; quality research audits
continue to name their OpenCV path explicitly. Neither path is claimed as
hardware accelerated or as verified end-to-end 60-fps playback.

Inspection found that the existing OpenCV RGB conversion uses a BT.601 matrix
even for the tagged BT.709 HD clips. Existing learned weights, correction
coefficients and RGB error audits therefore depend on these compatibility
RGB values. The PyAV adapter explicitly preserves that matrix; it matched
all 360 native AV1 frames of the first face clip and fractional-rate H.264
integration tests. Offscreen Opus/AAC paired seeks also match the old audit
pixels exactly. This compatibility is **not** validation of correct color
rendering for every supported source.

Reconstruction VMAF in the legacy native correction experiment uses an inverse
BT.601 matrix to restore YUV code values before comparison with source
BT.709 YUV. RGB clipping and rounding remain. A future color-managed profile
needs explicitly specified range/matrix/transfer operations, newly trained
or fitted corrections, and new audits; do not silently relabel existing
coefficients as BT.709 RGB.

### Explicit BT.709 RGB contract (version 3)

Version 3 requires `color` to equal the supported declaration: matrix BT.709,
limited YUV range, BT.709 primaries and transfer, `yuv420p`, and RGB contract
`bt709-limited-to-full-rgb-v1`. Missing or contradictory declarations fail.
Every decoded frame must also have matching tags. The PyAV conversion uses
explicit ITU709, MPEG source range and JPEG destination range. The output is
full-range gamma-encoded BT.709 RGB; transfer-function conversion, display ICC
management and HDR tone mapping are outside this contract. No tags are guessed.

Archive and paired source use the same contract. Version 3 rejects the OpenCV
viewer option because that decoder would change its RGB samples. The new
perceptual audit uses inverse BT.709 and saves a distinct schema/configuration.
Old archives retain BT.601 compatibility and their measured results.

`audit_bt709_references.py` migrates only zero-record conventional controls,
with identical compressed video/audio payload hashes, a newly charged manifest,
and independent full-frame FFmpeg checks. It refuses to migrate legacy
coefficients; fitted corrections/models require fresh encoding and audits.
The existing sparse-candidate and CNN encoders still emit legacy profiles;
this checkpoint validates new zero-record references, not a newly fitted
BT.709 correction method.
PyAV 18.1.0 or later is required by this implementation. See
[color handling results](../research/results/COLOR_HANDLING_RESULTS_2026_10_02.md).

### Quantized fitted RGB filter (version 4)

Version 4 retains the explicit BT.709 contract and requires an empty DCT
residual. Its `postfilter` identifier is `rgb-3x3-q12-bias-q8-v1`. Two extra
stored ZIP members hold the fitted coefficients and frame decisions.

`filter.bin` is exactly 64 bytes. The first four bytes are ASCII `FIR1`,
followed by 30 little-endian int16 values in a 3 by 10 array. For each RGB
channel, the first nine values are a row-major 3x3 kernel in Q12 and the last
is a bias in Q8. Replicate image borders. Accumulate integer products in
float64, add bias times 16, then compute floor((sum + 2048) / 4096) and clip to
0 through 255. The coefficient and pixel bounds make these integer sums exact
in float64. `filter_gate.bin` has ceil(frames / 8) bytes. Bit index modulo eight,
least significant first, selects filtering for that frame.

The manifest lists sizes and SHA-256 hashes for both members. The reader
validates the version, model identifier, color, model length, gate length,
empty spatial residual and all member hashes before reconstruction. The normal
archive reader and reference viewer consume this profile. Fitting and gate
selection occur at encoding time. Playback requires no original source video.
Measured quality and performance are governed by the
[frozen development protocol](../research/protocols/FITTED_FILTER_PROTOCOL_2026_11_12.md).

### Original video start time (version 5)

Version 5 adds a `timeline` object with `video_start_num` and
`video_start_den`, a canonical rational number of seconds. The decoder accepts
a nonnegative video start up to 60 seconds. It schedules frame `i` at
`video_start + i * fps_den / fps_num`. The payload decoder indexes frames
relative to its own first timestamp. Copied audio starts at time zero.
The encoder checks source packet timing against the source frame rate,
checks supported stream starts and records the source video offset from its
integer `start_pts` and time base. It uses version 3 for zero video start.

The viewer starts its timeline with an empty picture until the first video
timestamp. Paused seeks use the same timeline to position the audio and
present the requested frame. The application clock advances past the end of
audio if delayed video is still pending. Version 5 retains the format and
color checks of version 3. The numerical audit checks the recorded offset,
the copied audio start, decoded sample equality and every reconstructed frame.
Presentation timing is measured at the Qt application boundary.

Both experimental readers verify media hashes while copying video and audio
to temporary files in 1 MiB chunks. This bounds the size of each media read.
Startup still reads the entire archive payload and uses temporary disk space.

## Validation evidence

- Unit checks cover partial-tile reconstruction, duplicate/out-of-range record
  rules, expanded-size checks, AAC/silent layouts and unexpected members.
- Complete source comparisons verify frame counts and real audio samples.
- Offscreen checks exercise Opus, AAC and silent playback, paired images,
  pause, seek and decoder shutdown. AAC's audio clock advances without a
  media error. These do not substitute for desktop listening or throughput tests.
- [Resolution/correction results](../research/results/RESOLUTION_AND_SPARSE_RESULTS.md) distinguish
  direct measured outputs from codec-reference wrappers.
