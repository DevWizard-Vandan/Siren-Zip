# Native SDR rate-sweep protocol — October 9, 2026

Frozen before this sweep's new encodes. This establishes conventional controls
for the next neural experiment; it is not a neural coding contribution.

- Retain all seven frozen supplied clips and original compressed-source hashes.
- Evaluate four complete byte ceilings: 15%, 20%, 25%, 30% of source bytes.
- Native width, height and rational frame rate; every aligned frame evaluated.
- AV1: libaom, cpu-used 4, row multithreading, two passes, four encoder threads.
- HEVC: libx265 slow, two passes, four encoder pool threads, two frame threads.
- Version-3 BT.709 SDR archive and decoding contract. Require explicit limited
  range, 8-bit YUV420, BT.709 matrix/primaries/transfer; retain unsupported HDR.
- Copy the source AAC and independently hash every decoded float32 sample.
  Keep the screen clip's infeasible audio budget visible at all four rates.
- Count the complete playable archive, including audio, empty correction
  stream and metadata/container. No corrections or model payload in controls.
- Reserve 1,024 bytes when fitting a conventional container for the final
  player wrapper. Fit within 1% of that intermediate ceiling, up to 12 attempts.
- Reuse the already audited 30% AV1 point only if its complete size fits with
  at most 2% underfill. Hash-check reused archives. New final files have the
  same 2% maximum complete underfill; report requested and actual bytes.
- No padding to manufacture matched sizes. Plot quality against actual complete
  bytes and source ratios. Do not call pairs exactly matched-rate controls.
- Pooled native gamma-encoded BT.709 RGB PSNR, worst-frame PSNR, reconstructed
  RGB-path VMAF v0.6.1 and float SSIM. Metric conversion/timing matches the
  October 2 color audit, not the historical compatibility-RGB protocol.
- Save attempts, commands, hashes, per-frame errors, complete VMAF logs,
  actual bytes and versions. Freeze source, runner/encoder script hashes and
  software versions in configuration. Refuse mismatched cached experiments.
- Record fitting/codec failures explicitly. Completion of a batch does not
  imply every requested point succeeded. Do not infer source-equivalent
  fidelity, HDR compatibility, neural superiority or playback performance.

These short YouTube-derived clips are development inputs. Source acquisition
encoding affects the denominator. New held-out clips and neural reproduction
are separate milestones. Decoder weights required by a neural baseline must
be reported as shared dependencies and charged in the standalone archival
comparison; a bitstream-only neural rate is a separately labeled measurement.

Run from the project root:

```powershell
python scripts/benchmark_rate_sweep.py
python scripts/summarize_rate_sweep.py
```

Output: `runs/rate_sweep_2026_10_09/`. Changed settings require a new directory.
