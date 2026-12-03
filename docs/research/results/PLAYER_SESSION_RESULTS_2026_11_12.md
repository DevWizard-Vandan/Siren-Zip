# Complete player results and scheduling fix — 12 November 2026

The reference viewer now presents the first decoded frame before starting its
playback clock, uses a precise timer that polls twice per frame, and interpolates
between audio-player position reports for at most 100 ms. The interpolation
holds when audio updates stall and resets on pause/resume or seek. The launch
and direct viewer entry points also accept `--device auto|cpu|cuda` for neural
enhancement. Conventional video remains software-decoded.

## Complete session measurements

All five cases used fresh Python processes after encoding/quality jobs ended,
the same Intel Core i7-13650HX / RTX 4050 Laptop system, four requested CPU
operation/decoder/inference threads, and a 1280×720 Qt offscreen window.
Counts below are unique frame submissions to the Qt canvas during natural
playback. All three subsequent paused seek actions returned the expected
frame, and every decoder worker stopped.

| Case | Original submissions | Revised submissions | Revised startup, ms | Maximum of three paused seeks, ms | Sampled peak RAM, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native faces AV1, CPU | 299/360 | 359/360 | 1,900.3 | 173.5 | 568.0 |
| Johnny AV1, CPU | 587/601 | 600/601 | 1,904.3 | 685.8 | 495.4 |
| KristenAndSara AV1, CPU | 588/601 | 600/601 | 1,887.2 | 799.3 | 501.1 |
| Hybrid, CUDA | 275/332 | 332/332 | 2,065.6 | 107.1 | 840.4 |
| Hybrid, CPU | 104/332 | 106/332 | 1,942.6 | 295.4 | 832.4 |

The intermediate precise-timer-only revision already submits all 601 frames
on both silent 60 fps clips. It submits 301/360 faces frames and 273/332 neural
CUDA frames. The remaining audio-bearing losses motivated the bounded clock
interpolation. Original, intermediate and final source snapshots are preserved
with matching configuration hashes.

The final paired 60 fps seek check exposed an advancing silent clock while
paused. The paused clock is now frozen until the requested frame arrives. Both
the paired hybrid and paired 60 fps cases verify exact source/reconstruction
images after seeking. The final source and its repeated five-case batch are
retained separately.

The final CPU neural case misses 226/332 source frames. Its result remains a
decoder-cost limitation in this configuration. The native faces case and both
silent 60 fps cases each miss one frame in the final run. These are single trials, with
uncontrolled OS file caches, thermals and background load. The before/after
comparison supplies application-level evidence for this scheduling revision.

## Measurement scope

Startup runs from script entry before Qt/Torch imports to the first Qt pixmap
submission. Python interpreter startup is excluded. RAM is sampled process RSS
every 20 ms. Windows peak working set is also saved in each receipt. Peak
PyTorch CUDA allocation is 264.93 MiB for the neural CUDA case and omits driver,
Qt and other GPU allocations.

The p95 audio-player-position-minus-frame-PTS estimate is about 31 ms for the
native faces and CUDA hybrid cases, and 222 ms for the CPU hybrid. These values
are application position estimates. The metrics include event-loop scheduling,
image copies, scaling and audio playback where present. Widget paint events
are also recorded. The offscreen test excludes physical monitor presentation
and hardware audio latency, so these values cannot certify acoustic lip-sync
or monitor refresh performance.

The paired-source smoke test is a separate exact-image functional check. The
session benchmarks run without the source comparison stream. Two inference
configurations on one laptop are measured, rather than two independent machines.

## Reproduction and evidence

```powershell
python scripts/benchmark_player_sessions.py --output-dir runs/player_sessions_2026_11_12/new_run
python scripts/launch_vlc.py --file shangchi_13s_hybrid_mvp.neura --device cuda
```

The runner first requires the completed unused-source study. The
[frozen protocol](../protocols/PLAYER_SESSION_PROTOCOL_2026_11_12.md) describes the five
cases. `runs/player_sessions_2026_11_12/` retains `baseline`, `precise_timer`
and `clock_interpolation` plus the `final` reports, each case's complete event log, startup,
memory, seek and frame records, source snapshots and SHA-256 checks.

Regression coverage checks full silent playback, first-frame identity, three
normal paused seek actions, bounded interpolation, stalled audio reports and
clean decoder shutdown. The existing paired-image smoke check covers playback
and seeking through the archive's actual RGB reconstruction contract.
