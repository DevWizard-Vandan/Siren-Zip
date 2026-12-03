# Complete player session protocol — 12 November 2026

Measure the normal reference player in a fresh Python process for each case,
after all codec encoding and quality jobs finish. Use four CPU operation,
PyAV decoder, BLAS and PyTorch threads, a 1280×720 window and Qt offscreen mode.
Preserve the original audio-output volume. Use source-free standalone playback.

Freeze five cases before collecting their measurements. Use the existing faces
20% native 1080p AV1 reference, both new 20% native 720p60 AV1 references, and
the original 960×540 neural hybrid on CUDA and CPU separately. The neural CPU
and CUDA cases use the same archive and same 13th Gen Intel i7-13650HX / RTX
4050 Laptop system. These are two inference configurations on one machine.
Conventional video decoding is software CPU decoding in every case.

Allow each clip to finish naturally, including its final frame interval and
copied audio tail. Count unique submitted video frame indices and indices
observed in widget paint events. Count source frames minus unique submissions
as unsubmitted frames. This combines skips in the decoder and UI queue.
The Qt paint observer runs before widget painting; it counts paint events.
It does not measure monitor scanout or physical display refresh.

Measure script entry to first Qt pixmap submission, window construction time,
per-submission scaling/copy time, presentation intervals and total session time.
Fresh processes give process startup measurements with uncontrolled OS file
caches. The script-entry timer starts before importing Qt/Torch but after Python
itself starts. Record the scope instead of asserting cold-disk startup.

For audio clips, record QMediaPlayer position minus submitted-frame PTS as an
application clock estimate. This excludes hardware audio DAC and display clocks.
Report distributions without treating them as a measured acoustic/visual sync.

After natural completion, invoke the normal paused left/right/left five-second
seek actions. Measure key-action to the expected-frame submission, verify each
frame index, and check decoder shutdown. Sample process RSS every 20 ms, record
Windows peak working set where available and record PyTorch peak CUDA allocated
memory. Torch allocations omit driver, decoder and Qt GPU allocations.

The initial batch records the current player. If its results identify an
engineering issue, retain those measurements and compare a separately recorded
revision under the same case settings. A synthetic silent integration test
checks full completion and all three seek actions before real measurements.

```powershell
python scripts/benchmark_player_sessions.py
```
