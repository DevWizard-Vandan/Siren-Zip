# Team device tests — 12 November 2026

The user reports three Windows laptops, one MacBook and two spare Android
phones. Exact models, OS versions and capabilities remain to be collected.
Availability does not establish successful playback or measured performance.

The 18 November ZIP contains two AV1 archives of public conversation
sequences, their MP4 video payloads, source attribution, a checksum manifest,
desktop test scripts and dependency versions. The original sequences are
listed as public domain in Xiph's test-media catalog. The ZIP also includes
`media/TimingTest.neura`, a synthetic pattern and quiet tone. Its video starts
250 ms after its audio and it exercises the new version 5 reader.

## Windows and MacBook

Extract the packet. Use a Python 3.11 environment compatible with the machine;
install its `requirements.txt`. macOS has not yet been tested. A package
installation or codec failure should be retained as an outcome.

Run commands from the extracted packet folder. On macOS use `python3` if that
is the interpreter for the selected environment.

```powershell
python -m pip install -r requirements.txt
python scripts/collect_device_info.py --output results/device.json
python scripts/measure_portable_decode.py --archive media/Johnny.neura --expected-rgb-sha256 2811ac378c5827b05f0c6db9914cbca4a2b5a11538a5d48f93a96be684b6154c --repeats 3 --output results/Johnny_decode.json
python scripts/measure_player_session.py media/Johnny.neura --device cpu --output results/Johnny_player_1.json
python scripts/measure_player_session.py media/Johnny.neura --device cpu --output results/Johnny_player_2.json
python scripts/measure_player_session.py media/Johnny.neura --device cpu --output results/Johnny_player_3.json
python scripts/play_hybrid_mvp.py media/Johnny.neura --device cpu
```

Repeat for KristenAndSara using its expected RGB hash from `manifest.json`.
Run the player session command with `media/TimingTest.neura` too, saving to
`results/TimingTest_player.json`. Verify that playback reaches its last frame
and that the audio responds to paused seeking. The report includes the stored
video start time and application-level timing.
For visible playback, Space pauses, Left/Right seek five seconds, and Escape
closes. Verify source-free startup, natural final frame, paused seek and clean
closing. These clips are silent, so they cannot establish audio preservation
or synchronization. The existing audio-bearing tests remain separate.

Run on AC power, close unnecessary heavy jobs, record power mode and whether
the machine is warm, and keep the same settings across three repetitions.
Return the generated JSON files, app errors and a short note with CPU/GPU model
and RAM. The collector omits hostname, account name, serial number and network
addresses. Decode timings exclude GUI/audio/display and RGB hashing; player
counts are Qt submissions, not physical monitor refresh. Do not label either
as hardware-decoded 60-fps playback. Keep every repetition, including failures.

## Android phones

Copy `media/Johnny_av1.mp4` and `media/KristenAndSara_av1.mp4` to each phone.
Open them in an available video app. Record phone model, Android version,
player/app version, whether the file opens, correct colors, observed smoothness,
pause, forward/backward seek and natural completion. Both files are silent.
If unsupported, record the error instead of converting to H.264 and calling
that an AV1 success. Hardware/software decoding is unknown unless the player
reports it. This stage tests native AV1 media compatibility, not `.neura`
support, neural inference, sustained thermal behavior or certified 60 fps.

`manual_checks.csv` in the packet has six blank device rows and explicit fields
for observations. Use NA for inapplicable audio checks and unknown hardware
decoder information. Record measurements rather than inferring capabilities
from the device brand. Native Android archive playback is a later integration
milestone.

## Evidence status

The packet is prepared locally. Its Windows smoke checks cover source-free
reconstruction and archive playback. The MacBook, both Android phones and
the other Windows laptops are pending. Run device performance trials without
simultaneous encoding or metric jobs.
