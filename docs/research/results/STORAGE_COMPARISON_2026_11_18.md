# Lossless archivers and video storage

ZIP and RAR package the source file and recover the original bytes. Siren-Zip
can store a compressed video representation with copied audio, a frame clock
and integrity data. The player reconstructs viewable frames from the archive.
Some experimental profiles also store correction data. The reconstructed video
may differ from the input, so the quality of every candidate needs a separate
check. WinRAR is an application that writes RAR and ZIP archives.

## Same-file ZIP and RAR controls

Each input was packed as a single member using ZIP DEFLATE level 9 and the
official RAR 7.23 Windows command line with RAR5 and `-m5`. The table counts
whole files, including archive overhead. Each extracted member had the same
SHA-256 as its original source.

| Already-compressed source | Source bytes | ZIP bytes | RAR bytes |
| --- | ---: | ---: | ---: |
| 4K AV1 development sample | 8,170,505 | 8,169,230 | 8,170,690 |
| 720p60 conversation preview | 8,037,978 | 8,040,367 | 8,038,163 |
| 4K60 Boxing Practice preview | 5,018,161 | 5,017,492 | 5,018,408 |
| Thor 4K H.264 excerpt | 30,144,476 | 30,149,933 | 30,144,676 |

Sizes stayed within 0.03% of their source across this four-clip set.
The [quality-first conversation candidate](QUALITY_FIRST_RESULTS_2026_11_18.md)
used 39.16% of its source bytes and passed numerical screening. The
[Thor software candidate](ARCHIVAL_ENCODER_RESULTS_2026_11_18.md) used 25.41%
and fell short of the quality screen. The boxing ladder found no eligible
candidate even at 96.30%. These video results use conventional AV1 inside
`.neura` and measure a trade-off between size and picture quality.

## Standard video playback

The MP4 exporter copies video packets and optional AAC from a conventional
BT.709 `.neura` into standard MP4. It verifies packet bytes, color and
geometry fields, per-packet timing, the video start and decoded AAC. When the
archive supplies a different video start from the base MP4, the exporter
shifts the video timestamps in a clock that can represent both exactly.
The output can be played by a player that supports the stored codec.
Archives with frame corrections or Opus are outside this exact export path.

| Test | Complete .neura bytes | MP4 bytes | Matching RGB frames | Video start |
| --- | ---: | ---: | ---: | ---: |
| Silent conversation | 3,147,523 | 3,146,717 | 601 | 0 ms |
| Thor with copied AAC | 7,661,212 | 7,662,717 | 312 | 41 ms |
| Synthetic timing fixture with AAC | 110,069 | 109,264 | 48 | 250 ms |

Both AAC exports also matched the respective source's decoded audio.
A modified synthetic fixture verified that an explicit 300 ms start can be
applied to the same video payload. The command safely rejected a corrected
archive and an existing output path. Verification used local software decode.

Use the original or a lossless wrapper when exact recovery is required. For
ordinary viewing, a standard video file already delivers the compression
savings observed in these conventional candidates. The research question is
whether the archive's quality screening and optional learned correction can
produce a better storage decision across many videos. To justify replacing an
established video workflow, the system would need reproducible gains over
strong conventional encoders, cross-device playback, comfortable seek times
and reliable recovery. Retain the source whenever a candidate fails its size
or quality requirement.

## Reproduce

Set `$sirenRarExe` to the official `Rar.exe` path and use an unused report
destination. For example, run the controls and export on the conversation
preview with the following commands.

```powershell
python scripts/benchmark_lossless_archivers.py --rar $sirenRarExe --report runs/archiver_recheck.json datasets/quality_holdout_2026_11_18/vidyo4_720p_60fps.webm
python scripts/export_reference_mp4.py runs/quality_first_2026_11_18/vidyo4/cq36/candidate.neura runs/lossless_archivers_2026_11_18/ConversationRecheck.mp4
```

Byte counts and source/extraction hashes are in
`runs/lossless_archivers_2026_11_18/report.json`. The independent reconstruction
and audio checks are in `runs/lossless_archivers_2026_11_18/mp4_verification.json`.

Format references are the [RAR description](https://www.rarlab.com/rar_file.htm)
and the [AV1 specification and MP4 binding](https://aomedia.org/specifications/av1/).
