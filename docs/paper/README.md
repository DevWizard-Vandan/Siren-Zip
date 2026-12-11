# Siren-Zip manuscript

**Evaluating Hybrid Neural Video Archives under Complete Storage Budgets**

This directory is the self-contained IEEEtran conference project. It contains the manuscript, bibliography, figures, and supporting measurement summaries.

## Build on Overleaf

1. Upload the delivery ZIP as a new Overleaf project, or upload the contents of this directory.
2. Select `main.tex` as the main document and pdfLaTeX as the compiler.
3. Compile and verify that the references and figure captions resolve.

The project uses IEEEtran and BibTeX. The paper compiles from the files here without the original clips, Python environment, or model weights.

| Path | Contents |
| --- | --- |
| [main.tex](main.tex) | Manuscript and study design |
| [references.bib](references.bib) | References |
| [validation_results.tex](validation_results.tex) | Unused-source results |
| [player_results.tex](player_results.tex) | Complete-player measurements |
| [images/](images/) | Vector figures and title-bar-cropped player captures |
| [data/](data/) | Measurement summaries, screenshot hashes, and figure data |

## Reading the evidence

The comparison counts complete archive bytes. Johnny and KristenAndSara use a declared BT.709 interpretation. Their four passing points, including fifth-percentile VMAF, are in [unused_summary.json](data/unused_summary.json). The 30 November two-pass matches are in [the vidyo4 receipt](data/eri_av1_followup.json) and [the Boxing Practice receipt](data/eri_av1_followup_boxing.json). The selected vidyo4 result passes the numerical screen. The selected Boxing Practice result uses 1,484,483 bytes (29.58%) and scores 89.79 mean VMAF, below the screen. Blinded viewing remains separate.

Figure 2 shows the final frame of the 12 November 2026 NVENC demonstration. Its native 4K archive has 312 frames, uses 7,672,974 bytes (25.45%), and scores 39.94 dB RGB PSNR and 89.90 mean VMAF. The separate 18 November ERI checkpoint used 7,661,212 bytes (25.41%) and scored 41.17 dB and 93.28 mean VMAF. The supplied excerpt is credited to *Avengers: Infinity War* (Marvel Studios, 2018). The [movie demo receipt](data/movie_demo_summary.json) includes the original precision, AAC verification, and source-free decoding.

The DCVC payload figure reports model dependencies separately. Figure 7 counts Qt offscreen submissions, with 600 of 601 frames submitted for each silent 60 fps clip. Figures 2 and 6 omit only the top 30-pixel Windows title bar. The comparison labels and full video geometry are retained. [Screenshot provenance and hashes](data/visual_evidence.json)

[Research index](../README.md) · [Submission requirements](../project/SUBMISSION_REQUIREMENTS_2026_11_12.md)

## Build verification

The delivered PDF was compiled locally with Tectonic 0.17.0 and IEEEtran BibTeX.
It is eight US Letter pages including references. All eight pages were rendered
and reviewed. The final log has no compilation errors, unresolved citations or
references, or overfull boxes. Page 8 has balanced columns.

The cursor overlapped the top edge of retained content in the original captures.
The title-bar-only crop preserves those pixels, so a small trace remains at the
top edge on close inspection.

| File | SHA-256 |
| --- | --- |
| Siren-Zip_IEEE_Paper_Revised.pdf | d3dff4e5e13c2d695179b8b4bf68d98c04b27c330ae94297aac91c89eae5166e |
| main.tex | 57a66426a14095bbcfb0575b90bd4a56e9b76bc60ce2530a1af66b54657ff41c |
| references.bib | 3d74c08541537d3847d13e5f276cb26872c5f79a5aed0f4993be156b028b8b0d |
| images/player_comparison.jpg | e7a0fc45d6030cb36ab0466f6945793ad2df85889dc8823000115a5e2d015255 |
| images/player_standalone_seek.jpg | 944ef6124d659c50508495a3d7124f1a4cbc92d8ba97886013f38211981681c9 |
| data/eri_av1_followup.json | 30d2fb21d903015c2b979396ceecabafb981a320eeea4e7cadc5a8ba658c5f6b |
| data/eri_av1_followup_boxing.json | 1dbb1d22e12a4471b5c7be8db578185596f12a410cd6f5eba53d58dbdad4bfa8 |

[Build log hashes and full source manifest](data/build_validation.json)
