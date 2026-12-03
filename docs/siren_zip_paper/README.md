# Siren-Zip manuscript

**Evaluating Hybrid Neural Video Archives under Complete Storage Budgets**

This directory is the self-contained IEEE-style LaTeX project. It contains the manuscript, bibliography, figures, and supporting measurement summaries. The historical validation compile produced eight pages including references.

## Build on Overleaf

1. Upload the contents of this directory to a new Overleaf project.
2. Select main.tex as the main document and pdfLaTeX as the compiler.
3. Compile and verify that the references and figure captions resolve.

The project uses IEEEtran and BibTeX. The paper compiles from the files here without the original clips, Python environment, or model weights.

| Path | Contents |
| --- | --- |
| [main.tex](main.tex) | Manuscript and study design |
| [references.bib](references.bib) | References |
| [validation_results.tex](validation_results.tex) | Unused-source results |
| [player_results.tex](player_results.tex) | Complete-player measurements |
| [images/](images/) | Vector figures and original player captures used in the manuscript |
| [data/](data/) | Measurement summaries, screenshot hashes, and figure data |

## Reading the evidence

The comparison counts complete archive bytes. The two silent held-out sources use a declared BT.709 interpretation. The DCVC payload figure reports model dependencies separately. The player study measures frames submitted by Qt offscreen on the tested setup.

The Thor image shows a 312-frame native AV1 reference archive. It uses the supplied excerpt from *Avengers: Infinity War* (Marvel Studios, 2018), with the film credited for provenance. The [movie demo report](../research/results/MOVIE_DEMO_RESULTS_2026_11_12.md) records quality, complete archive size, audio verification, and source-free decoding.

[Research index](../README.md) · [Submission requirements](../project/SUBMISSION_REQUIREMENTS_2026_11_12.md)
