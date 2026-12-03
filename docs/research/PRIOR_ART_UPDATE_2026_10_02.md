# Prior-art update: October 2, 2026

This is a focused technical search, not an exhaustive patent search, clearance
opinion or independent reproduction of the cited results. Preprint claims
must be distinguished from peer-reviewed results and from our measurements.

## Closest mechanisms

| Mechanism | Primary source | Consequence for Siren-Zip |
|---|---|---|
| Conventional base plus lightweight enhancement stream | [MPEG-5 Part 2 LCEVC](https://www.mpeg.org/standards/MPEG-5/2/) | The general base/enhancement architecture and software corrections around hardware decoding are established. |
| Jointly trained neural pre/post-processing around a standard video codec | [Sandwiched Video Compression, ICIP 2023](https://arxiv.org/abs/2303.11473) | A small neural wrapper is already known; appending a CNN to a codec is insufficient novelty. |
| Perceptually trained wrappers tested with AV1/VVC and subjective evaluation | [Khan et al., CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Khan_Perceptual_Video_Compression_with_Neural_Wrapping_CVPR_2025_paper.html) | Perceptual losses, codec proxies and a common wrapper across a rate curve also have direct prior art. |
| Joint representation, quantization and entropy-model compression | [NVRC, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eed57814c16645298db3164829e2e45c-Abstract-Conference.html) | Counting/compressing all model dependencies and end-to-end rate-distortion optimization are known research mechanisms. |
| Lightweight grids and faster entropy contexts | [NVRC-Lite, December 2025 preprint](https://arxiv.org/abs/2512.04019) | Lightweight high-resolution feature grids and octree context coding require comparison before claiming a new low-cost INR. |
| A scalable INR family across several complexity levels | [NVRC++, June 2026; revised September 2026](https://arxiv.org/abs/2606.28163) | A storage/quality/complexity trade-off is already explicitly studied; the abstract reports multiple complexity levels and faster decoding. |
| Independently scalable bitrate and decoder complexity in one embedded bitstream | [S-NVRC, September 2, 2026 preprint](https://arxiv.org/abs/2609.04273) | This directly overlaps the broad progressive/device-adaptive hypothesis in our earlier strategy. Generic bit/compute scalability cannot be our novelty claim. |

The CVPR publisher page was available through indexed primary-source text;
direct page/PDF fetching returned HTTP 403 during this search. Only its
indexed abstract and bibliographic record were inspected. The three newer
NVRC-family abstracts were read on arXiv. Their full implementations,
hardware configurations, training costs, baselines and limitations have not
yet been independently examined or reproduced here. Do not import their
headline gains into Siren-Zip's results.

## What remains unproven

Our sparse correction test uses established DCT residual components. Source
error checking, copying audio, ZIP framing, file hashes, a new extension, and
bounded playback queues are useful engineering, but do not establish a new
compression mechanism. A negative matched-budget result is valuable for
design decisions and a course report; it is not evidence of a patentable
compression improvement.

Our earlier general hypothesis of progressive bit/compute allocation needs
to be narrowed in light of S-NVRC. Potential experiments include an actual
device-latency-constrained allocator with an explicitly defined quality
verification policy, or collection-level residual reuse with full shared
dependency accounting. These are **research hypotheses**, not established
gaps: scalable coding, ROI coding, constrained allocation and deduplication
each have substantial prior art too.

## Next novelty gate

1. Specify one concrete mechanism, its inputs, bitstream signaling, objective
   and decoder operations; state the difference from the closest prior art.
2. Check the mechanism in papers, standards and patent claims, including
   earlier priority dates and relevant families.
3. Reproduce an accessible strong neural baseline in addition to AV1/HEVC.
4. Freeze development/held-out data, several rates and named test devices.
5. Demonstrate a repeatable improvement in actual bytes versus native quality
   and decoder cost. Include failures and remove any shared-model subsidy.
6. Only then draft affirmative technical novelty and inventive-step arguments.

The immediate native correction experiment supplies evidence for choosing a
component. It does not satisfy this entire novelty gate.
