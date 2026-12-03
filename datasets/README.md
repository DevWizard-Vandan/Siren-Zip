# Dataset records

This directory contains the small records needed to identify, verify, and re-create benchmark inputs. Keep downloaded and derived media out of Git.

| Directory | Records |
| --- | --- |
| dcvc_native_2026_10_09 and dcvc_smoke_2026_10_09 | Native YUV input manifests and run configuration for the DCVC baseline |
| public_smoke_2026_10_02 | Public development excerpts, acquisition provenance, and verification information |
| heldout_2026_11_12 | Held-out Xiph source and preserved-reference manifests |
| quality_holdout_2026_11_18 | Vidyo4 and Boxing Practice acquisition, declared color interpretation, and reference hashes |

Paths in committed manifests are relative to the repository root. Restore media from the documented source or local evidence pack and verify its recorded SHA-256 before reproducing results. Transcoded clips and machine-generated DCVC test configurations stay local.

[Acquisition protocol](../docs/research/protocols/PUBLIC_BENCHMARK_PROTOCOL.md) · [DCVC protocol](../docs/research/protocols/DCVC_BASELINE_PROTOCOL_2026_10_09.md) · [Held-out protocol](../docs/research/protocols/HELDOUT_PROTOCOL_2026_11_12.md)
