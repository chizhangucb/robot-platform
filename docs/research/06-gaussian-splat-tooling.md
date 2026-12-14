# 06: Gaussian splat tooling for "capture to splat"

Date checked: 2026-12-14. Sources: official repos (via `gh api`), LICENSE files, READMEs. Nothing here is from memory.

## Summary

- Safest commercial path: trainer = brush (Apache-2.0, runs on Metal via WebGPU) or gsplat (Apache-2.0, CUDA only). Pose = COLMAP (BSD, has a Homebrew package for macOS).
- Hard no for a possibly commercial platform: original graphdeco-inria trainer (research/evaluation only), MASt3R and DUSt3R (CC BY-NC-SA 4.0).
- OpenSplat runs on Metal but is AGPL-3.0. Fine as a separate CLI we shell out to, risky if linked or modified and distributed.
- GLOMAP is archived and merged into COLMAP, so use COLMAP's global mapper instead.
- VGGT is commercial-ok only with the separate VGGT-1B-Commercial checkpoint (gated form, no military use). Apple silicon support not documented.
- Paid GPU is only needed for CUDA-only things (gsplat, nerfstudio, graphdeco, VGGT as documented). Needs approval first.

## Comparison

| Tool | Role | License (from LICENSE file) | Apple silicon | Last release / push | Formats |
|---|---|---|---|---|---|
| gsplat | trainer lib | Apache-2.0 | CUDA only per README, no Metal/MPS mentioned | v1.5.3 (2025-07-04), pushed 2026-12-03 | COLMAP in; ply out via examples (not verified) |
| nerfstudio (splatfacto) | trainer framework | Apache-2.0 | README requires NVIDIA CUDA | v1.1.5 (2024-11-11), pushed 2025-07-29 | nerfstudio/COLMAP in |
| graphdeco-inria gaussian-splatting | trainer | Inria/MPII custom, research only | CUDA only (README: CUDA GPU, CC 7.0+) | no releases, last commit 2024-10-30, pushed 2025-10-17 | COLMAP / NeRF synthetic in |
| brush | trainer + viewer | Apache-2.0 | Yes, macOS listed, WebGPU stack | v0.3.0 (2025-09-14), pushed 2026-12-11 | COLMAP / nerfstudio in; loads .ply, .compressed.ply |
| OpenSplat | trainer | AGPL-3.0 | Yes, Metal (default on macOS) or CPU | v1.2.2 (2026-09-16), pushed 2026-11-23 | COLMAP/OpenSfM/ODX/OpenMVG/nerfstudio in; .ply .splat .spz .rad out |
| COLMAP | pose solver (SfM) | BSD (new BSD) | macOS via `brew install colmap` | 4.2.1 (2026-09-29), pushed today | database, sparse model |
| GLOMAP | pose solver | BSD-3-Clause | n/a, deprecated | 1.2.0 (2025-10-31), archived | COLMAP db in, sparse out |
| hloc | pose pipeline | Apache-2.0 | not documented | v1.4 (2023-07-20), pushed 2026-11-22 | COLMAP-format output |
| VGGT | feed-forward pose | Meta custom, see below | not documented, README code uses cuda | no releases, pushed 2026-05-19 | exports COLMAP format |
| MASt3R / DUSt3R | feed-forward pose | CC BY-NC-SA 4.0 | README: default device cuda | pushed 2025-06-30 / 2025-09-24 | n/a |
| ARKit poses | pose from phone | Apple SDK terms (not read) | iOS/iPadOS device only | n/a | per-frame transform + intrinsics |
| spz | format lib | MIT | n/a | v3.0.0 (2026-05-05) | .spz, about 10x smaller than .ply |

## Findings

### Trainers

- **gsplat**: Apache-2.0 [LICENSE](https://github.com/nerfstudio-project/gsplat/blob/main/LICENSE). README calls it a "CUDA accelerated rasterization" library, install builds CUDA code. No commercial restriction. Active (pushed 2026-12-03). Needs an NVIDIA GPU, so cloud GPU for us. [README](https://github.com/nerfstudio-project/gsplat)
- **nerfstudio / splatfacto**: Apache-2.0, README says "You must have an NVIDIA video card with CUDA". Last release 2024-11-11, last push 2025-07-29, so slow. Its `ns-process-data` wraps COLMAP, and supports Polycam and Record3D iOS captures. [README](https://github.com/nerfstudio-project/nerfstudio)
- **graphdeco-inria gaussian-splatting**: GitHub reports no SPDX match. LICENSE.md section 3: software may be used "non-commercially", "for research and/or evaluation purposes only"; section 4.3: any other use without prior consent is prohibited. Derivatives must keep that limit (4.2). **Not usable in a commercial product without a separate agreement.** CUDA only. [LICENSE.md](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md)
- **brush**: Apache-2.0. README: macOS/Windows/Linux, AMD/Nvidia/Intel, Android, browser, via WebGPU and the Burn framework. Takes COLMAP or nerfstudio datasets. Best fit for the Apple silicon dev machine. Caveat: v0.3.0 is pre-1.0, and I did not verify the .splat/.spz export list. [README](https://github.com/ArthurBrussee/brush)
- **OpenSplat**: AGPL-3.0. README: fastest on NVIDIA, AMD and Apple (Metal), CPU works at "~100x slower"; on macOS `GPU_RUNTIME` defaults to MPS. Outputs .ply, .splat, .spz or .rad. AGPL network-copyleft means modifying and serving it can force source release; invoking it as an unmodified separate process is the lower-risk pattern (legal review needed, estimate). [README](https://github.com/pierotofy/OpenSplat)
- **3DGS variants**: not individually surveyed. gsplat's README says it reproduces the official method's PSNR/SSIM/LPIPS with up to "4x less GPU memory" and "15% less time" (its own claim, [README](https://github.com/nerfstudio-project/gsplat)). Each variant needs its own license read before adoption.

### Pose solvers

- **COLMAP**: new BSD license, with a note that dependencies are licensed separately and may affect the resulting license. [LICENSE](https://github.com/colmap/colmap/blob/main/LICENSE). Install page lists `brew install colmap` for Mac and says distribution packages do not include CUDA ([install](https://colmap.github.io/install.html)). Page does not say "Apple silicon" explicitly. Brush, OpenSplat and gsplat all read COLMAP output, so it is the common currency.
- **GLOMAP**: BSD-3-Clause, but README says deprecated and migrated into COLMAP as the "global" mapper. Repo archived. Do not wrap it directly. [README](https://github.com/colmap/glomap)
- **hloc**: Apache-2.0. Since v1.3 installing COLMAP is no longer required (pycolmap is enough). It pulls in third-party local feature models as submodules, and each has its own license (not checked). Last release 2023, though repo still gets pushes. [README](https://github.com/cvg/Hierarchical-Localization)
- **VGGT**: Meta's LICENSE.txt prohibits military, warfare, nuclear and ITAR uses, among others. README (2025-07-29 note): code now allows commercial use, but "only the newly released checkpoint VGGT-1B-Commercial" is commercial-licensed; the original checkpoint stays non-commercial; access needs an application form. Has `demo_colmap.py` to export COLMAP format. README sample code uses CUDA; no MPS mention found. [LICENSE](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt), [README](https://github.com/facebookresearch/vggt)
- **MASt3R / DUSt3R**: both LICENSE files say CC BY-NC-SA 4.0. **Non-commercial and share-alike, so avoid.** MASt3R README defaults to `--device cuda`. [MASt3R](https://github.com/naver/mast3r/blob/main/LICENSE), [DUSt3R](https://github.com/naver/dust3r/blob/main/LICENSE)
- **ARKit poses**: ARKit gives per-frame camera transform, intrinsics and tracking state (per Apple docs summary; the doc page itself returned only a title, so this is unverified against the primary page). Not available on macOS, needs a real iPhone/iPad. Skips SfM, but drift and no loop-closure quality guarantees are unknown. Nerfstudio already documents Record3D and Polycam as pose-from-phone routes. [ARCamera](https://developer.apple.com/documentation/arkit/arcamera)

### Formats

- .ply is the lingua franca (loaded by brush, written by OpenSplat).
- .spz: MIT library, "typically around 10x smaller" than .ply. [spz](https://github.com/nianticlabs/spz)
- .splat: written by OpenSplat. Spec not checked.

## Recommendation

- Adapter interface: `PoseSolver` (images in, COLMAP-format sparse model out) and `Trainer` (COLMAP dir in, .ply out), with .spz as an optional compression step.
- v1 on the Mac: COLMAP + brush. Both permissive, both run locally with no paid GPU.
- Cloud GPU option (needs approval first): COLMAP + gsplat, both Apache/BSD.
- Keep OpenSplat as an optional CLI-only adapter, never linked, pending license review.
- Ban list in the adapter docs: graphdeco-inria trainer, MASt3R, DUSt3R, original VGGT checkpoint.
- Treat ARKit and VGGT-Commercial as later pose-solver adapters.

## Still unknown

- Brush export formats (.splat/.spz) and quality vs gsplat on our workspace scenes.
- Whether brush and gsplat's own dependencies (Burn, torch, etc.) carry any restrictive licenses.
- gsplat on Apple silicon: README mentions CUDA only, MPS/Metal status not found.
- VGGT and hloc on Apple silicon (MPS), and VGGT-Commercial approval terms.
- hloc submodule feature-model licenses.
- COLMAP exact Apple silicon support statement, and whether the brew build has GPU acceleration.
- ARKit license terms and the real primary Apple doc content (fetch returned title only).
- Any 3DGS variant license beyond the ones listed.
- .splat format spec.

## Links

- https://github.com/nerfstudio-project/gsplat
- https://github.com/nerfstudio-project/gsplat/blob/main/LICENSE
- https://github.com/nerfstudio-project/nerfstudio
- https://github.com/graphdeco-inria/gaussian-splatting
- https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md
- https://github.com/ArthurBrussee/brush
- https://github.com/pierotofy/OpenSplat
- https://github.com/colmap/colmap
- https://github.com/colmap/colmap/blob/main/LICENSE
- https://colmap.github.io/install.html
- https://github.com/colmap/glomap
- https://github.com/cvg/Hierarchical-Localization
- https://github.com/facebookresearch/vggt
- https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt
- https://github.com/naver/mast3r
- https://github.com/naver/dust3r
- https://github.com/nianticlabs/spz
- https://developer.apple.com/documentation/arkit/arcamera
