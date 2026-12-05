# Changelog

## 0.1.0 — scaffold (2026-12-05)

- Verified native-support verdict for every published AtomicChat build
  (HTTP-Range header probes + gufo@ea6831f gate reading): AD-Q6_K and Q8_0
  are native; AD-Q4_K_M/AD-Q5_K_M are blocked upstream (in-tree probe
  claims them, PLE binder rejects Q5_0/Q5_1, no module failover); the IQ
  ladder (AD-IQ2_XXS/IQ2_XS/IQ3_S/IQ4_XS) is this module's claim surface.
- `q435b/format.hpp`: flavor geometry (IQ2_XXS 256/66, IQ2_XS 256/74,
  IQ2_S 256/82, IQ3_XXS 256/98, IQ3_S 256/110, IQ4_XS 256/136, Q4_0 32/18,
  Q4_1 32/20, Q5_0 32/22, Q5_1 32/24) + FlavorState seam.
- `q435b/probe.{hpp,cpp}`: claim predicate mirroring the in-tree probe's
  gate structure; claims on IQ trunk-expert encodings only.
- Manifest, host-dependent cmake shape, guarded build script (memory guard
  loop, -j4 cap, nice 19, preflight for the unwritten sources).
- TODO.md: file-by-file implementation plan (binder, weight source,
  stages, routed IQ kernels, MTP extension, upstream PLE patch).

Nothing built, installed or run yet. No matrix cell is "tested".
