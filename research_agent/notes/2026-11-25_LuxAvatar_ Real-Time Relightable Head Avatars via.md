# LuxAvatar: Real-Time Relightable Head Avatars via Causal Neural Shading of 3D Intrinsic Proxies

**Authors:** Yipengjing Sun, Chenyang Wang, Boyao Zhou, Jiapeng Zhu, Ka Leong Cheng, Shengping Zhang
**Published:** 2026-11-25
**PDF:** [https://arxiv.org/pdf/2611.34940v1](https://arxiv.org/pdf/2611.34940v1)
**BibTeX Key:** `sun20262611`

---

### Summary
LuxAvatar is a feed-forward framework designed for real-time, 3D-controllable head avatar animation and relighting from a single portrait. By factorizing synthesis into an animatable 3D intrinsic Gaussian proxy and a causal autoregressive neural shader, it bypasses explicit physically based rendering (PBR) computations to render realistic shading under target illumination. Through a heterogeneous distillation process into a two-step student model, LuxAvatar achieves real-time streaming capability while maintaining state-of-the-art visual fidelity and lighting accuracy.

### Key Contributions
- **Decoupled Architecture**: Combines an animatable 3D intrinsic Gaussian proxy (for geometry/reflectance) with a causal autoregressive neural shader (for lighting/shading).
- **Heterogeneous Distillation**: Distills knowledge from a multi-step bidirectional relighting teacher model into a ultra-fast, two-step causal student model to enable real-time streaming with low latency.
- **Hybrid Relighting Dataset**: Introduces a domain-specific dataset capturing authentic facial dynamics and physically grounded light transport to fine-tune synthesized lighting priors.
- **Real-Time 3D Controllability**: Achieves state-of-the-art real-time performance for single-image avatar animation and relighting with accurate motion control and visual quality.

### Methodology
- **3D Intrinsic Gaussian Proxy**: Disentangles canonical geometry and reflectance attributes, rasterizing deformed 3D Gaussians into view- and motion-consistent PBR buffers.
- **Conditional Neural Shading**: Formulates forward rendering under target illumination as a conditional video diffusion process conditioned on the PBR buffers.
- **Model Acceleration**: Employs heterogeneous distillation from a heavy multi-step teacher to a 2-step causal autoregressive neural shader to drastically reduce decoding and conditioning latency.
- **Domain Fine-Tuning**: Uses a novel hybrid dataset to ground the synthetic diffusion priors in realistic human facial physics and dynamics.

### Potential Applications
- **Real-time Telepresence & Video Conferencing**: Streaming custom interactive avatars with dynamic, context-aware relighting.
- **Virtual and Augmented Reality (VR/AR)**: Low-latency personal head avatars tailored to immersive virtual environments.
- **Gaming & VFX**: Quick digital double creation from a single photo with full 3D motion and relighting control for real-time engines.
