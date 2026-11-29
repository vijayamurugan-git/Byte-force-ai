# Tracking Any Point with Agentic Visual Reasoning

**Authors:** Xuweiyi Chen, Jin Yao, Linzhan Mou, Lei Gong, Di Liu, Cheng Zhang, Ziqiao Ma, Sihan Xu, Adam W. Harley, Shengyi Qian, Zezhou Cheng
**Published:** 2026-11-25
**PDF:** [https://arxiv.org/pdf/2611.34943v1](https://arxiv.org/pdf/2611.34943v1)
**BibTeX Key:** `chen20262611`

---

# Study Note: Tracking Any Point with Agentic Visual Reasoning

## Summary
This paper introduces **AgenTAP**, a Vision-Language Model (VLM)-based agent that performs pixel-level point tracking and visibility prediction through active visual reasoning over long videos, surpassing domain-specific expert vision models without fine-tuning.

## Key Contributions
- **AgenTAP Agent**: Enables zero-shot agentic visual reasoning for point correspondence and trajectory tracking.
- Autonomous inspection & verification loop: The agent chooses what region/frame to inspect, verifies point identity, and iteratively refines spatial coordinates and visibility status.
- **EgoTAP-4D Dataset**: Construction of a 3D point trajectory dataset from long real-world egocentric videos by re-identifying points after disappearance and reconnecting fragmented tracks.
- SOTA performance with GPT-6 Astra, surpassing expert vision models in point localization and visibility prediction without visual-correspondence specific fine-tuning.

## Methodology
1. The agent starts with an initial coordinate estimate for a surface point.
2. It autonomously determines inspection steps and collects visual evidence across video frames.
3. Uses evidence verification to refine coordinate predictions and point visibility.
4. Integrates predictions into dataset creation (EgoTAP-4D) to enhance downstream 3D tracking models like D4RT.

## Potential Applications
- Egocentric 3D vision, video object tracking, and robotic manipulation.
- Expanding VLM agentic capabilities to fine-grained spatial and physical tracking tasks.
