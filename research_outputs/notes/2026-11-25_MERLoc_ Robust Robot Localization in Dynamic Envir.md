# MERLoc: Robust Robot Localization in Dynamic Environments with Pose-Based Retrieval over 3D Gaussian Splatting References

**Authors:** Michael Baumgartner, Dario Mylonopoulos, Sammy Christen, Markus Gross, Moritz Bacher
**Published:** 2026-11-25
**PDF:** [https://arxiv.org/pdf/2611.34932v1](https://arxiv.org/pdf/2611.34932v1)
**BibTeX Key:** `baumgartner20262611`

---

# Study Notes: MERLoc: Robust Robot Localization in Dynamic Environments with Pose-Based Retrieval over 3D Gaussian Splatting References

## Summary
This paper introduces **MERLoc**, a spatial reference memory framework for autonomous robotic agents operating in dynamic, changing environments. Traditional robot localization relying on visual appearance retrieval fails when humans move or objects are rearranged. MERLoc converts a 3D Gaussian Splatting (3DGS) metric scan into a dense **Functional Reference Memory**, using pose-based spatial retrieval rather than appearance matching to robustly localize agents despite visual scene modifications.

## Key Contributions
- **Functional Reference Memory**: Transforms a metric 3D Gaussian Splatting scan into rendered offline reference views pre-encoded for off-the-shelf localizers.
- **Pose-Based Retrieval Strategy**: Replaces appearance-based image retrieval with spatial proximity and viewing direction selection, bypassing visual ambiguities caused by moving people or rearranged furniture.
- **Real-Time Onboard Execution**: Runs onboard a Jetson Orin NX edge computing platform at 5 Hz, enabling real-time navigation policies in dynamic real-world environments.

## Methodology
- **Offline Memory Generation**: Samples reference views densely across the robot's navigable space tailored to sensor morphology, rendering them from a single metric 3DGS scan.
- **Pre-encoding**: Pre-computes representations to remove the reference encoder from the inference loop, ensuring low latency.
- **Pose-based Reference Retrieval**: Queries reference frames based on estimated pose prior and camera orientation rather than feature appearance matching.
- **Evaluation**: Tested across classical and learned localizers on dynamic simulated/real datasets, reducing position RMSE by 15-60%.

## Potential Applications
- Spatial memory and localization for mobile service robots in human environments (e.g., hospitals, warehouses, homes).
- Persistent spatial maps for autonomous navigation under dynamic lighting and object movement.
- Efficient memory representation for edge-deployed autonomous agents.

