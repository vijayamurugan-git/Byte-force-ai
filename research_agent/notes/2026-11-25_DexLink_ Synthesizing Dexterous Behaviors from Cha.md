# DexLink: Synthesizing Dexterous Behaviors from Chained Hand-object Poses

**Authors:** Meenal Parakh, Deep Patel, Beining Han, Jia Deng
**Published:** 2026-11-25
**PDF:** [https://arxiv.org/pdf/2611.34936v1](https://arxiv.org/pdf/2611.34936v1)
**BibTeX Key:** `parakh20262611`

---

### Summary
**DexLink** is a simulation-based framework designed to synthesize diverse dexterous manipulation policies without relying on object-specific human demonstrations or generic, hard-to-control reward functions. By retargeting modular, reusable hand-object interaction templates to specific objects and chaining them into reference trajectories, DexLink uses residual reinforcement learning to produce robust closed-loop policies. The method enables fine-grained control across single-hand, bimanual, articulated, and dynamic tasks, achieving zero-shot transfer from simulation to reality.

### Key Contributions
- **Template-Based Synthesis**: Proposes a modular approach that uses sparse, reusable hand-object interaction templates to synthesize complex manipulation tasks without object-specific human demonstrations.
- **Spatial Relationship Preserving Retargeting**: Introduces an optimization technique that retargets static templates across different object scales, instances, and categories while preserving spatial hand-object relationships.
- **Residual RL Refinement**: Combines chained keyframe pose trajectories with residual reinforcement learning to convert approximate reference paths into smooth, closed-loop simulation policies.
- **Broad Task Versatility & Sim-to-Real**: Demonstrates strong performance matching dense reference-tracking methods across single-hand, bimanual, articulated, and dynamic setups, with promising zero-shot physical deployment.

### Methodology
1. **Interaction Templates**: Defines sparse key task waypoints representing target hand-object poses.
2. **Pose Retargeting Optimization**: Maps static templates onto target objects, maintaining critical relative spatial constraints across varying object sizes and geometries.
3. **Trajectory Chaining**: Links the retargeted static keyposes sequentially to form an approximate reference trajectory.
4. **Policy Learning via Residual RL**: Uses residual reinforcement learning in physics simulation to refine the reference trajectory into an execution-ready, closed-loop policy capable of coping with dynamics and perturbations.

### Potential Applications
- **Robotic Dexterous Manipulation**: Controlling high-DoF robotic hands for intricate assembly, tool handling, and object manipulation.
- **Bimanual & Assistive Robotics**: Scaling execution to two-handed or articulated tasks in unstructured home or industrial environments.
- **Data-Efficient Policy Generation**: Rapidly generating control policies for new objects and tasks without time-consuming human data collection.
