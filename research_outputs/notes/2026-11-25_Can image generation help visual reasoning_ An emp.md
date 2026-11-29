# Can image generation help visual reasoning? An empirical study

**Authors:** Xueyang Yu, Yifan Jing, Taiming Lu, Linrong Cai, Zhipeng Cai, Yunyang Xiong, Gabriel Sarch, Zhuang Liu
**Published:** 2026-11-25
**PDF:** [https://arxiv.org/pdf/2611.34935v1](https://arxiv.org/pdf/2611.34935v1)
**BibTeX Key:** `yu20262611`

---

# Study Note: Can image generation help visual reasoning? An empirical study

## Summary
This paper empirically investigates whether multimodal Large Language Models (VLMs) can improve visual reasoning performance by generating auxiliary helper images ("thinking in images"). The authors evaluate 13 vision-language model and generator pairs across 10 visual reasoning tasks.

## Key Contributions
- Empirical evaluation of "thinking in images" via auxiliary image generation across 13 model-generator combinations and 10 benchmarks.
- Demonstration that auxiliary image generation generally reduces mean accuracy (by 3.7 percentage points across tasks) rather than improving it.
- Analysis of unified models (BAGEL and Janus-Pro-7B) showing accuracy declines on the majority of tasks (8 out of 10).
- Detailed task-level breakdown (e.g., VSTAR, ChartQAPro, MathVista, ERQA) showing conditions where repeated image edits may yield slight gains versus performance drops.

## Methodology
1. The VLM describes a helper image it needs based on the initial prompt/question.
2. An image generator produces the requested helper image.
3. The VLM answers the visual question using both the original and generated images.
4. Systematically benchmarks performance against baseline non-generation approaches and evaluates iterative image editing strategies.

## Potential Applications
- Informing architecture design for multimodal LLMs and visual reasoning agents.
- Guiding decisions on when to use image generation versus intermediate textual chain-of-thought in VLM reasoning tasks.
