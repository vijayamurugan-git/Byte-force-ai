# Sliding-Window Detection of Hidden Regimes under Stochastic Switching

**Authors:** Arina Pambukyan, Hayk Nersisyan
**Published:** 2026-11-25
**PDF:** [https://arxiv.org/pdf/2611.34905v1](https://arxiv.org/pdf/2611.34905v1)
**BibTeX Key:** `pambukyan20262611`

---

# Research Paper Analysis: Sliding-Window Detection of Hidden Regimes under Stochastic Switching

**Authors:** Arina Pambukyan, Hayk Nersisyan  
**Date:** November 25, 2026  

---

## 1. Summary
This paper analyzes the trade-off inherent in using sliding-window moving average estimators to detect hidden regimes in stochastic switching processes (e.g., Hidden Markov Models). A longer window filters out noise but increases the probability of capturing a regime switch. The authors provide exact mathematical characterizations of the classification error induced by switches inside a window. Notably, they prove that for stochastically ordered observations or Markovian switching, a window containing a net change in regime results in misclassification with probability exactly $1/2$. Building on this, the authors establish sharp upper bounds for error rates, derive asymptotically optimal window lengths for Gaussian noise, compare simple moving averages against Bayes optimal error rates, and propose alternative weighting schemes (EWMA and two-block weights) that achieve or approximate the Bayes error rate.

---

## 2. Key Contributions
* **Exact Switch Error Probability ($1/2$ Rule):** Proves that under stochastically ordered distributions (or Markov switching using time-reversal properties), any window whose initial and current regimes differ yields a misclassification probability of exactly $1/2$.
* **Universal Error Upper Bounds:** Establishes a sharp error bound of $\bar P(m) + \bar s(m-1)/2$, where $\bar P(m)$ is the single-regime stationary error and $\bar s$ is the switch rate.
* **Asymptotic Efficiency & Comparison to Bayes Error:** Derives explicit formulas for the optimal window length $m$ under Gaussian noise. Demonstrates that simple sliding windows yield an asymptotic optimal error equal to twice the Bayes error ($2 \times \text{Bayes error}$).
* **Improved Estimators:** Shows that Exponentially Weighted Moving Averages (EWMA) reduce the gap to $\le 2\log 2 \approx 1.39$ times the Bayes error, while a two-block weighting scheme adapted to the switch rate fully matches the Bayes error rate.
* **Generalizations:** Extends analysis to $\ge 3$ regimes (governed by regime mean geometry) and to Markov-modulated random walks on bounded lattices (distinguishing holding vs. bouncing boundary dynamics).

---

## 3. Methodology
* **Decoder Model:** Nearest-mean classification applied to the unweighted or weighted average of the $m$ most recent observations.
* **Probabilistic Analysis:** Utilization of time-reversal properties of stationary Markov chains to evaluate internal switch costs invariant to the number of intermediate switches.
* **Asymptotics & Large Deviations:** Application of Chernoff exponents ($I$) to model single-regime tail probabilities and optimize window size as switching rates vanish ($\bar s \to 0$).
* **Comparative Estimator Analysis:** Comparative evaluation of simple sliding windows, EWMA, and customized two-block window decoders against the theoretical Bayes limit.

---

## 4. Potential Applications
* **Financial Time Series & Algorithmic Trading:** Real-time identification of market regime changes (e.g., volatility clusters, bull/bear trends) under compute constraints.
* **Edge & Embedded Signal Processing:** Low-latency, low-memory state estimation in IoT devices or sensors where full HMM filtering (e.g., Viterbi/Forward-Backward) is computationally prohibitive.
* **Industrial Quality Control & Fault Detection:** Rapid detection of operational phase changes or sensor degradations in manufacturing systems.
* **Wireless Communications:** Adaptive channel state estimation under stochastic fading and switching regimes.

---

**Critic:** Novelty: 8/10. The paper offers elegant theoretical insights by establishing the exact $1/2$ switch error rule and deriving explicit optimal window scaling against the Bayes rate, though its performance guarantees rely strongly on ideal Gaussian noise and well-behaved stochastic ordering assumptions that may fail under heavy-tailed real-world dynamics.

