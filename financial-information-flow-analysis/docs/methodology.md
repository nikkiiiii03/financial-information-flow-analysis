# Methodology

## Study design

The primary family combines three screens in each of two windows, 2018–2019 and 2020–2021. SPXₜ and GLDₜ denote daily log returns for trading session t. The subscript t−1 denotes the previous session, and the symbol ∣ means “given.” Full-history counts describe the source table and the data preparation stage.

| Screen | Variables | Null of interest |
| --- | --- | --- |
| Same-session mutual information | I(SPXₜ; GLDₜ) | The same-session SPX and GLD returns are independent. |
| SPX → GLD transfer entropy | I(SPXₜ₋₁; GLDₜ ∣ GLDₜ₋₁) | The previous SPX return adds no information about the current GLD return conditional on the previous GLD return. |
| GLD → SPX transfer entropy | I(GLDₜ₋₁; SPXₜ ∣ SPXₜ₋₁) | The previous GLD return adds no information about the current SPX return conditional on the previous SPX return. |

Mutual information is symmetric and can detect linear and nonlinear dependence. Transfer entropy is directional because it conditions on the target's history. Here, each direction uses a source history of one return, a target history of one return and a transfer delay of one session. No history tuple spans a return gap or crosses between study windows.

## Nearest-neighbor estimation

The workflow uses JIDT via JPype. Same-session MI calls `MutualInfoCalculatorMultiVariateKraskov1`. Transfer entropy is estimated by constructing valid history tuples and passing them to `ConditionalMutualInfoCalculatorMultiVariateKraskov1`. Both estimates use natural logarithms and are reported in **nats**. The estimators use KSG Algorithm 1 with four neighbors and JIDT's default max-norm distance. Negative estimates can arise in finite samples and are retained. [JIDT MI calculator](https://github.com/jlizier/jidt/blob/master/java/source/infodynamics/measures/continuous/kraskov/MutualInfoCalculatorMultiVariateKraskov.java) · [JIDT CMI calculator](https://github.com/jlizier/jidt/blob/master/java/source/infodynamics/measures/continuous/kraskov/ConditionalMutualInfoCalculatorMultiVariateKraskov.java)

Each market is standardized separately within each period with the sample standard deviation. A NumPy generator seeded from 5030 adds Gaussian jitter with standard deviation $10^{-8}$ to break ties. JIDT's internal normalization and added noise are disabled, and the calculators use one thread.

The Theiler exclusion window is one session in 2018–2019 and 22 in 2020–2021. The rule takes the larger raw-return autocorrelation cutoff of the two series, floored at one. The cutoff is the lag immediately before the first run of three lags that fall within the diagnostic bounds $\pm 1.96/\sqrt{n_{\mathrm{pairs}}}$, up to lag 30. Squared-return autocorrelations are a volatility diagnostic. The pooled JIDT arrays use compressed observation indices, which can increase exclusions near a block boundary.

## Surrogates and multiplicity

The 1,000 primary permutations per screen shuffle GLD for MI and complete source-history vectors for TE. For TE, the target present and target history remain paired. Each upper-tail Monte Carlo *p*-value uses $(b+1)/(B+1)$, where $b$ counts surrogate estimates at least as large as the observed estimate and $B$ is the permutation count. Holm's step-down adjustment applies to all six primary *p*-values in one family at $\alpha=0.05$.

The primary permutations can destroy serial dependence in the shuffled values. TE shuffles also break associations between source history and target history, limiting the conditional-independence interpretation. A separate sensitivity family uses circular shifts within contiguous blocks, with its own Holm adjustment. Those shifts preserve the cyclic ordering within a block and still depend on temporal homogeneity. Holm adjustment addresses multiplicity. The quality of the statistical inference also depends on the surrogate assumptions.

## Interpretation

The smallest raw *p*-value was 0.023976 for 2018–2019 MI. After adjustment for all six screens it was 0.143856. All six adjusted *p*-values exceeded 0.05. The archived table includes the observed estimates and both *p*-values to six decimals. [Historical primary results](../results/historical_primary.csv)

Period and direction differences are descriptive. The study has about 500 observations per window, volatility varies over time, and the two-series design leaves common market drivers unmodeled. The exploratory workflow examines different neighbor counts, exclusion windows, delays and history lengths. JIDT's `MAX_CORR_AIS` selects histories on each period's longest contiguous block, then TE is estimated over valid tuples from all of its blocks. Exploratory estimates sit outside the primary testing family.

## References

- Alexander Kraskov, Harald Stögbauer and Peter Grassberger (2004), [Estimating mutual information](https://doi.org/10.1103/PhysRevE.69.066138).
- Thomas Schreiber (2000), [Measuring information transfer](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.85.461).
- Joseph T. Lizier (2014), [JIDT](https://doi.org/10.3389/frobt.2014.00011).
- Belinda Phipson and Gordon K. Smyth (2010), [Permutation p-values should never be zero](https://pubmed.ncbi.nlm.nih.gov/21044043/).
- Sture Holm (1979), [A simple sequentially rejective multiple test procedure](https://www.jstor.org/stable/4615733).
