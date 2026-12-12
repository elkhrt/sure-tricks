# Computer Bridge & Imperfect-Information Search: A Literature Survey

*Context: Prepared for the **Sure Tricks** bridge analyzer (`/Users/elkhrt/dev/sure-tricks`), mapping 30 years of computer-bridge AI, double-dummy search, and formal verification (CEGIS/CEGAR/Double Oracle) directly onto our Rust/WASM engine.*

---

## 1. Executive Summary & Where Our Project Sits

Computer bridge splits into two classic problems:
1. **Double-Dummy (DD) Solving** (perfect information, all 52 cards visible) — effectively solved in milliseconds by Partition Search + domain-specific bounds (Ginsberg 1996; Haglund's DDS).
2. **Single-Dummy (SD) Card Play & Defense** (imperfect information, 26+ cards hidden) — still an active research frontier because determinization/sampling suffers from **strategy fusion** and **non-locality**, while exact imperfect-information search explodes combinatorially on 52 cards ($\binom{26}{13} = 10{,}400{,}600$ layouts).

Our codebase (`crates/engine`) occupies a distinctive point in this design space:
* Instead of sampling upfront (PIMC, $\alpha\mu$) or propagating full Binary Decision Diagrams (BDDs) inside the game tree (Ginsberg 2001), we use a **zero-allocation lazy symbolic `State`** (`pinned`/`floating` bitboards + `[u64; 5]` `ShapeSet` + compile-time `SUIT_HCP` / `SUIT_HCP_COUNT` tables).
* That lazy symbolic engine powers:
  * **Exact Sure Tricks** (`solver.rs`) with DDS-style Winning-Ranks Partition Search (`tt.rs`).
  * **Exact Branch-and-Bound Dominance & Counterexample Construction** (`dominance.rs`).
  * **Top-Down CEGAR-Style Exact Region Specification** (`spec.rs`) with exact combinatorial probabilities (`count.rs`).
  * **Adaptive Counterexample-Guided Inductive Synthesis (CEGIS)** (`cegis.rs`), combining a fast concrete-deal DD solver (`dd.rs`) with our lazy engine as a defense-only refutation oracle.

While each building block is well-established, wiring a **lazy symbolic bridge constraint engine (with exact shapes and HCP)** as the **counterexample oracle inside a CEGIS loop** for full 4-suit deals does not appear in the standard computer-bridge literature.

---

## 2. Double-Dummy Search & Pruning

### 2.1 Partition Search — Ginsberg (1996)
* **Citation:** Matthew L. Ginsberg, *"Partition Search"*, AAAI-96 (1996).
* **Core Idea:** Standard transposition tables cache results for *exact* card states. Partition Search records which card ranks actually mattered in a subtree's proof, caching the result for an entire **equivalence class (partition)** of hands (e.g., all spot-card permutations below the winning threshold).
* **Impact:** 5×–20× node reduction; became the foundation of GIB and every modern double-dummy solver.
* **In our codebase:** Implemented as DDS-style relative-rank `rel_k` + `min_rank` propagation in `tt.rs` and `dd.rs`.

### 2.2 Fast Double-Dummy Architecture — Chang (1996) & Bo Haglund's DDS
* **Citations:**
  * Ming-Sheng Chang, *"Building a Fast Double-Dummy Bridge Solver"* (1996).
  * Bo Haglund & Soren Hein, **DDS (Double Dummy Solver)** — open-source C++ industry standard (`dds-bridge/dds`).
* **Core Techniques:**
  * **Relative Ranks & Touching-Card Equivalence:** Collapsing adjacent ranks within a single hand into one representative move.
  * **`QuickTricks` & `LaterTricks`:** Sound $O(1)$ lower bounds for both the leading side (immediate cashers, entries, ruffs, cross-ruffs) and the *non-leading* side (unconditional top trumps, NT cashers when opponents hold all top cards).
  * **Winning-Ranks TT (`WinMask`):** Streamlined Partition Search storing a prefix/suffix mask of relevant relative ranks per suit, grouped into multi-slot buckets indexed by hand suit lengths.
  * **Zero-Window Alpha-Beta + Move Ordering (`WeightAlloc`):** Never searches wide `[0, 13]` windows; relies heavily on trick-position move ordering (cashers before ruffs, 2nd hand low, 3rd hand smart duck/high, 4th hand cheapest win/duck).
* **In our codebase:** `quick_tricks.rs` adapts `QuickTricks` (including ruffs and cross-ruffs) to lazy `ShapeSet` + HCP states; `dd.rs` implements a dedicated 32-byte 2-bit Partition TT concrete DD solver.

---

## 3. Single-Dummy & Imperfect-Information Bridge Search

### 3.1 Perfect Information Monte Carlo (PIMC) — Levy (1989) & Ginsberg (1998–2001)
* **Citation:** Matthew L. Ginsberg, *"GIB: Steps Toward an Expert-Level Bridge-Playing Program"*, IJCAI-99 (1999); *"GIB: Imperfect Information in a Computationally Challenging Game"*, JAIR Vol. 14, pp. 303–358 (2001).
* **Core Idea:** Sample $K$ (e.g., 20–100) concrete layouts consistent with bidding and play, solve each independently with double-dummy for every candidate move $c$, and choose $\arg\max_c \frac{1}{K}\sum_i f(\text{DD}(L_i, c))$.
* **Strengths:** Fast (~100–300 ms for 13 cards), handles arbitrary payoff functions $f(t)$ (IMPs, Matchpoints), already plays strong expert bridge on ~85–90% of deals.
* **Known Pathologies (Frank & Basin 1998):**
  1. **Strategy Fusion:** Assumes declarer magically knows which world $L_i$ they are in after trick 1, overvaluing two-way guesses and undervaluing safety plays, discovery plays, and combining chances.
  2. **Non-Locality:** Ignores cross-world coordination (e.g., defense choosing a play that looks identical across two worlds to keep declarer guessing).
  3. **Spot-Card Fingerprinting (in naive belief search):** Sampling a small finite $K$ can accidentally distinguish two layouts via irrelevant spot cards (`♠4` vs `♠3`).

### 3.2 Vector Minimaxing & Payoff-Reduction Minimaxing — Frank, Basin & Bundy (1998–2001)
* **Citations:**
  * Ian Frank & David A. Basin, *"Search in Games with Incomplete Information: A Case Study Using Bridge Card Play"*, *Artificial Intelligence* (AIJ), Vol. 100(1–2), pp. 87–123 (1998).
  * Ian Frank & David A. Basin, *"A Theoretical and Empirical Investigation of Search in Imperfect Information Games"*, *Theoretical Computer Science*, Vol. 252(1–2), pp. 217–256 (2001).
  * Ian Frank, Alan Bundy & Toby Walsh, *"Combining Knowledge and Search to Solve Single-Suit Bridge"* (FINESSE).
* **Core Idea:** Formalized one-sided imperfect-information bridge card play, proved why standard minimax fails (strategy fusion + non-locality), and introduced **Vector Minimaxing** (propagating payoff vectors across worlds) and **Payoff-Reduction Minimaxing (PRM)** to mitigate non-locality.

### 3.3 BDD Distributive-Lattice Search — Ginsberg (2001)
* **Citation:** Matthew L. Ginsberg, *JAIR* Vol. 14, pp. 303–358 (2001) (Single-Dummy Endgame section).
* **Core Idea:** Generalized alpha-beta pruning from total orders to **distributive lattices of layout sets**, representing arbitrary sets of winning layouts (including disjunctions like `♠Q ∈ E OR ♥ 3-3`) as **Binary Decision Diagrams (BDDs)** using Jørn Lind-Nielsen's **BuDDy** package.
* **Scaling:** Scaled exact single-dummy endgame solving from ~16-card endings (4 cards/hand) to **~32-card endings (8 cards/hand)**, where BDD size eventually blows up—especially if complex arithmetic constraints like HCP sums are encoded into boolean card variables.
* **Comparison to our approach:** We keep the *inner* search BDD-free (`ShapeSet` + `SUIT_HCP` bitmasks at ~8–16M nodes/sec) and handle disjunctions *outside* via top-down priority-queue region splitting (`spec.rs`) and adaptive CEGIS (`cegis.rs`), allowing native $O(1)$ HCP and shape constraints and constrained 13-card solves (e.g., Helgemo's 7♠ in 50–70 ms).

### 3.4 Recursive Monte Carlo Search (RecPIMC) — Furtak & Buro (2013)
* **Citation:** Timothy Furtak & Michael Buro, *"Recursive Monte Carlo Search for Imperfect Information Games"*, AAAI-13 / CIG (2013).
* **Core Idea:** Replaces single-ply DD leaf evaluations in PIMC with recursive imperfect-information playouts/searches, reducing strategy fusion in trick-taking games (originally demonstrated in Skat, later adapted to Bridge).

### 3.5 $\alpha\mu$ (Alpha-Mu) Search — Cazenave & Ventos (2019–2020)
* **Citation:** Tristan Cazenave & Véronique Ventos, *"The $\alpha\mu$ Search Algorithm for the Game of Bridge"*, arXiv:1911.07960 (2019) / ECAI (2020).
* **Core Idea:** An anytime imperfect-information search algorithm assuming omniscient defense over a fixed sampled set of $K$ worlds:
  * Returns a **Pareto front of outcome vectors** $(v_1, \dots, v_K)$ (for binary make/fail, a `Vec<u64>` of world bitmasks).
  * MAX (declarer) commits to one move across all worlds (union of Pareto fronts, pruning dominated masks); MIN (defense) combines Pareto fronts component-wise across worlds.
  * Searches $M$ declarer moves deep ($M = 1\text{–}3$) before falling back to DD at the leaves, using DD upper bounds for exact $\alpha\mu$ pruning.
* **Impact:** Fixes strategy fusion and non-locality on critical early tricks while staying fast enough for 13-card bridge; $M = 2$ significantly outperformed pure PIMC bots (WBridge5).
* **Connection to our engine:** Sure Tricks is the special case of $\alpha\mu$ testing only the all-ones vector $(1, \dots, 1)$. Our `cegis.rs` Phase A uses the exact `u64` world-mask structure of $\alpha\mu$, while replacing upfront random sampling with adaptive counterexample world generation.

### 3.6 Single-Suit Solvers — SuitPlay
* **Author:** Jeroen Warmerdam (*SuitPlay*).
* **Core Idea:** Exhaustively enumerates all equivalence-collapsed layouts in a single suit (typically dozens to a few hundred), weights them by vacant-places probabilities, and solves the exact conditional play tree for maximum probability of making $T$ tricks (or maximum expected tricks).
* **Limitation:** Does not generalize directly to 4-suit deals (10.4M layouts) with cross-suit entries, ruffs, squeezes, or HCP constraints.

---

## 4. Modern Neural & Hybrid Bridge Engines

### 4.1 BEN (Bridge ENgine) — Dali & Aagaard
* **Repositories:**
  * Original: https://github.com/lorserker/ben (Lorand Dali)
  * Actively maintained fork: https://github.com/ThorvaldAagaard/ben (Thorvald Aagaard)
* **Core Idea:** Combines deep neural networks (for bidding, opening leads, and card-play priors/inference) with Bo Haglund's DDS and PIMC sampling. Demonstrates that strong bidding/play belief weights + fast DD/PIMC already produce formidable bridge play (used in BBO/IntoBridge robot ecosystems).

### 4.2 NooK — NukkAI (2022)
* **Milestone:** Defeated 8 human world bridge champions in Paris (March 2022) in declarer card-play.
* **Core Idea:** Hybrid neuro-symbolic architecture combining explicit bridge rules/background knowledge, neural networks for belief/prior estimation, and $\alpha\mu$ search—notably emphasizing explainability and avoiding pure brute-force RL.

### 4.3 Why Defense Is Fundamentally Harder Than Declarer Play
In declarer play, North and South share one brain. In defense:
1. **3-way hidden information:** West sees West + Dummy, while both East (Partner) and South (Declarer) are hidden—and East does not see West's hand.
2. **Opening leads** hide 3 full hands (Dummy isn't down yet).
3. **Partnership signaling:** Plain PIMC assumes partner plays double-dummy after your card, so it neither sends attitude/count/suit-preference signals nor penalizes plays partner cannot read. Strong defense requires either explicit convention-aware belief re-weighting + signaling tie-breakers, or neural priors trained on human/expert play (as in BEN).

---

## 5. Formal Methods & Game-Theoretic Synthesis

### 5.1 CEGIS — Solar-Lezama et al. (2006)
* **Citation:** Armando Solar-Lezama et al., *"Combinatorial Sketching for Finite Programs"*, ASPLOS (2006).
* **Core Idea:** **Counterexample-Guided Inductive Synthesis** alternates between a **Synthesizer** (finding a candidate solution working on a small finite set of examples $W$) and a **Verifier** (checking the candidate against the entire input space $\mathcal{L}$ and returning a counterexample $L_{\text{new}}$ if it fails).
* **In our codebase (`cegis.rs`):** Synthesizer = finite-world belief solver (`solve_finite_worlds` + `DdSolver`); Verifier = defense-only lazy refutation oracle over `State` (declarer branching factor = 1).

### 5.2 CEGAR — Clarke et al. (2000)
* **Citation:** Edmund M. Clarke et al., *"Counterexample-Guided Abstraction Refinement"*, CAV (2000).
* **Core Idea:** Start with a coarse abstract state space; whenever an abstract region is neither provably safe nor provably unsafe, split/refine the abstraction along the feature responsible for the spurious counterexample.
* **In our codebase (`spec.rs`, `dominance.rs`):** Starts with a single symbolic `State`, classifies leaves via `can_make` (`WIN`) and `can_ever_make` (`LOSE`), and splits `MIXED` regions on the highest-priority floating honor/card (prioritizing largest `count_layouts` mass first).

### 5.3 Extensive-Form Double Oracle (XDO) — Bošanský et al. (2014)
* **Citation:** Branislav Bošanský, Christopher Kiekintveld, Viliam Lisý & Michal Pěchouček, *"An Exact Double-Oracle Algorithm for Zero-Sum Extensive-Form Games with Imperfect Information"*, *JAIR* Vol. 51, pp. 829–866 (2014).
* **Core Idea:** Computes exact equilibria in large zero-sum imperfect-information games by iteratively solving a small restricted subgame and calling a best-response oracle to add missing strategies/sequences. Closely analogous in structure to our adaptive world-generation loop.

---

## 6. Comparative Summary & Concrete Next Steps for `sure-tricks`

| Method | Strategy Fusion? | Native HCP / Shapes? | Exact Probabilities? | Full 13-Card Speed | Role in `sure-tricks` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **SuitPlay** (enumeration) | None | Single suit only | Yes | N/A (1 suit) | Inspiration for safety plays |
| **PIMC** (GIB / BEN) | Yes | Via sampler | Sampled | Very fast (~0.2s) | Fast v1 single-dummy baseline |
| **Ginsberg BDD Lattice** (2001) | None | Hard in raw BDD | Yes | Up to ~8c/hand | Conceptual ancestor of `spec.rs` |
| **$\alpha\mu$ Search** (2019) | None (depth $M$) | Via sampler | Sampled | Fast (~0.3–1s) | Phase A Pareto search for EV play |
| **Our Lazy Engine** (`solver.rs`) | None | **Native $O(1)$** | Worst-case only | Fast w/ tight constraints | Core Sure Tricks & Refutation Oracle |
| **Our CEGIS** (`cegis.rs`) | None | **Native $O(1)$** | Exact proof set | Scales with `dd.rs` speed | Adaptive 13-card Sure Tricks |
| **Our Spec Splitter** (`spec.rs`) | None | **Native $O(1)$** | **Exact `[min%, max%]`** | Anytime (`max_splits`) | Exact human-readable winning conditions |

### Key Engineering Takeaways for Next Steps
1. **Single-world `dd.rs` speed is the universal multiplier:** Optimizing `dd.rs` (`LaterTricks`, 8-way Partition TT, DDS-calibrated move ordering) directly accelerates **CEGIS**, **PIMC**, **$\alpha\mu$**, and **Dominance** simultaneously.
2. **Exact Sampler (`sampler.rs`) + `dd.rs` unlocks full 13-card EV play:** Our existing `count.rs` (`SUIT_HCP_COUNT`) already gives us stall-free exact sampling for both Declarer and Defender modes.
3. **Hybridizing $\alpha\mu$ with `spec.rs`:** Use adaptive $\alpha\mu$ to discover the 2–3 non-dominated candidate lines $S_1, S_2, \dots$, then run `spec.rs` on each to show exact human-readable winning conditions and exact probabilities—zero strategy fusion and zero sampling error.
