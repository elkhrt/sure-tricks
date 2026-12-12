# Exact Single-Dummy & CEGAR Design (`exact_sd.rs`)

*Module:* `/Users/elkhrt/dev/sure-tricks/crates/engine/src/exact_sd.rs`  
*Goal:* A **100% mathematically rigorous**, zero-strategy-fusion, zero-sampling single-dummy solver in Rust, structured in three verified layers.

---

## 1. Core Data Structures

### 1.1 Dynamic `WorldBitSet`
No fixed 256-layout cap—a compact dynamic bitset (`words: Vec<u64>`) supporting arbitrary numbers of equivalence-collapsed weighted layouts (typically 10–4,000 in Layer 1, and 1–64 in Layer 3 CEGAR):
* Bitwise ops: `and`, `or`, `union_complement(universe, mask)`, `is_subset_of`, `count_ones`, `iter_ones`.
* Exact weighted sum: `weight(&self, weights: &[u128]) -> u128`.

### 1.2 Immutable, Total `Strategy` Tree
```rust
pub enum Strategy {
    /// Terminal win (`tricks_ns >= target`).
    TerminalWin,
    /// Explicit surrender / unreachable branch (evaluates to LOSE).
    Fail,
    /// Declarer plays `card` (must be legal), then continues with `next`.
    DeclarerPlay { card: Card, next: Box<Strategy> },
    /// Defender turn: maps observed defense card `d` to a continuation,
    /// with an explicit `default` fallback so `Strategy` is ALWAYS total.
    DefenseBranch {
        branches: Vec<(Card, Strategy)>,
        default: Box<Strategy>,
    },
}
```
**Soundness Invariant:** During `evaluate_strategy(S, R_0, T)`, `S` is strictly **immutable** and **total** (never mutates per region, never calls unconstrained `Solver::can_make` on off-tree deviations). Every split region executes the exact same strategy tree `S`, guaranteeing **zero strategy fusion**.

---

## 2. Layer 1 — Exact Weighted Equivalence-Collapsed Single-Dummy Solver

### 2.1 Equivalence-Collapsed Layout Enumeration (`enumerate_weighted_worlds`)
Given `(state, ctx)`:
1. In each suit `s`, partition `state.floating[s]` into **indistinguishable runs** (adjacent ranks with no N/S or pinned card between them, and identical HCP value when `hcp_active`).
2. Enumerate the count `k_g` of cards East takes from each run `g`, weighting each equivalence class by $\prod_g \binom{|g|}{k_g}$.
3. Filter by `state.valid_shapes` and `[need_min_hcp, need_max_hcp]`.
4. **Exactness invariant:** $\sum_i w_i == \text{count\_layouts}(\text{state}, \text{ctx})$.
5. Automatically eliminates spot-card fingerprinting and shrinks 6–8 card endgames by 5×–30× with zero approximation.

### 2.2 Exact Pareto MAX / MIN Equations (`pareto_search`)
Returns `Vec<WorldBitSet>` — the Pareto front of maximal subsets $U \subseteq \text{universe}$ that a single declarer strategy can guarantee against omniscient defense:
* **Base cases:**
  * `tricks_ns >= target` $\implies \{\text{universe}\}$
  * `tricks_ns + rem < target` $\implies \{\emptyset\}$
  * `universe.count_ones() == 1` (single world $i$ left!) $\implies$ delegate directly to our fast `DdSolver::can_make(&dd_i, target)` (100% exact, zero strategy fusion).
* **Declarer (MAX) node:**
  $$\mathcal{F}(\text{state}) = \text{ParetoMax}\!\left(\bigcup_{c \in \text{legal}} \mathcal{F}(\text{after } c)\right)$$
  Early exit if `universe` itself is achieved.
* **Defender (MIN) node:**
  For each legal defense card $d$ (with per-world touching-rank collapsing), let $\text{sub\_u}_d = \{i \in \text{universe} \mid d \text{ legal in world } i\}$ and $\mathcal{F}_d = \text{pareto\_search}(\text{after } d, \text{sub\_u}_d)$:
  $$\mathcal{F}(\text{state}) = \text{ParetoMax}\!\left\{\bigcap_{d} \Big(U_d \cup (\text{universe} \setminus \text{sub\_u}_d)\Big) \;\middle|\; U_d \in \mathcal{F}_d\right\}$$
  Pruning dominated sets after each defense card $d$ keeps intermediate fronts tiny.
* **Global optimum:** $V^*(R_0, T) = \max_{U \in \mathcal{F}} U.\text{weight}(\&w)$.

### 2.3 Total `Strategy` Tree Extraction (`extract_strategy_for_set`)
Once the optimal winning subset $U^* \in \mathcal{F}$ is chosen, reconstruct the exact total `Strategy` tree $S^*$ for $U^*$ (walking down to `TerminalWin` even inside single-world `DdSolver` leaves so $S^*$ is completely self-contained and total).

---

## 3. Layer 2 — 100% Rigorous `evaluate_strategy(S, R_0, T)`

Given any immutable, total `Strategy` $S$ and arbitrary symbolic `State` $R_0$ (including 13-card deals with 10.4M layouts):
1. Maintain a max-heap of `MIXED` regions ordered by `count_layouts(R)`.
2. For each popped region $R$:
   * **Defense-Only Lazy Refutation Oracle (`defense_can_beat(S, R, T)`):**
     * Declarer is strictly locked to $S$ (branching factor = 1!).
     * Defense explores legal moves in lazy `State` $R$.
     * If no refutation exists $\implies$ $R$ is **100% certified `WIN`**.
     * If a refutation exists $\implies$ reconstructs a concrete `lose_witness` from the defense path + `extract_witness_layout`.
   * **Optimistic Check (`can_strategy_ever_win(S, R, T)`):**
     * Declarer locked to $S$, defense uses `guaranteed_pinned` MIN / `floating` MAX.
     * If `false` $\implies$ $R$ is **100% certified `LOSE`**.
   * **Fast Concrete Witness Pre-Check:**
     * Run `strategy_wins_concrete(S, L, T)` on 1–2 diverse witnesses in $R$ (branching factor 1 for declarer!) to quickly get `win_witness` / `lose_witness`.
   * **Refutation-Guided Split (`MIXED`):**
     * Split $R$ into two pairwise-disjoint sub-regions on a disagreeing honor (`CardHolder`) or `EastSuitLenRange` separating `win_witness` from `lose_witness`.
3. **Guaranteed Invariants:**
   * `win_layouts + lose_layouts + unknown_layouts == total_layouts`
   * `win_layouts <= V(S) <= win_layouts + unknown_layouts` (exact when `unknown_layouts == 0`).

---

## 4. Layer 3 — CEGAR-Guided Weighted-Region Single-Dummy (`cegar_single_dummy`)

Bridges Layer 1 and Layer 2 to larger deals without enumerating all layouts:
1. Maintain a pairwise-disjoint partition $\mathcal{P} = \{(R_1, L_1, w_1), \dots, (R_m, L_m, w_m)\}$ of $R_0$ (starting at $m = 1$, $R_1 = R_0$, $w_1 = \text{count\_layouts}(R_0)$).
2. Run Layer 1 (`pareto_search` + `extract_strategy_for_set`) on the $m$ weighted representatives $\{(L_i, w_i)\}$ $\to$ candidate strategy $S^*$ claiming to win subset $U^* \subseteq \{1, \dots, m\}$.
3. Verify $S^*$ on every claimed-win region $R_i$ ($i \in U^*$) via `defense_can_beat(S*, R_i, T)`:
   * If all $R_i$ ($i \in U^*$) pass $\implies$ **STOP!** $S^*$ is **100% certified** to win $\sum_{i \in U^*} w_i$ exact concrete layouts out of $\text{count\_layouts}(R_0)$.
   * If any $R_i$ yields a concrete refutation $L_{\text{bad}} \in R_i$ $\implies$ **split $R_i$** into disjoint $(R_{i,a}, L_i)$ and $(R_{i,b}, L_{\text{bad}})$ along a disagreeing honor or `EastSuitLenRange`, update $\mathcal{P}$, and repeat Step 2.

---

## 5. Verification Plan (`#[cfg(test)]` in `exact_sd.rs`)
1. **Equivalence-class weight exactness:** Verify `sum(w_i) == count_layouts` on 50 random deals with pins, shapes, and HCP.
2. **Two-way finesse (`AJx` vs `KTx`):** Proves exact $V^* = 50.0\%$ (NOT 100%!), with 2 Pareto-optimal strategies (finesse East = 50%, finesse West = 50%), and `evaluate_strategy` confirms exact 50.0% with zero strategy fusion.
3. **Combined chances (`♥` 3-3 OR `♠Q` in East):** Proves exact combined probability strictly beats simple 50% finesse, and `evaluate_strategy` matches Layer 1's exact $V^*$ to the exact layout!
4. **Combined chances *"unless clubs are 5-0"* (or bad side-suit split):** Verifies that both Layer 1 and Layer 3 CEGAR discover the exact winning conditions and exact probability without strategy fusion!
5. **Discovery play (Kelsey-style HCP counting):** Proves a single total `Strategy` branching on a visible honor play achieves 100% while the premature finesse gets only 50%.
6. **CEGAR vs. Layer 1 Oracle:** Verifies `cegar_single_dummy` always produces a 100% certified `Strategy` whose `certified_win_layouts <= V*` (soundness) and converges to $V^*$ on test deals!
