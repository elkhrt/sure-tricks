# Solver Algorithms

Sure Tricks avoids Monte Carlo sampling entirely. Every sure-trick count and every single-dummy win percentage reported by the engine is backed by a **mathematically sound, verified strategy** over exact sets of legal East/West distributions.

## 1. Symbolic State Representation (`state.rs`, `count.rs`)

Instead of enumerating concrete opponent deals one by one, the solver represents an entire *set* of consistent East/West holdings compactly in a `State`:

- **Visible hands:** `ns_cards[2][4]` — 13-bit suit masks for North and South.
- **Opponent cards:** partitioned per suit into three disjoint 13-bit masks:
  - `pinned_e[4]` — cards known to be in East.
  - `pinned_w[4]` — cards known to be in West.
  - `floating[4]` — remaining opponent cards whose owner (East or West) is not yet determined.
- **Allowed shapes (`valid_shapes: ShapeSet`):** a bitset indexing into `RootContext.shapes` — the precomputed list of all legal `(E_spades, E_hearts, E_diamonds, E_clubs)` shapes consistent with hand sizes and user suit-length constraints.
- **Shape-forced auto-pinning:** whenever every shape remaining in `valid_shapes` gives East `0` floating cards in suit `s`, all floating cards in suit `s` are automatically pinned to West (and symmetrically for East).
- **Exact layout counting (`count_layouts`):** for any `State`, the exact number of concrete East/West deals is computed in closed form by summing products of binomial coefficients $\prod_{s=0}^{3} \binom{|F_s|}{e_s - |P^E_s|}$ over all active shapes in `valid_shapes`.

## 2. Exact Minimax Sure-Tricks Solver (`solver.rs`)

Given a `State` and trick target `T`, `Solver::can_make` answers: *does declarer have a single fixed strategy that wins at least `T` tricks against every legal E/W layout in `State` and every legal defensive play?*

- **Binary / incremental search (`solve_with_progress`):** starts from a fast sound lower bound (`quick_tricks.rs`) and tests targets up to the double-dummy upper bound (`dd.rs`).
- **Declarer (OR) nodes:** declarer chooses one legal card from the visible hand; equivalent touching honors are canonicalized to a single representative.
- **Defender (AND) nodes:** a defender can play any legal card from their pinned cards or any floating card consistent with `valid_shapes` — and playing a floating card dynamically pins it to that defender (and narrows `valid_shapes` if a defender shows out, pinning the rest of the suit to partner). Declarer's strategy must beat *all* legal defensive choices across *all* consistent layouts.
- **Pruning & caching:**
  - Quick-tricks immediate cutoff when declarer already has enough top tricks.
  - Witness double-dummy upper-bound check (`use_dd_upper_bound`): if a single concrete layout in `State` cannot even make `T` tricks double-dummy, sure-tricks immediately returns `false`.
  - Transposition table (`tt.rs`) keyed by canonicalized `State` hash.
- **Budget safety in WASM:** `solve_deal` caps nodes on large hands (`2.5M` for `10+` cards, `4.5M` for `9` cards) and sets `aborted = true` if reached, returning the highest proven lower bound (`≥N sure`).

## 3. Symbolic Single-Dummy Solver (`exact_sd.rs`, `dominance.rs`)

To find the highest-probability single-dummy lines for a target `T` (and distinct competing alternatives), `solve_symbolic_suitplay` runs a six-stage pipeline:

### Stage 1–2: Symbolic Double-Dummy Partition (`dominance.rs`)
The root `State` is recursively split on high-information predicates (honour location `card in East/West`, or suit split `East suit length`) into disjoint leaves classified as:
- **`dd_win`**: proven double-dummy makeable on every layout in the leaf.
- **`dd_dead`**: proven double-dummy unmakeable on every layout in the leaf.
- **`dd_unknown`**: unresolved within the per-leaf DD node budget.

This yields a **guaranteed double-dummy ceiling range**:
- `ddLow = max(bestProbPct, ddWinPct)` (proven makeable lower bound)
- `ddHigh = 100% - ddDeadPct` (true double-dummy upper bound)

When `ddUnknownPct == 0`, the DD ceiling is exact.

### Stage 3: Coalescing & Pareto Dynamic Programming (`exact_sd.rs`)
Adjacent `dd_win` leaves that share winning structure are coalesced into regions.
- **On `≤ 8` cards remaining (`max_dp_tricks = u8::MAX`):** the solver runs exact full-depth Pareto DP over the region set, tracking non-dominated strategies (Pareto frontier of subsets of regions won) at every declarer decision point.
- **On `9+` cards remaining:** the solver runs an **anytime progressive search** (`solve_symbolic_suitplay_anytime`), starting with fast 0-trick region evaluation to stream verified results immediately, then deepening with larger split/node budgets and 1-trick lookahead DP.

### Stage 4–5: Cross-Region Strategy Union & Soundness Invariant
Because Stage 1–2 region boundaries are chosen double-dummy, a strong single-dummy strategy often spans *across* multiple regions. Stages 4 and 5 test whether a candidate strategy from one region also wins on peer regions using `State::with_cond_union(base, other)`:

> **Critical Soundness Invariant (`State::with_cond_union` in `state.rs`):**
> Merging two states `s1` and `s2` with different shape sets must never silently drop shapes from `s2` that conflict with shape-forced auto-pins on `s1`. `with_cond_union` verifies that every shape in `s2` survives the merge (returning `None` otherwise), and callers construct an unforced base state over `s1.valid_shapes ∪ s2.valid_shapes` before testing whether a single strategy wins the union. This prevents "strategy fusion" overclaims where two incompatible strategies get falsely credited as one.

### Stage 6: Peer-Leaf Equalization & Fixed-Strategy Verification
To ensure displayed competing lines are compared fairly on the same layout set:
- `equalize_displayed_lines_on_peer_leaves` evaluates each displayed line (Best + top alternatives) on every leaf won by its peers.
- `Solver::can_make_following_hints` verifies whether a line's fixed opening play (and strategy hints) makes on a candidate region without letting the verifier switch to a different opening move.
- Exact `Gains` / `Gives up` percentages between an alternative line and the Best line are computed via exact symbolic `State` intersection (`|Alt ∩ Best|`), and alternatives with `0%` unique gain over Best are filtered out.

## 4. Soundness Guarantee & Honest Limitations

- **Soundness:** Every reported single-dummy win percentage is a proven lower bound backed by a concrete, single-dummy-legal strategy verified against best defense across every counted layout. When `bestProbPct == ddHigh` (or on `≤ 8` cards with `ddUnknownPct == 0`), the UI reports `Optimal Line Found`; otherwise it reports `Best Line So Far` alongside the exact `DD ceiling`.
- **Limitations:**
  - **Uniform prior by default:** All legal E/W layouts consistent with constraints are weighted equally unless the user pins cards, sets suit-length bounds, or adjusts split weights.
  - **9+ / 13-card budget limits:** Full unconstrained 12–13 card hands (200+ opponent shapes) may exceed the in-browser search budget; tightening constraints or stepping a few tricks into the hand dramatically shrinks the search space.
  - **Best defense assumed:** Lines are evaluated against optimal defense with no credit for deceptive plays or defensive errors.
