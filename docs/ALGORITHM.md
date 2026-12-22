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

## 3. Unified Anytime Symbolic Single-Dummy Solver (`worklist_sd/`, `union_solver.rs`, `dominance.rs`)

To find the highest-probability exact single-dummy strategies for a target `T` (and distinct competing root plays), `solve_symbolic_suitplay` and `solve_symbolic_suitplay_anytime` drive `WorklistSymbolicSuitPlay`:

### Global DD Partition & Per-Line `(C, D, U)` Worklists
- **Global DD heaps (`worklist_sd/global_dd.rs`, `dominance.rs`):** classify and split symbolic regions into `dd_win`, `dd_dead`, and unresolved blocks via causal single-card flips and PV-divergence splitting, establishing a sound DD ceiling `100% - ddDeadPct` and seeding distinct legal root plays.
- **Unified `CandidateLine` branches (`worklist_sd/mod.rs`, `line_step.rs`):** each candidate branch maintains a certified disjoint covered set `C` (with `LB = |C|`), a conflict-excluded set `D`, a residual queue `U = pending_live ∪ pending_dead` (with `UB = |C| + |U|`), and a per-line public-information strategy overlay backed by `solver.rs`'s lossless transactional `HintTable`. Aborted probes re-queue at `2×` budget under a deterministic smooth weighted-deficit scheduler.
- **Conflict-driven branching & strict dominance:** regions proven DD-dead drop from every same-lead line's `UB`; regions incompatible with a line's `C` (or refuted by existential viable-move pruning `V_C`) seed conflict branches `(C', D', U')` with `D' ⊋ D`. Distinct root opening leads are pruned only by exact strict dominance (`DD_live(B) ⊆ Covered(A)` and `LB(A) > LB(B)`).

### Zero-Fusion Union Certification, Pin Sweeps & Monotone Upgrades
- **Native conditional unions (`state.rs`, `tt.rs`) & multi-state union solver (`union_solver.rs`):** certify that a *single* public-information declarer strategy (never conditioning on hidden E/W ownership or unrevealed shapes) wins every layout in `C` simultaneously — preventing strategy fusion. `State::with_cond_union` rejects any merge that would drop shapes via shape-forced auto-pins.
- **Pin-family sweeps & locked-domain extension (`worklist_sd/pin_sweep.rs`, `upgrade.rs`):** generalize proven pin families `(pe, pw)`, cross-suit conjunctions, and monotone multi-shape upgrades by locking every consulted public-strategy key across the union's shape hull and verifying new shapes decomposably in `O(1)` states per shape.
- **Exact small-deal oracle (`exact_oracle.rs`):** independent public-information AND/OR minimax over weighted concrete worlds, used in tests to cross-check zero-fusion exactness.

## 4. Soundness Guarantee & Honest Limitations

- **Soundness:** Every reported single-dummy win percentage is a proven lower bound backed by a concrete, single-dummy-legal strategy verified against best defense across every counted layout. When `bestProbPct == ddHigh` (or on `≤ 8` cards with `ddUnknownPct == 0`), the UI reports `Optimal Line Found`; otherwise it reports `Best Line So Far` alongside the exact `DD ceiling`.
- **Limitations:**
  - **Uniform prior by default:** All legal E/W layouts consistent with constraints are weighted equally unless the user pins cards, sets suit-length bounds, or adjusts split weights.
  - **9+ / 13-card budget limits:** Full unconstrained 12–13 card hands (200+ opponent shapes) may exceed the in-browser search budget; tightening constraints or stepping a few tricks into the hand dramatically shrinks the search space.
  - **Best defense assumed:** Lines are evaluated against optimal defense with no credit for deceptive plays or defensive errors.
