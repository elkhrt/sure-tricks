# Sure Tricks Engine — Design Principles

These principles govern every change to the exact symbolic single-dummy engine (`crates/engine`).

1. **100% Exact Symbolic Proofs — Zero Monte Carlo**
   - Never use random sampling, Monte Carlo rollouts, or statistical approximations to estimate or certify winning probabilities.
   - Every reported lower bound (`SD%`) is backed by a single universal declarer strategy verified over an exact disjoint set of symbolic states (zero strategy fusion).
   - Every reported upper bound (`DD_dead%`, `Unm%`) is backed by an exact refutation proving no layout in that symbolic region can win (globally, or under the incumbent strategy).

2. **No Ad-Hoc Bridge Heuristics or Trick-Number Hardcoding**
   - Do not hardcode specific bridge tactics (finesses, squeezes, endplays, suit combinations) or fixed trick/ply depths (e.g. Trick-1/ply-2 branching).
   - Structural line diversity must emerge from **semantic incompatibility** in the layout space (e.g. seeding challengers from uncovered DD-live regions that fail to merge with existing lines), working uniformly whether lines diverge on Trick 1, Trick 2, or Trick 10.

3. **Pure Anytime Design — No Arbitrary Floors or Flat Caps**
   - Every loop, pool, and search budget must scale smoothly with the anytime round (`1.25^rounds`) or be bounded solely by its escalating time/node deadline — never by arbitrary percentage floors (e.g. `>= 0.02%`), overlap heuristics (e.g. `>= 50%`), or flat iteration/count ceilings (e.g. `.take(16)`, `max_p_grps = 12`, `MAX_CHALLENGERS = 4`).
   - Given enough time, the solver should be able to explore every region, every pin group, and every challenger without hitting an artificial ceiling.

4. **Exact Set Operations Over Heuristics**
   - When computing uncovered residuals (`R \ Covered`), use exact symbolic state subtraction (`subtract_state_from_region`) rather than approximate overlap thresholds.
   - Prefer exact dominance, order-preserving isomorphisms, and sound quick-trick/covering-set bounds over unsound shortcuts.

5. **100% Determinism**
   - Solver output for a given round count must be completely deterministic (use `BTreeMap` / deterministic tie-breakers rather than `HashMap` iteration order).
   - Benchmark progress deterministically by **round number** (recording wall-clock timings alongside), not only by fixed wall-clock cutoffs.

6. **Monotonicity & Fair Anytime Scheduling**
   - Certified `SD%`, `DD_win%`, `DD_dead%`, and `Unm%` must be monotonically non-decreasing across snapshots (except when `best_combination` strictly improves and `ResidualClosure` resets for the new winning line).
   - Use round-robin / fairness scheduling across challengers so a displaced incumbent cannot starve newly discovered incompatible lines.

7. **Clean Code & Continuous Verification**
   - Delete dead code and obsolete kludges promptly when superseded by a cleaner general mechanism.
   - Keep all release unit tests passing with 0 compiler warnings, and rebuild WASM + web after engine changes.

8. **Strict-Dominance-Only Pruning at the Root**
   - At the root, never discard a line solely because its probability upper bound under uniform weights is below another line's lower bound (`UB(B) <= LB(A)`): users with bidding or play inferences still care about lines that win different layouts.
   - Only discard a root line `B` when another root line `A` is proven to win on **all** layouts `B` wins or could still win (`Covered(B) ∪ Pending(B) ⊆ Covered(A)` with `LB(A) > LB(B)`).
   - At deeper plies inside the search tree, standard alpha-beta / probability-dominance pruning is fine.
