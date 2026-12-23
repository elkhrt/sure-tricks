//! Exact coupled single-strategy multi-target `{<T, T, >T}` rung tracking for
//! `WorklistSymbolicSuitPlay`.
//!
//! When `cfg.marginal_imps` is `Some(m)`, each `CandidateLine` certifies secondary trick rungs
//! `k != target` (with `m[k] > 0.0`) under the **same** public-information strategy
//! (`line.hint_overlay`) as its primary target `C_T`:
//! - For `k < target`: `delta_k ⊆ root \ C_T` (disjoint from `C_T`), so `|C_k| = |C_T| + |delta_k|`.
//! - For `k > target`: `over_k ⊆ C_T`, so `|C_k| = |over_k|`.
//! - Every certified state is strictly verified by `can_make_union_strict_hints_with_hull`
//!   (which never probes unconstrained `solver.tt`) over `root_eff.valid_shapes`, guaranteeing
//!   100% zero strategy fusion across all rungs `{<T, T, >T}`.
//! - When `cfg.marginal_imps` is `None`, all methods are immediate no-ops with zero overhead.

use super::*;
use crate::exact_sd::can_make_union_strict_hints_with_hull;

impl CandidateLine {
    /// Exact certified layout count for total-tricks rung `k` under this line's universal strategy.
    #[inline]
    pub(super) fn certified_layouts_for_rung(
        &self,
        k: u8,
        target: u8,
        root_tricks_ns: u8,
        max_tricks: u8,
        total_layouts: u128,
    ) -> u128 {
        if k <= root_tricks_ns {
            return total_layouts;
        }
        if k > max_tricks {
            return 0;
        }
        if k == target {
            return self.combo.layouts;
        }
        let stored = self
            .rung_states
            .iter()
            .find(|(rk, _, _)| *rk == k)
            .map_or(0, |(_, _, w)| *w);
        if k < target {
            self.combo.layouts.saturating_add(stored).min(total_layouts)
        } else {
            stored.min(self.combo.layouts)
        }
    }

    /// Exact lower bound on `E[U(t)]` under this line's universal strategy.
    pub(super) fn lb_eimp(
        &self,
        marginal: &[f64; 14],
        target: u8,
        root_tricks_ns: u8,
        max_tricks: u8,
        total_layouts: u128,
    ) -> f64 {
        if total_layouts == 0 {
            return marginal[0];
        }
        let denom = total_layouts as f64;
        let mut e = marginal[0];
        for k in 1..=13u8 {
            let w = marginal[k as usize];
            if w > 0.0 {
                let c = self.certified_layouts_for_rung(
                    k,
                    target,
                    root_tricks_ns,
                    max_tricks,
                    total_layouts,
                );
                e += w * (c as f64 / denom);
            }
        }
        e
    }

    /// Exact sound upper bound on `E[U(t)]` achievable by this line.
    pub(super) fn ub_eimp(
        &self,
        marginal: &[f64; 14],
        target: u8,
        root_tricks_ns: u8,
        max_tricks: u8,
        total_layouts: u128,
    ) -> f64 {
        if total_layouts == 0 {
            return marginal[0];
        }
        let denom = total_layouts as f64;
        let ub_frac = (self.ub().min(total_layouts) as f64) / denom;
        let mut e = marginal[0];
        for k in 1..=13u8 {
            let w = marginal[k as usize];
            if w > 0.0 {
                if k <= root_tricks_ns {
                    e += w;
                } else if k > max_tricks {
                    // Unachievable rung (> remaining + already-won tricks).
                } else if k < target {
                    e += w;
                } else {
                    e += w * ub_frac;
                }
            }
        }
        e
    }

    /// Returns `(k, certified_layouts)` for every active rung in ascending `k` order.
    pub(super) fn active_rung_layouts(
        &self,
        marginal: Option<&[f64; 14]>,
        target: u8,
        root_tricks_ns: u8,
        max_tricks: u8,
        total_layouts: u128,
    ) -> Vec<(u8, u128)> {
        match marginal {
            None => vec![(target, self.combo.layouts)],
            Some(m) => {
                let mut out = Vec::new();
                for k in 1..=13u8 {
                    if k == target || m[k as usize] > 0.0 {
                        let c = self.certified_layouts_for_rung(
                            k,
                            target,
                            root_tricks_ns,
                            max_tricks,
                            total_layouts,
                        );
                        out.push((k, c));
                    }
                }
                out
            }
        }
    }
}

/// Inserts `new_st` into pairwise-disjoint `states` (excluding `combo_to_exclude` when provided),
/// updating exact `layouts` and returning the newly added layout count.
fn insert_disjoint_into_rung(
    root: &State,
    ctx: &RootContext,
    states: &mut Vec<State>,
    layouts: &mut u128,
    combo_to_exclude: Option<&SingleDummyCombination>,
    new_st: State,
) -> u128 {
    let mut pieces = match combo_to_exclude {
        Some(combo) => subtract_combo_from_state(root, ctx, &new_st, combo),
        None => vec![new_st],
    };
    for existing in states.iter() {
        if pieces.is_empty() {
            break;
        }
        let mut next = Vec::new();
        for p in pieces {
            if p.valid_shapes.and(existing.valid_shapes).is_empty() {
                next.push(p);
            } else {
                next.extend(subtract_state_from_region(root, ctx, &p, existing));
            }
        }
        pieces = next;
    }
    let mut added = 0u128;
    for p in pieces {
        let w = count_layouts(&p, ctx);
        if w > 0 {
            added = added.saturating_add(w);
            states.push(p);
        }
    }
    *layouts = layouts.saturating_add(added);
    added
}

/// Computes `lb_eimp` for a candidate `(combo_layouts, rung_states)` pair.
fn eimp_from_parts(
    marginal: &[f64; 14],
    target: u8,
    root_tricks_ns: u8,
    max_tricks: u8,
    total_layouts: u128,
    combo_layouts: u128,
    rung_states: &[(u8, Vec<State>, u128)],
) -> f64 {
    if total_layouts == 0 {
        return marginal[0];
    }
    let denom = total_layouts as f64;
    let mut e = marginal[0];
    for k in 1..=13u8 {
        let w = marginal[k as usize];
        if w > 0.0 {
            let c = if k <= root_tricks_ns {
                total_layouts
            } else if k > max_tricks {
                0
            } else if k == target {
                combo_layouts
            } else {
                let stored = rung_states
                    .iter()
                    .find(|(rk, _, _)| *rk == k)
                    .map_or(0, |(_, _, cw)| *cw);
                if k < target {
                    combo_layouts.saturating_add(stored).min(total_layouts)
                } else {
                    stored.min(combo_layouts)
                }
            };
            e += w * (c as f64 / denom);
        }
    }
    e
}

impl<'a> WorklistSymbolicSuitPlay<'a> {
    #[inline]
    pub(super) fn max_possible_tricks(&self) -> u8 {
        self.root
            .tricks_ns
            .saturating_add(self.root.remaining_tricks_ctx(self.ctx))
            .min(13)
    }

    #[inline]
    pub(super) fn line_lb_payoff(&self, l: &CandidateLine) -> f64 {
        match self.marginal_payoff {
            Some(ref m) => l.lb_eimp(
                m,
                self.target,
                self.root.tricks_ns,
                self.max_possible_tricks(),
                self.total_layouts,
            ),
            None => {
                if self.total_layouts == 0 {
                    0.0
                } else {
                    l.lb() as f64 / self.total_layouts as f64
                }
            }
        }
    }

    #[inline]
    pub(super) fn line_ub_payoff(&self, l: &CandidateLine) -> f64 {
        match self.marginal_payoff {
            Some(ref m) => l.ub_eimp(
                m,
                self.target,
                self.root.tricks_ns,
                self.max_possible_tricks(),
                self.total_layouts,
            ),
            None => {
                if self.total_layouts == 0 {
                    0.0
                } else {
                    l.ub() as f64 / self.total_layouts as f64
                }
            }
        }
    }

    /// Returns active secondary rungs (`k != target`, `root.tricks_ns < k <= max_tricks`, `m[k] > 0`).
    fn active_secondary_rungs(&self, m: &[f64; 14]) -> Vec<u8> {
        let min_k = self.root.tricks_ns.saturating_add(1);
        let max_k = self.max_possible_tricks();
        let mut out = Vec::new();
        for k in min_k..=max_k {
            if k != self.target && m[k as usize] > 0.0 {
                out.push(k);
            }
        }
        out
    }

    pub(super) fn has_active_overtrick_rungs(&self) -> bool {
        let Some(ref m) = self.marginal_payoff else {
            return false;
        };
        let max_k = self.max_possible_tricks();
        ((self.target.saturating_add(1))..=max_k).any(|k| m[k as usize] > 0.0)
    }

    pub(super) fn has_active_undertrick_rungs(&self) -> bool {
        let Some(ref m) = self.marginal_payoff else {
            return false;
        };
        let min_k = self.root.tricks_ns.saturating_add(1);
        (min_k..self.target).any(|k| m[k as usize] > 0.0)
    }

    /// Spawns one empty-`combo` `CandidateLine` per distinct canonical legal root play so
    /// undertrick rungs (`k < target`) can still be optimized on a 0%-makeable contract.
    pub(super) fn spawn_empty_lines_for_undertricks(&mut self) {
        let leads: Vec<Option<Card>> = if self.root.current_player().is_declarer_side() {
            let mut out = Vec::new();
            let mut moves = Vec::new();
            self.root.legal_moves_all(self.ctx, &mut moves);
            for c in moves {
                let cc = self.root.canonicalize_touching_card(c);
                if !out.contains(&Some(cc)) {
                    out.push(Some(cc));
                }
            }
            out
        } else {
            vec![None]
        };
        for rl in leads {
            if let Some(c) = rl {
                if self.is_root_lead_active_or_retired(c) {
                    continue;
                }
            }
            let id = self.next_line_id;
            self.next_line_id += 1;
            self.lines.push(CandidateLine {
                id,
                root_lead: rl,
                combo: SingleDummyCombination {
                    layouts: 0,
                    prob_pct: 0.0,
                    leads: leads_for_root_lead(rl),
                    states: Vec::new(),
                    clauses: Vec::new(),
                },
                forbidden: Vec::new(),
                pending_live: BinaryHeap::new(),
                pending_dead: BinaryHeap::new(),
                pending_layouts: 0,
                swept_pins: FastHashMap::default(),
                queued_2pins: std::collections::BTreeMap::new(),
                steps_taken: 0,
                live_steps: 0,
                dead_steps: 0,
                seq: 0,
                hint_overlay: FastHashMap::default(),
                vc_pruned_moves: FastHashSet::default(),
                has_vc_unmergeable: false,
                core_synth_fail_budget: 0,
                rung_states: Vec::new(),
                rung_budgets: Vec::new(),
                rung_exhausted: Vec::new(),
                rung_sweeps: 0,
            });
        }
    }

    /// Returns `true` iff every active line has either 0 uncovered mass or `rung_exhausted` on
    /// every active secondary rung.
    pub(super) fn all_rungs_exhausted(&self) -> bool {
        let Some(ref m) = self.marginal_payoff else {
            return true;
        };
        let active = self.active_secondary_rungs(m);
        if active.is_empty() || self.lines.is_empty() {
            return true;
        }
        let max_tricks = self.max_possible_tricks();
        let root_tricks_ns = self.root.tricks_ns;
        let allow_zero_lb = self.has_active_undertrick_rungs();
        for l in &self.lines {
            if l.lb() == 0 && !allow_zero_lb {
                continue;
            }
            for &k in &active {
                if l.rung_exhausted.contains(&k) {
                    continue;
                }
                let certified = l.certified_layouts_for_rung(
                    k,
                    self.target,
                    root_tricks_ns,
                    max_tricks,
                    self.total_layouts,
                );
                let cap = if k < self.target {
                    self.total_layouts
                } else {
                    l.combo.layouts
                };
                if cap > certified {
                    return false;
                }
            }
        }
        true
    }

    /// Splits a mixed candidate state `cand_st` on a causal floating card for target rung `k`
    /// (returns `None` if no concrete DD-winning witness is found at `k` or no floating cards).
    fn causal_split_for_rung(
        &mut self,
        cand_st: &State,
        first_lead: Option<Card>,
        k: u8,
        loss_w: Option<([SuitMask; 4], [SuitMask; 4])>,
    ) -> Option<(State, State)> {
        if cand_st.floating == [0; 4] {
            return None;
        }
        let probe = apply_root_lead(cand_st, self.ctx, first_lead)?;
        let shared = SharedState::from_state(&probe, self.ctx);
        let mut win_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        for (ew, ww) in extract_up_to_two_witnesses(&probe, self.ctx) {
            self.dd_concrete.reset_search_limits(Some(12_000));
            let (ok, _) = self.dd_concrete.can_make(&shared.to_dd_state(ew, ww), k);
            if !self.dd_concrete.aborted() && ok {
                win_w = Some((ew, ww));
                break;
            }
        }
        let (wew, www) = win_w?;

        // Collect floating run-top representatives ordered by relative suit depth (`0` = master).
        let mut fl_cards: Vec<(u8, usize, u8)> = Vec::new();
        for s in 0..4 {
            let mut m = cand_st.run_top_mask(s, cand_st.floating[s]);
            while m != 0 {
                let r = 15 - m.leading_zeros() as u8;
                fl_cards.push((cand_st.higher_live_count(s, r), s, r));
                m &= !(1u16 << r);
            }
        }
        fl_cards.sort_unstable_by_key(|&(hl, s, _)| (hl, s));

        // Prefer a floating card whose swap flips `win_w` to a DD loss (or separates `win_w`/`loss_w`).
        let mut chosen: Option<(usize, u8)> = None;
        let mut diff_fallback: Option<(usize, u8)> = None;
        for &(_, s, r) in &fl_cards {
            let bit = 1u16 << r;
            if let Some((lew, _)) = loss_w {
                if ((wew[s] & bit) != 0) != ((lew[s] & bit) != 0) && diff_fallback.is_none() {
                    diff_fallback = Some((s, r));
                }
            }
            let in_e = (wew[s] & bit) != 0;
            if let Some((sew, sww)) = swap_floating_card(wew, www, probe.floating[s], s, bit, in_e)
            {
                self.dd_concrete.reset_search_limits(Some(8_000));
                let (ok, _) = self.dd_concrete.can_make(&shared.to_dd_state(sew, sww), k);
                if !self.dd_concrete.aborted() && !ok {
                    chosen = Some((s, r));
                    break;
                }
            }
        }
        let (cs, cr) = chosen
            .or(diff_fallback)
            .or_else(|| fl_cards.first().map(|&(_, s, r)| (s, r)))?;
        let (pe, pw) = explicit_pins_relative_to_root(cand_st, &self.root, self.ctx);
        let mut pe_e = pe;
        pe_e[cs] |= 1u16 << cr;
        let mut pw_w = pw;
        pw_w[cs] |= 1u16 << cr;
        let east_c =
            build_state_with_explicit_pins(&self.root, self.ctx, cand_st.valid_shapes, &pe_e, &pw)?;
        let west_c =
            build_state_with_explicit_pins(&self.root, self.ctx, cand_st.valid_shapes, &pe, &pw_w)?;
        Some((east_c, west_c))
    }

    /// Reconciles `lines[idx].rung_states` after `lines[idx].combo` grows.
    ///
    /// - When `reverify_all` is `false` (additive `hint_overlay` growth), subtracts `combo` from
    ///   every `k < target` `delta_k` so `C_T ∩ delta_k = ∅` remains exact.
    /// - When `reverify_all` is `true` (strategy rewrite), clears `solver.hints`, applies
    ///   `lines[idx].hint_overlay`, and strictly re-verifies every rung state via
    ///   `can_make_union_strict_hints_with_hull` before subtracting/intersecting with `combo`.
    pub(super) fn reconcile_line_rungs(&mut self, idx: usize, reverify_all: bool) {
        if self.marginal_payoff.is_none() {
            return;
        }
        // `combo` grew or changed, so overtrick rungs may have fresh candidates.
        self.lines[idx].rung_exhausted.retain(|&k| k < self.target);
        if self.lines[idx].rung_states.is_empty() {
            return;
        }
        let first_lead = self.lines[idx].root_lead;
        let Some(root_eff) = apply_root_lead(&self.root, self.ctx, first_lead) else {
            self.lines[idx].rung_states.clear();
            return;
        };
        if reverify_all {
            self.solver.clear_hint_tt();
            self.solver
                .apply_hint_overlay(&self.lines[idx].hint_overlay);
        }
        let combo = self.lines[idx].combo.clone();
        let old_rungs = std::mem::take(&mut self.lines[idx].rung_states);
        let mut new_rungs = Vec::with_capacity(old_rungs.len());
        for (k, states, _) in old_rungs {
            let mut kept = Vec::new();
            let mut kept_w = 0u128;
            for st in states {
                if reverify_all {
                    let Some(probe) = apply_root_lead(&st, self.ctx, first_lead) else {
                        continue;
                    };
                    if !can_make_union_strict_hints_with_hull(
                        std::slice::from_ref(&probe),
                        root_eff.valid_shapes,
                        self.ctx,
                        k,
                        &self.solver,
                        32_768,
                    )
                    .0
                    {
                        continue;
                    }
                }
                if k < self.target {
                    insert_disjoint_into_rung(
                        &self.root,
                        self.ctx,
                        &mut kept,
                        &mut kept_w,
                        Some(&combo),
                        st,
                    );
                } else {
                    // For `k > target`, keep only the intersection with `combo` (subtracting
                    // `root \ combo` is equivalent to keeping only pieces inside `combo`).
                    if reverify_all {
                        let outside = subtract_combo_from_state(&self.root, self.ctx, &st, &combo);
                        let mut inside = vec![st];
                        for o in &outside {
                            let mut nxt = Vec::new();
                            for p in inside {
                                nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, o));
                            }
                            inside = nxt;
                            if inside.is_empty() {
                                break;
                            }
                        }
                        for p in inside {
                            insert_disjoint_into_rung(
                                &self.root,
                                self.ctx,
                                &mut kept,
                                &mut kept_w,
                                None,
                                p,
                            );
                        }
                    } else {
                        insert_disjoint_into_rung(
                            &self.root,
                            self.ctx,
                            &mut kept,
                            &mut kept_w,
                            None,
                            st,
                        );
                    }
                }
            }
            if !kept.is_empty() {
                new_rungs.push((k, kept, kept_w));
            }
        }
        self.lines[idx].rung_states = new_rungs;
    }

    /// Previews reconciled `rung_states` against the candidate upgraded hints currently live in
    /// `self.solver` (before committing an upgrade `hint_tx`). Returns `None` if committing
    /// `new_combo` would strictly decrease `lb_eimp`, ensuring 100% monotone `LB_EIMP`!
    pub(super) fn preview_upgrade_rungs_monotonic(
        &self,
        idx: usize,
        new_combo: &SingleDummyCombination,
    ) -> Option<Vec<(u8, Vec<State>, u128)>> {
        let Some(ref m) = self.marginal_payoff else {
            return Some(Vec::new());
        };
        let old_eimp = self.line_lb_payoff(&self.lines[idx]);
        if self.lines[idx].rung_states.is_empty() {
            let new_eimp = eimp_from_parts(
                m,
                self.target,
                self.root.tricks_ns,
                self.max_possible_tricks(),
                self.total_layouts,
                new_combo.layouts,
                &[],
            );
            return (new_eimp >= old_eimp).then(Vec::new);
        }
        let first_lead = self.lines[idx].root_lead;
        let root_eff = apply_root_lead(&self.root, self.ctx, first_lead)?;
        let mut new_rungs = Vec::with_capacity(self.lines[idx].rung_states.len());
        for (k, states, _) in &self.lines[idx].rung_states {
            let mut kept = Vec::new();
            let mut kept_w = 0u128;
            for st in states {
                let Some(probe) = apply_root_lead(st, self.ctx, first_lead) else {
                    continue;
                };
                if !can_make_union_strict_hints_with_hull(
                    std::slice::from_ref(&probe),
                    root_eff.valid_shapes,
                    self.ctx,
                    *k,
                    &self.solver,
                    32_768,
                )
                .0
                {
                    continue;
                }
                if *k < self.target {
                    insert_disjoint_into_rung(
                        &self.root,
                        self.ctx,
                        &mut kept,
                        &mut kept_w,
                        Some(new_combo),
                        *st,
                    );
                } else {
                    let outside = subtract_combo_from_state(&self.root, self.ctx, st, new_combo);
                    let mut inside = vec![*st];
                    for o in &outside {
                        let mut nxt = Vec::new();
                        for p in inside {
                            nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, o));
                        }
                        inside = nxt;
                        if inside.is_empty() {
                            break;
                        }
                    }
                    for p in inside {
                        insert_disjoint_into_rung(
                            &self.root,
                            self.ctx,
                            &mut kept,
                            &mut kept_w,
                            None,
                            p,
                        );
                    }
                }
            }
            if !kept.is_empty() {
                new_rungs.push((*k, kept, kept_w));
            }
        }
        let new_eimp = eimp_from_parts(
            m,
            self.target,
            self.root.tricks_ns,
            self.max_possible_tricks(),
            self.total_layouts,
            new_combo.layouts,
            &new_rungs,
        );
        (new_eimp >= old_eimp).then_some(new_rungs)
    }

    /// Attempts a 100% zero-fusion overtrick-preserving strategy upgrade for `lines[idx]`:
    /// solves `probe` freely at overtrick rung `k > target`, fills any remaining empty slots on
    /// `combo` at `target`, strictly verifies EVERY state of `combo` at `target` AND `probe` at
    /// `k` under `can_make_union_strict_hints_with_hull`, and commits iff `LB_EIMP` strictly
    /// improves (keeping 100% of `combo` intact).
    #[allow(clippy::too_many_arguments)]
    fn try_overtrick_strategy_upgrade(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        root_eff: &State,
        cand_st: &State,
        probe: &State,
        k: u8,
        budget: u64,
    ) -> (bool, u64) {
        let Some(ref m) = self.marginal_payoff else {
            return (false, 0);
        };
        let old_eimp = self.line_lb_payoff(&self.lines[idx]);
        let up_tx = self.solver.begin_hint_tx();
        self.solver.reset_search_limits(Some(budget));
        let (ok_free, _) = self.solver.can_make(probe, self.ctx, k);
        let mut used = self.solver.nodes();
        if self.solver.aborted() || !ok_free {
            self.solver.finish_hint_tx(up_tx, false);
            return (false, used);
        }
        let combo_after: Vec<State> = self.lines[idx]
            .combo
            .states
            .iter()
            .filter_map(|s| apply_root_lead(s, self.ctx, first_lead))
            .collect();
        if combo_after.len() != self.lines[idx].combo.states.len() {
            self.solver.finish_hint_tx(up_tx, false);
            return (false, used);
        }
        // Inductively verify & lock `probe` at `k`, then fill any empty slots needed by `combo`
        // at `self.target` without mutating any locked overtrick key (`extend_strict_hints_with_hull`
        // never relies on unconstrained `solver.tt` cutoffs!).
        let verify_b = budget.max(32_768);
        let mut locked = LockedHintSet::new();
        let (probe_ok, p_nodes) = extend_strict_hints_with_hull(
            std::slice::from_ref(probe),
            root_eff.valid_shapes,
            &mut locked,
            self.ctx,
            k,
            &mut self.solver,
            verify_b,
            budget,
            4,
        );
        used = used.saturating_add(p_nodes);
        if !probe_ok {
            self.solver.finish_hint_tx(up_tx, false);
            return (false, used);
        }
        let (combo_ok, c_nodes) = extend_strict_hints_with_hull(
            &combo_after,
            root_eff.valid_shapes,
            &mut locked,
            self.ctx,
            self.target,
            &mut self.solver,
            verify_b,
            budget,
            0,
        );
        used = used.saturating_add(c_nodes);
        if !combo_ok {
            self.solver.finish_hint_tx(up_tx, false);
            return (false, used);
        }

        // Reconcile existing secondary rungs under the upgraded hints and include `cand_st` at `k`.
        let mut new_rungs = Vec::with_capacity(self.lines[idx].rung_states.len() + 1);
        for (rk, states, _) in &self.lines[idx].rung_states {
            let mut kept = Vec::new();
            let mut kept_w = 0u128;
            for st in states {
                let Some(sp) = apply_root_lead(st, self.ctx, first_lead) else {
                    continue;
                };
                let (s_ok, s_n) = can_make_union_strict_hints_with_hull(
                    std::slice::from_ref(&sp),
                    root_eff.valid_shapes,
                    self.ctx,
                    *rk,
                    &self.solver,
                    32_768,
                );
                used = used.saturating_add(s_n);
                if !s_ok {
                    continue;
                }
                let excl = (*rk < self.target).then_some(&self.lines[idx].combo);
                insert_disjoint_into_rung(&self.root, self.ctx, &mut kept, &mut kept_w, excl, *st);
            }
            if !kept.is_empty() {
                new_rungs.push((*rk, kept, kept_w));
            }
        }
        // Preview adding `cand_st` at rung `k` (and active `target < j <= k`).
        let mut preview_rungs = new_rungs.clone();
        for j in (self.target.saturating_add(1))..=k {
            if m[j as usize] <= 0.0 {
                continue;
            }
            let pos = match preview_rungs.iter().position(|(rk, _, _)| *rk == j) {
                Some(p) => p,
                None => {
                    preview_rungs.push((j, Vec::new(), 0));
                    preview_rungs.len() - 1
                }
            };
            let (_, ref mut states, ref mut layouts) = preview_rungs[pos];
            insert_disjoint_into_rung(&self.root, self.ctx, states, layouts, None, *cand_st);
        }
        let new_eimp = eimp_from_parts(
            m,
            self.target,
            self.root.tricks_ns,
            self.max_possible_tricks(),
            self.total_layouts,
            self.lines[idx].combo.layouts,
            &preview_rungs,
        );
        if new_eimp <= old_eimp + 1e-12 {
            self.solver.finish_hint_tx(up_tx, false);
            return (false, used);
        }
        self.solver.finish_hint_tx(up_tx, true);
        self.solver
            .drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
        self.lines[idx].rung_states = new_rungs;
        self.lines[idx].vc_pruned_moves.clear();
        (true, used)
    }

    /// Executes one bounded, anytime-escalating secondary rung sweep pass when
    /// `with_payoff` is active. Rotates fairly across distinct-lead contenders and picks
    /// the secondary rung `k != target` with highest marginal expected upside per node budget.
    ///
    /// When `primary_active` is `true` (called from post-step maintenance while primary `target`
    /// queues still have work), frontier-gates the cadence and node cap so secondary rungs never
    /// steal significant T1 wall-clock while primary `target` still dominates the payoff gap.
    pub(super) fn run_rung_sweep_pass(&mut self, primary_active: bool) {
        let Some(m) = self.marginal_payoff else {
            return;
        };
        if self.lines.is_empty() || self.total_layouts == 0 {
            return;
        }
        let active_rungs = self.active_secondary_rungs(&m);
        if active_rungs.is_empty() {
            return;
        }
        let max_tricks = self.max_possible_tricks();
        let root_tricks_ns = self.root.tricks_ns;
        let mut throttled_cap: Option<u64> = None;
        if primary_active {
            self.sched.rung_ticks = self.sched.rung_ticks.saturating_add(1);
            if let Some(bi) = self.best_line_idx() {
                let bl = &self.lines[bi];
                if bl.has_work() {
                    let primary_gap = m[self.target as usize]
                        * (bl.ub().saturating_sub(bl.lb()) as f64);
                    let max_sec_gap = active_rungs
                        .iter()
                        .copied()
                        .map(|k| {
                            let cert = bl.certified_layouts_for_rung(
                                k,
                                self.target,
                                root_tricks_ns,
                                max_tricks,
                                self.total_layouts,
                            );
                            let cap = if k < self.target {
                                self.total_layouts
                            } else {
                                bl.combo.layouts
                            };
                            m[k as usize] * (cap.saturating_sub(cert) as f64)
                        })
                        .fold(0.0f64, f64::max);
                    if primary_gap > max_sec_gap * 2.0 {
                        // Primary target dominates payoff gap: run only every 4th expansion tick
                        // (every 8 steps) with a crisp 120K node slice (~20ms).
                        if !self.sched.rung_ticks.is_multiple_of(4) {
                            return;
                        }
                        throttled_cap = Some(120_000);
                    } else {
                        throttled_cap = Some(320_000);
                    }
                }
            }
        }

        // Fairly pick one representative line per distinct `root_lead` (highest `lb_payoff`),
        // then select the line with fewest `rung_sweeps` that still has non-exhausted work.
        let allow_zero_lb = self.has_active_undertrick_rungs();
        let line_has_rung_work = |l: &CandidateLine| -> bool {
            active_rungs.iter().any(|&k| {
                if l.rung_exhausted.contains(&k) {
                    return false;
                }
                let cert = l.certified_layouts_for_rung(
                    k,
                    self.target,
                    root_tricks_ns,
                    max_tricks,
                    self.total_layouts,
                );
                let cap = if k < self.target {
                    self.total_layouts
                } else {
                    l.combo.layouts
                };
                cap > cert
            })
        };
        let mut best_per_lead: Vec<(Option<Card>, usize, f64)> = Vec::new();
        for (i, l) in self.lines.iter().enumerate() {
            if (l.lb() == 0 && !allow_zero_lb) || !line_has_rung_work(l) {
                continue;
            }
            let e = self.line_lb_payoff(l);
            if let Some(entry) = best_per_lead.iter_mut().find(|x| x.0 == l.root_lead) {
                if e.total_cmp(&entry.2).is_gt() {
                    *entry = (l.root_lead, i, e);
                }
            } else {
                best_per_lead.push((l.root_lead, i, e));
            }
        }
        let Some(idx) = best_per_lead
            .into_iter()
            .min_by(|&(_, ia, ea), &(_, ib, eb)| {
                self.lines[ia]
                    .rung_sweeps
                    .cmp(&self.lines[ib].rung_sweeps)
                    .then_with(|| eb.total_cmp(&ea))
                    .then_with(|| self.lines[ia].id.cmp(&self.lines[ib].id))
            })
            .map(|(_, i, _)| i)
        else {
            return;
        };

        // Pick secondary rung `k` maximizing `m[k] * uncovered_mass(idx, k) / budget(k)`.
        let pick_k = active_rungs
            .iter()
            .copied()
            .filter_map(|k| {
                if self.lines[idx].rung_exhausted.contains(&k) {
                    return None;
                }
                let certified = self.lines[idx].certified_layouts_for_rung(
                    k,
                    self.target,
                    root_tricks_ns,
                    max_tricks,
                    self.total_layouts,
                );
                let cap = if k < self.target {
                    self.total_layouts
                } else {
                    self.lines[idx].combo.layouts
                };
                let uncov = cap.saturating_sub(certified);
                if uncov == 0 {
                    return None;
                }
                let bud = self.lines[idx]
                    .rung_budgets
                    .iter()
                    .find(|(rk, _)| *rk == k)
                    .map_or(40_000u64, |(_, b)| *b);
                let score = m[k as usize] * (uncov as f64) / (bud as f64);
                Some((k, bud, score))
            })
            .max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));

        let Some((k, budget, _)) = pick_k else {
            self.lines[idx].rung_sweeps = self.lines[idx].rung_sweeps.saturating_add(1);
            return;
        };

        let first_lead = self.lines[idx].root_lead;
        let Some(root_eff) = apply_root_lead(&self.root, self.ctx, first_lead) else {
            self.lines[idx].rung_sweeps = self.lines[idx].rung_sweeps.saturating_add(1);
            return;
        };

        // Gather uncovered candidate states for rung `k`.
        let existing_for_k: Vec<State> = self.lines[idx]
            .rung_states
            .iter()
            .find(|(rk, _, _)| *rk == k)
            .map(|(_, v, _)| v.clone())
            .unwrap_or_default();

        let mut cands: Vec<(u128, State)> = Vec::new();
        if k > self.target {
            // Overtrick rung: single-shape slices of `combo \ existing_for_k`.
            for st in &self.lines[idx].combo.states {
                let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                for sidx in st.valid_shapes.iter_ones() {
                    let mut one = ShapeSet::EMPTY;
                    one.set(sidx);
                    let Some(sh_st) =
                        build_state_with_explicit_pins(&self.root, self.ctx, one, &pe, &pw)
                    else {
                        continue;
                    };
                    let mut rem = vec![sh_st];
                    for ex in &existing_for_k {
                        if ex.valid_shapes.and(one).is_empty() {
                            continue;
                        }
                        let mut nxt = Vec::new();
                        for p in rem {
                            nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, ex));
                        }
                        rem = nxt;
                        if rem.is_empty() {
                            break;
                        }
                    }
                    for p in rem {
                        let w = count_layouts(&p, self.ctx);
                        if w > 0 {
                            cands.push((w, p));
                        }
                    }
                }
            }
        } else {
            // Undertrick rung: single-shape slices of `root \ (combo ∪ forbidden ∪ existing_for_k)`.
            for sidx in self.root.valid_shapes.iter_ones() {
                let mut sh_st = self.root;
                sh_st.valid_shapes = ShapeSet::EMPTY;
                sh_st.valid_shapes.set(sidx);
                sh_st.propagate_forced_pins(self.ctx);
                let mut rem = subtract_combo_from_state(
                    &self.root,
                    self.ctx,
                    &sh_st,
                    &self.lines[idx].combo,
                );
                for f in &self.lines[idx].forbidden {
                    if rem.is_empty() {
                        break;
                    }
                    let mut nxt = Vec::new();
                    for p in rem {
                        if p.valid_shapes.and(f.valid_shapes).is_empty() {
                            nxt.push(p);
                        } else {
                            nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, f));
                        }
                    }
                    rem = nxt;
                }
                for ex in &existing_for_k {
                    if rem.is_empty() {
                        break;
                    }
                    let mut nxt = Vec::new();
                    for p in rem {
                        if p.valid_shapes.and(ex.valid_shapes).is_empty() {
                            nxt.push(p);
                        } else {
                            nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, ex));
                        }
                    }
                    rem = nxt;
                }
                for p in rem {
                    let w = count_layouts(&p, self.ctx);
                    if w > 0 {
                        cands.push((w, p));
                    }
                }
            }
        }

        if cands.is_empty() {
            if !self.lines[idx].rung_exhausted.contains(&k) {
                self.lines[idx].rung_exhausted.push(k);
            }
            self.lines[idx].rung_sweeps = self.lines[idx].rung_sweeps.saturating_add(1);
            return;
        }

        // Priority queue of candidate states `(weight, reverse_seq, state)` so causal 1-pin splits
        // of mixed states (e.g. finesse onside vs offside for overtrick/undertrick rungs) are
        // processed heaviest-first within `pass_node_cap`.
        #[derive(Clone, Eq, PartialEq)]
        struct RungCand {
            weight: u128,
            seq: u32,
            state: State,
        }
        impl Ord for RungCand {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                self.weight
                    .cmp(&other.weight)
                    .then_with(|| other.seq.cmp(&self.seq))
            }
        }
        impl PartialOrd for RungCand {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        let mut cand_heap: BinaryHeap<RungCand> = BinaryHeap::new();
        let mut cand_seq = 0u32;
        for (w, st) in cands {
            cand_heap.push(RungCand {
                weight: w,
                seq: cand_seq,
                state: st,
            });
            cand_seq = cand_seq.wrapping_add(1);
        }

        // Self-contained strategy load: clear ambient hints from other lines so every consulted
        // hint is strictly present in `lines[idx].hint_overlay`.
        self.solver.clear_hint_tt();
        self.solver
            .apply_hint_overlay(&self.lines[idx].hint_overlay);

        let pass_node_cap = match throttled_cap {
            Some(cap) => budget.saturating_mul(3).min(cap),
            None => budget.saturating_mul(6).max(240_000),
        };
        let eff_budget = match throttled_cap {
            Some(cap) => budget.min(cap),
            None => budget,
        };
        let mut pass_nodes = 0u64;
        let mut any_unresolved = false;
        let mut newly_certified: Vec<State> = Vec::new();
        let mut overtrick_upgrades_tried = 0u32;

        while let Some(RungCand {
            state: cand_st, ..
        }) = cand_heap.pop()
        {
            if pass_nodes >= pass_node_cap {
                any_unresolved = true;
                break;
            }
            let Some(probe) = apply_root_lead(&cand_st, self.ctx, first_lead) else {
                continue;
            };
            // (a) Fast read-only strict-hints check (zero writes, never touches `solver.tt`).
            let (fast_ok, fast_nodes) = can_make_union_strict_hints_with_hull(
                std::slice::from_ref(&probe),
                root_eff.valid_shapes,
                self.ctx,
                k,
                &self.solver,
                8_192,
            );
            pass_nodes = pass_nodes.saturating_add(fast_nodes);
            if fast_ok {
                newly_certified.push(cand_st);
                continue;
            }
            // (b) Cheap concrete DD pre-filter at target `k`. If mixed (has both a DD-losing and
            //     DD-winning witness), split causally on a floating honor/card!
            let n_fl: u32 = probe.floating.iter().map(|m| m.count_ones()).sum();
            let (dd_loss, dd_nodes, _) = phase_a_dd_loss(
                &mut self.dd_concrete,
                &probe,
                self.ctx,
                k,
                n_fl,
                eff_budget,
                false,
            );
            pass_nodes = pass_nodes.saturating_add(dd_nodes / 4);
            if let Some(lw) = dd_loss {
                if let Some((ec, wc)) = self.causal_split_for_rung(&cand_st, first_lead, k, Some(lw))
                {
                    let ew = count_layouts(&ec, self.ctx);
                    let ww = count_layouts(&wc, self.ctx);
                    if ew > 0 && ww > 0 {
                        cand_heap.push(RungCand {
                            weight: ew,
                            seq: cand_seq,
                            state: ec,
                        });
                        cand_seq = cand_seq.wrapping_add(1);
                        cand_heap.push(RungCand {
                            weight: ww,
                            seq: cand_seq,
                            state: wc,
                        });
                        cand_seq = cand_seq.wrapping_add(1);
                    }
                }
                continue;
            }
            // (c) Fill empty hint slots without mutating any existing hint (`max_stale_repairs = 0`),
            //     strictly verifying zero-fusion over `root_eff.valid_shapes` (never uses `solver.tt`).
            let tx = self.solver.begin_hint_tx();
            let mut locked = LockedHintSet::new();
            let (strict_ok, strict_nodes) = extend_strict_hints_with_hull(
                std::slice::from_ref(&probe),
                root_eff.valid_shapes,
                &mut locked,
                self.ctx,
                k,
                &mut self.solver,
                eff_budget.max(32_768),
                eff_budget,
                0,
            );
            pass_nodes = pass_nodes.saturating_add(strict_nodes);
            if strict_ok {
                self.solver.finish_hint_tx(tx, true);
                self.solver
                    .drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
                newly_certified.push(cand_st);
            } else {
                let aborted = strict_nodes >= eff_budget.max(32_768);
                self.solver.finish_hint_tx(tx, false);
                if aborted {
                    any_unresolved = true;
                } else {
                    // For overtrick rungs (`k > target`), `hint_overlay` may have locked a lazy
                    // `target`-only continuation (e.g. `♠2 -> ♠A` instead of `♠2 -> ♠Q`). Try an
                    // exact zero-fusion overtrick-preserving strategy upgrade that keeps 100% of
                    // `combo` at `target` while also certifying `cand_st` at `k`!
                    let mut upgraded = false;
                    if k > self.target && overtrick_upgrades_tried < 2 {
                        overtrick_upgrades_tried += 1;
                        let (up_ok, up_nodes) = self.try_overtrick_strategy_upgrade(
                            idx,
                            first_lead,
                            &root_eff,
                            &cand_st,
                            &probe,
                            k,
                            eff_budget,
                        );
                        pass_nodes = pass_nodes.saturating_add(up_nodes);
                        if up_ok {
                            newly_certified.push(cand_st);
                            upgraded = true;
                        }
                    }
                    if !upgraded {
                        if let Some((ec, wc)) =
                            self.causal_split_for_rung(&cand_st, first_lead, k, None)
                        {
                            let ew = count_layouts(&ec, self.ctx);
                            let ww = count_layouts(&wc, self.ctx);
                            if ew > 0 && ww > 0 {
                                cand_heap.push(RungCand {
                                    weight: ew,
                                    seq: cand_seq,
                                    state: ec,
                                });
                                cand_seq = cand_seq.wrapping_add(1);
                                cand_heap.push(RungCand {
                                    weight: ww,
                                    seq: cand_seq,
                                    state: wc,
                                });
                                cand_seq = cand_seq.wrapping_add(1);
                            }
                        }
                    }
                }
            }
        }

        // Insert newly certified states into rung `k` and propagate downward by trick monotonicity
        // (`>= k` implies `>= j` for all active `j <= k` on the same side of `target`).
        if !newly_certified.is_empty() {
            let prop_rungs: Vec<u8> = active_rungs
                .iter()
                .copied()
                .filter(|&j| {
                    if k < self.target {
                        j <= k
                    } else {
                        j > self.target && j <= k
                    }
                })
                .collect();
            let combo_snapshot = if k < self.target {
                Some(self.lines[idx].combo.clone())
            } else {
                None
            };
            for j in prop_rungs {
                let pos = match self.lines[idx]
                    .rung_states
                    .iter()
                    .position(|(rk, _, _)| *rk == j)
                {
                    Some(p) => p,
                    None => {
                        self.lines[idx].rung_states.push((j, Vec::new(), 0));
                        self.lines[idx].rung_states.len() - 1
                    }
                };
                let (_, ref mut states, ref mut layouts) = self.lines[idx].rung_states[pos];
                for &st in &newly_certified {
                    insert_disjoint_into_rung(
                        &self.root,
                        self.ctx,
                        states,
                        layouts,
                        combo_snapshot.as_ref(),
                        st,
                    );
                }
            }
        }

        if any_unresolved {
            if throttled_cap.is_none_or(|cap| budget < cap) {
                let next_b = budget.saturating_mul(2).min(u64::MAX / 2);
                if let Some(entry) = self.lines[idx]
                    .rung_budgets
                    .iter_mut()
                    .find(|(rk, _)| *rk == k)
                {
                    entry.1 = next_b;
                } else {
                    self.lines[idx].rung_budgets.push((k, next_b));
                }
            }
        } else if !self.lines[idx].rung_exhausted.contains(&k) {
            self.lines[idx].rung_exhausted.push(k);
        }
        self.lines[idx].rung_sweeps = self.lines[idx].rung_sweeps.saturating_add(1);
    }

    /// Public summary of active lines for multi-target payoff consumers:
    /// `(line_id, root_lead, lb_payoff, ub_payoff, rung_layouts)` sorted descending by `lb_payoff`.
    pub fn line_payoff_summary(&self) -> Vec<(usize, Option<Card>, f64, f64, Vec<(u8, u128)>)> {
        let max_tricks = self.max_possible_tricks();
        let mut out: Vec<_> = self
            .lines
            .iter()
            .map(|l| {
                let lb_e = self.line_lb_payoff(l);
                let ub_e = self.line_ub_payoff(l);
                let rungs = l.active_rung_layouts(
                    self.marginal_payoff.as_ref(),
                    self.target,
                    self.root.tricks_ns,
                    max_tricks,
                    self.total_layouts,
                );
                (l.id, l.root_lead, lb_e, ub_e, rungs)
            })
            .collect();
        out.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
        });
        out
    }

    /// Returns `(k, certified_layouts)` for the best active line matching `lead`.
    pub fn rung_layouts_for_lead(&self, lead: Option<Card>) -> Vec<(u8, u128)> {
        let max_tricks = self.max_possible_tricks();
        let best = self
            .lines
            .iter()
            .filter(|l| l.root_lead == lead)
            .max_by(|a, b| {
                self.line_lb_payoff(a)
                    .total_cmp(&self.line_lb_payoff(b))
                    .then_with(|| a.lb().cmp(&b.lb()))
                    .then_with(|| b.id.cmp(&a.id))
            });
        best.map(|l| {
            l.active_rung_layouts(
                self.marginal_payoff.as_ref(),
                self.target,
                self.root.tricks_ns,
                max_tricks,
                self.total_layouts,
            )
        })
        .unwrap_or_default()
    }

    /// Returns the self-contained public-information strategy hint map (`public_strategy_key -> Card`)
    /// certifying `line_id`'s primary target `C_T` and all secondary rungs.
    pub fn line_hint_overlay(&self, line_id: usize) -> Option<&FastHashMap<u64, Card>> {
        self.lines
            .iter()
            .find(|l| l.id == line_id)
            .map(|l| &l.hint_overlay)
    }

    /// Returns certified secondary rung states `(k, states)` for `line_id` (excluding primary `target`).
    pub fn line_rung_states(&self, line_id: usize) -> Option<Vec<(u8, Vec<State>)>> {
        self.lines.iter().find(|l| l.id == line_id).map(|l| {
            l.rung_states
                .iter()
                .map(|(k, v, _)| (*k, v.clone()))
                .collect()
        })
    }
}
