//! Global double-dummy partition, root-lead discovery, and causal/PV splitting.

use super::*;

impl<'a> WorklistSymbolicSuitPlay<'a> {
    pub(super) fn do_root_check(&mut self) -> bool {
        // Fast concrete witness probe first.
        let shared = SharedState::from_state(&self.root, self.ctx);
        let witnesses = extract_up_to_two_witnesses(&self.root, self.ctx);
        let mut all_win = !witnesses.is_empty();
        let mut all_lose = !witnesses.is_empty();
        for &(ew, ww) in &witnesses {
            self.dd_concrete.reset_search_limits(Some(100_000));
            let (ok, _) = self
                .dd_concrete
                .can_make(&shared.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok {
                    all_lose = false;
                } else {
                    all_win = false;
                }
            }
        }
        if all_win {
            self.solver
                .reset_search_limits(Some(self.cfg.initial_dd_win_budget));
            let (ok, _) = self.solver.can_make(&self.root, self.ctx, self.target);
            if !self.solver.aborted() && ok {
                let leads = extract_line_leads(
                    &self.root,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    self.cfg.initial_dd_win_budget.min(150_000),
                );
                self.dd_win_layouts = self.total_layouts;
                self.dd_unknown_layouts = 0;
                self.spawn_line(self.root, leads);
                if let Some(l) = self.lines.first_mut() {
                    l.pending_live.clear();
                    l.pending_dead.clear();
                    l.pending_layouts = 0;
                }
                self.done = true;
                return true;
            }
        }
        if all_lose {
            let (ce, ab, _) = can_ever_make_fast_with_tt_nodes(
                &self.root,
                self.ctx,
                self.target,
                self.cfg.initial_dd_dead_budget,
                &mut self.dd_concrete,
                &mut self.dead_tt,
                None,
            );
            if !ab && !ce {
                self.dd_dead_layouts = self.total_layouts;
                self.dd_unknown_layouts = 0;
                self.done = true;
                return true;
            }
        }

        // Seed GlobalPartition with one unpinned item per valid shape (sorted by weight in the
        // heap), so unpinned winning shapes (e.g. ♥3-3, ♣3-3) certify immediately before honor
        // pins shatter them, and dead shapes certify cleanly!
        let mut shape_seeds: Vec<(u128, State)> = Vec::new();
        for sidx in self.root.valid_shapes.iter_ones() {
            let mut sh_st = self.root;
            sh_st.valid_shapes = ShapeSet::EMPTY;
            sh_st.valid_shapes.set(sidx);
            sh_st.propagate_forced_pins(self.ctx);
            let w = count_layouts(&sh_st, self.ctx);
            if w > 0 {
                shape_seeds.push((w, sh_st));
            }
        }
        if shape_seeds.is_empty() {
            self.done = true;
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if shape_seeds.len() >= 8 && parallel_phase_a::is_parallel() {
            let prescreen_b = (self.cfg.initial_dd_dead_budget / 4).max(20_000);
            let batch: Vec<(State, u64)> = shape_seeds
                .iter()
                .map(|&(_, st)| (st, prescreen_b))
                .collect();
            let outcomes = parallel_phase_a::run_dd_dead_batch(&batch, self.ctx, self.target);
            for ((w, sh_st), out) in shape_seeds.into_iter().zip(outcomes) {
                match out {
                    parallel_phase_a::DdDeadOutcome::ProvenDead => {
                        self.record_dd_dead(&sh_st, w);
                    }
                    parallel_phase_a::DdDeadOutcome::AllWitnessesLost => {
                        self.push_global_item(0, w, self.cfg.initial_dd_dead_budget, sh_st);
                    }
                    parallel_phase_a::DdDeadOutcome::HasWinOrAbort => {
                        self.push_global_item(1, w, self.cfg.initial_dd_win_budget, sh_st);
                    }
                }
            }
            self.check_done();
            return true;
        }
        for (w, sh_st) in shape_seeds {
            self.push_global_item(1, w, self.cfg.initial_dd_win_budget, sh_st);
        }
        true
    }

    pub(super) fn push_global_item(&mut self, win_tier: u8, weight: u128, budget: u64, state: State) {
        if weight == 0 {
            return;
        }
        let item = GlobalWorkItem {
            win_tier,
            weight,
            budget,
            seq: self.dd_seq,
            state,
        };
        self.dd_seq = self.dd_seq.wrapping_add(1);
        if win_tier == 0 {
            self.dead_heap.push(item);
        } else {
            self.dd_heap.push(item);
        }
    }

    pub(super) fn record_dd_dead(&mut self, st: &State, weight: u128) {
        self.dd_dead_layouts = self.dd_dead_layouts.saturating_add(weight);
        self.dd_unknown_layouts = self.dd_unknown_layouts.saturating_sub(weight);
        let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
        if pe == [0; 4] && pw == [0; 4] {
            for sidx in st.valid_shapes.iter_ones() {
                self.dead_shapes.set(sidx);
            }
        }
        // Prune from every active line's pending heaps (tightens UB of all lines!).
        for line in &mut self.lines {
            line.subtract_from_pending(&self.root, self.ctx, st);
        }
    }

    /// Collects ALL causally decisive honor refinements `(base_pe | p_pe, base_pw | p_pw)` on
    /// `state` (evaluated after `first_lead`) via **Causal Pin Duality** (~0.3ms/honor):
    /// 1. Conjunctive sensitivity (`WIN -> LOSS` on `win_ws`): exposes necessary honors in `A ∧ B`.
    /// 2. Disjunctive sensitivity (`LOSS -> WIN` on `loss_w`): exposes sufficient honors in `A ∨ B`
    ///    (e.g. both `♦K(E)` and `♣Q(W)` when a winning witness happens to satisfy both!).
    pub(super) fn discover_causal_pins(
        &mut self,
        idx: usize,
        state: &State,
        first_lead: Option<Card>,
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
        loss_w: Option<([SuitMask; 4], [SuitMask; 4])>,
        base_pe: [u16; 4],
        base_pw: [u16; 4],
        sweep_budget: u64,
        solo_1pin_only: bool,
    ) -> Vec<([u16; 4], [u16; 4])> {
        let mut out: Vec<([u16; 4], [u16; 4])> = Vec::new();
        if state.valid_shapes.iter_ones().count() != 1 || (win_ws.is_empty() && loss_w.is_none()) {
            return out;
        }
        let eval_st = match first_lead {
            Some(c0) => state.apply_move(self.ctx, c0).unwrap_or(*state),
            None => *state,
        };
        let shared = SharedState::from_state(&eval_st, self.ctx);
        let dd_b = (sweep_budget / 3).max(100_000);
        let cand_masks = [
            state.floating_stopper_candidates(0),
            state.floating_stopper_candidates(1),
            state.floating_stopper_candidates(2),
            state.floating_stopper_candidates(3),
        ];
        for &(w_ew, w_ww) in win_ws {
            for s in 0..4 {
                let mut m = cand_masks[s];
                while m != 0 {
                    let r = 15 - m.leading_zeros() as u8;
                    let bit = 1u16 << r;
                    m ^= bit;
                    let in_e = (w_ew[s] & bit) != 0;
                    let mut pe = base_pe;
                    let mut pw = base_pw;
                    if in_e {
                        pe[s] |= bit;
                    } else {
                        pw[s] |= bit;
                    }
                    let (chk_pe, chk_pw) = if solo_1pin_only {
                        let (mut se, mut sw) = ([0u16; 4], [0u16; 4]);
                        if in_e {
                            se[s] = bit;
                        } else {
                            sw[s] = bit;
                        }
                        (se, sw)
                    } else {
                        (pe, pw)
                    };
                    if self
                        .lines[idx]
                        .swept_pins
                        .get(&(chk_pe, chk_pw))
                        .is_some_and(|&prev_b| prev_b >= sweep_budget)
                        || out.contains(&(pe, pw))
                    {
                        continue;
                    }
                    let Some((e2, w2)) =
                        swap_floating_card(w_ew, w_ww, state.floating[s], s, bit, in_e)
                    else {
                        continue;
                    };
                    self.dd_concrete.reset_search_limits(Some(dd_b));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(e2, w2), self.target);
                    if !self.dd_concrete.aborted() && !ok {
                        out.push((pe, pw));
                    }
                }
            }
        }
        // Dual pass: flip stopper candidates on `loss_w` (`LOSS -> WIN`) to expose disjunctive pins `A ∨ B`.
        if let Some((l_ew, l_ww)) = loss_w {
            for s in 0..4 {
                let mut m = cand_masks[s];
                while m != 0 {
                    let r = 15 - m.leading_zeros() as u8;
                    let bit = 1u16 << r;
                    m ^= bit;
                    let currently_in_e = (l_ew[s] & bit) != 0;
                    let target_in_e = !currently_in_e;
                    let mut pe = base_pe;
                    let mut pw = base_pw;
                    if target_in_e {
                        pe[s] |= bit;
                    } else {
                        pw[s] |= bit;
                    }
                    let (chk_pe, chk_pw) = if solo_1pin_only {
                        let (mut se, mut sw) = ([0u16; 4], [0u16; 4]);
                        if target_in_e {
                            se[s] = bit;
                        } else {
                            sw[s] = bit;
                        }
                        (se, sw)
                    } else {
                        (pe, pw)
                    };
                    if self
                        .lines[idx]
                        .swept_pins
                        .get(&(chk_pe, chk_pw))
                        .is_some_and(|&prev_b| prev_b >= sweep_budget)
                        || out.contains(&(pe, pw))
                    {
                        continue;
                    }
                    let Some((e2, w2)) =
                        swap_floating_card(l_ew, l_ww, state.floating[s], s, bit, currently_in_e)
                    else {
                        continue;
                    };
                    self.dd_concrete.reset_search_limits(Some(dd_b));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(e2, w2), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        out.push((pe, pw));
                    }
                }
            }
        }
        // Order discovered pins by relative depth from suit master ascending (`0` = current master
        // of its suit, preserving WIN->LOSS before LOSS->WIN on ties; rank-isomorphism invariant).
        let added_depth = |p: &([u16; 4], [u16; 4])| -> u8 {
            let mut best = u8::MAX;
            for s in 0..4 {
                let added = (p.0[s] & !base_pe[s]) | (p.1[s] & !base_pw[s]);
                if added != 0 {
                    let r = 15 - added.leading_zeros() as u8;
                    best = best.min(state.higher_live_count(s, r));
                }
            }
            best
        };
        out.sort_by_key(added_depth);
        out
    }

    /// Counterfactual causal split: given one or more concrete DD-winning witnesses `win_ws` on a
    /// single-shape region, tests flipping floating cards (swapping with a same-suit partner card
    /// to preserve suit lengths) via fast concrete DD (~0.3ms) to find a causally decisive card
    /// that turns a winning witness into a loss (e.g. `♦K` or `♣Q` instead of an irrelevant `♠Q`)!
    /// Returns `(win_child, lose_child, proved_mixed)`:
    /// - `proved_mixed == true` means a concrete DD-losing layout inside `state` was found, so
    ///   `state` is **mathematically proven NOT 100% SD-winnable** and must be split immediately
    ///   (zero wasted budget escalation!).
    /// - `proved_mixed == false` means no single-card flip lost DD (fallback guided split).
    pub(super) fn split_region_causal(
        &mut self,
        state: &State,
        first_lead: Option<Card>,
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
        loss_w: Option<([SuitMask; 4], [SuitMask; 4])>,
    ) -> Option<(State, State, bool)> {
        if state.valid_shapes.iter_ones().count() == 1 && !win_ws.is_empty() {
            let eval_st = match first_lead {
                Some(c0) => state.apply_move(self.ctx, c0).unwrap_or(*state),
                None => *state,
            };
            let shared = SharedState::from_state(&eval_st, self.ctx);
            let (base_pe, base_pw) = explicit_pins_relative_to_root(state, &self.root, self.ctx);
            let mut first_win_loss: Option<(State, State)> = None;
            'win_loss: for &(w_ew, w_ww) in win_ws {
                // Prefer cards that differ from `loss_w` if available; otherwise test all floating
                // cards (highest rank first) on `w_ew`.
                let mut cand_cards: Vec<(u8, usize, u16, bool)> = Vec::new();
                for s in 0..4 {
                    let mask = if let Some((l_ew, _)) = loss_w {
                        let d = (w_ew[s] ^ l_ew[s]) & state.floating[s];
                        if d != 0 { d } else { state.floating[s] }
                    } else {
                        state.floating[s]
                    };
                    let mut m = mask;
                    while m != 0 {
                        let r = 15 - m.leading_zeros() as u8;
                        let bit = 1u16 << r;
                        m ^= bit;
                        let in_e = (w_ew[s] & bit) != 0;
                        cand_cards.push((state.higher_live_count(s, r), s, bit, in_e));
                    }
                }
                cand_cards.sort_unstable_by_key(|c| (c.0, c.1));
                for &(_, s, bit, in_e) in &cand_cards {
                    let Some((e2, w2)) =
                        swap_floating_card(w_ew, w_ww, state.floating[s], s, bit, in_e)
                    else {
                        continue;
                    };
                    self.dd_concrete.reset_search_limits(Some(150_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(e2, w2), self.target);
                    if !self.dd_concrete.aborted() && !ok {
                        let mut pe_l = base_pe;
                        let mut pw_r = base_pw;
                        pe_l[s] |= bit;
                        pw_r[s] |= bit;
                        if let (Some(east_st), Some(west_st)) = (
                            build_state_with_explicit_pins(
                                &self.root,
                                self.ctx,
                                state.valid_shapes,
                                &pe_l,
                                &base_pw,
                            ),
                            build_state_with_explicit_pins(
                                &self.root,
                                self.ctx,
                                state.valid_shapes,
                                &base_pe,
                                &pw_r,
                            ),
                        ) {
                            let (win_st, lose_st) = if in_e {
                                (east_st, west_st)
                            } else {
                                (west_st, east_st)
                            };
                            if loss_w.is_none() || first_lead.is_some() || !self.lines.is_empty() {
                                return Some((win_st, lose_st, true));
                            }
                            let cov = self.extract_covering_witnesses(&win_st);
                            let all_cov_win = !cov.is_empty()
                                && cov.iter().all(|&(ce, cw)| {
                                    self.dd_concrete.reset_search_limits(Some(80_000));
                                    let (cok, _) = self
                                        .dd_concrete
                                        .can_make(&shared.to_dd_state(ce, cw), self.target);
                                    !self.dd_concrete.aborted() && cok
                                });
                            if all_cov_win {
                                return Some((win_st, lose_st, true));
                            }
                            first_win_loss = Some((win_st, lose_st));
                            break 'win_loss;
                        }
                    }
                }
            }
            // Dual causal split (`LOSS -> WIN`): when `win_ws` satisfies a disjunction `A ∨ B`
            // (or only a non-pure multi-pin `WIN -> LOSS` flip fired), test single-card flips on
            // `loss_w` among cards differing from `win_ws[0]` (highest rank first) so any pure
            // 1-pin sufficient honor (`0` covering-witness DD losses) is chosen ahead of a sliver.
            if let Some((l_ew, l_ww)) = loss_w {
                let (w0_ew, _) = win_ws[0];
                let mut diff_cards: Vec<(u8, usize, u16, bool)> = Vec::new();
                for s in 0..4 {
                    let mut m = (w0_ew[s] ^ l_ew[s]) & state.floating[s];
                    while m != 0 {
                        let r = 15 - m.leading_zeros() as u8;
                        let bit = 1u16 << r;
                        m ^= bit;
                        let loss_in_e = (l_ew[s] & bit) != 0;
                        diff_cards.push((state.higher_live_count(s, r), s, bit, loss_in_e));
                    }
                }
                diff_cards.sort_unstable_by_key(|&(hl, s, _, _)| (hl, s));
                let mut first_dual: Option<(State, State)> = None;
                for &(_, s, bit, loss_in_e) in &diff_cards {
                    let Some((e2, w2)) =
                        swap_floating_card(l_ew, l_ww, state.floating[s], s, bit, loss_in_e)
                    else {
                        continue;
                    };
                    self.dd_concrete.reset_search_limits(Some(150_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(e2, w2), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        let mut pe_l = base_pe;
                        let mut pw_r = base_pw;
                        pe_l[s] |= bit;
                        pw_r[s] |= bit;
                        if let (Some(east_st), Some(west_st)) = (
                            build_state_with_explicit_pins(
                                &self.root,
                                self.ctx,
                                state.valid_shapes,
                                &pe_l,
                                &base_pw,
                            ),
                            build_state_with_explicit_pins(
                                &self.root,
                                self.ctx,
                                state.valid_shapes,
                                &base_pe,
                                &pw_r,
                            ),
                        ) {
                            let (win_st, lose_st) = if !loss_in_e {
                                (east_st, west_st)
                            } else {
                                (west_st, east_st)
                            };
                            let cov = self.extract_covering_witnesses(&win_st);
                            let all_cov_win = !cov.is_empty()
                                && cov.iter().all(|&(ce, cw)| {
                                    self.dd_concrete.reset_search_limits(Some(150_000));
                                    let (cok, _) = self
                                        .dd_concrete
                                        .can_make(&shared.to_dd_state(ce, cw), self.target);
                                    !self.dd_concrete.aborted() && cok
                                });
                            if all_cov_win {
                                return Some((win_st, lose_st, true));
                            }
                            if first_dual.is_none() {
                                first_dual = Some((win_st, lose_st));
                            }
                        }
                    }
                }
                if let Some((ws, ls)) = first_win_loss.or(first_dual) {
                    return Some((ws, ls, true));
                }
            } else if let Some((ws, ls)) = first_win_loss {
                return Some((ws, ls, true));
            }
            // Counterfactual DD-PV divergence split (when `loss_w.is_none()` and no 1-card flip on
            // `win_ws` lost DD — e.g. a 100% DD-live two-way guess `E:Q ∨ W:Q` or multi-lead
            // disjunction `(lead1 ∧ A) ∨ (lead2 ∧ B)`): walk `w0`'s winning DD line alongside an
            // opposing witness `w1` until the first declarer play `dc` that fails on `w1`, then
            // causally isolate the floating card separating `w0` from `w1` after `dc`.
            if loss_w.is_none() && win_ws.len() >= 2 {
                if let Some(pair) =
                    self.split_by_pv_divergence(state, &eval_st, &base_pe, &base_pw, win_ws)
                {
                    return Some(pair);
                }
            }
        }
        if let (Some(&(w_ew, _)), Some((l_ew, _))) = (win_ws.first(), loss_w) {
            if let Some((_, left, right)) =
                split_dd_region_guided(state, self.ctx, Some((&w_ew, &l_ew)))
            {
                return Some((left, right, true));
            }
        }
        split_dd_region_guided(state, self.ctx, None).map(|(_, l, r)| (l, r, false))
    }

    pub(super) fn split_by_pv_divergence(
        &mut self,
        state: &State,
        eval_st: &State,
        base_pe: &[u16; 4],
        base_pw: &[u16; 4],
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
    ) -> Option<(State, State, bool)> {
        self.split_by_pv_divergence_pins(state, eval_st, base_pe, base_pw, win_ws, false)
            .map(|(l, r, _)| (l, r, true))
    }

    pub(super) fn split_by_pv_divergence_pins(
        &mut self,
        state: &State,
        eval_st: &State,
        base_pe: &[u16; 4],
        base_pw: &[u16; 4],
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
        obey_hints: bool,
    ) -> Option<(State, State, Vec<([u16; 4], [u16; 4])>)> {
        if win_ws.len() < 2 {
            return None;
        }
        let (mut e0, mut w0) = win_ws[0];
        let (mut e1, mut w1) = win_ws[1..]
            .iter()
            .copied()
            .max_by_key(|&(ea, _)| {
                (0..4)
                    .map(|s| ((ea[s] ^ e0[s]) & state.floating[s]).count_ones())
                    .sum::<u32>()
            })?;
        let mut cur_sym = *eval_st;
        for _ in 0..48 {
            if cur_sym.tricks_ns >= self.target || cur_sym.remaining_tricks_ctx(self.ctx) == 0 {
                break;
            }
            let cp = cur_sym.current_player();
            if cp.is_declarer_side() {
                let hinted = if obey_hints {
                    self.solver
                        .probe_strategy_hint(&cur_sym, self.ctx.trump)
                        .filter(|&hc| cur_sym.apply_move(self.ctx, hc).is_some())
                } else {
                    None
                };
                let dc = if let Some(hc) = hinted {
                    hc
                } else {
                    let sh = SharedState::from_state(&cur_sym, self.ctx);
                    self.dd_concrete.reset_search_limits(Some(50_000));
                    let (ok0, mv0, _) = self
                        .dd_concrete
                        .can_make_full(&sh.to_dd_state(e0, w0), self.target);
                    if self.dd_concrete.aborted() || !ok0 {
                        break;
                    }
                    mv0?
                };
                let next_sym = cur_sym.apply_move(self.ctx, dc)?;
                if hinted.is_none() {
                    let nsh = SharedState::from_state(&next_sym, self.ctx);
                    self.dd_concrete.reset_search_limits(Some(50_000));
                    let (ok1, _) = self
                        .dd_concrete
                        .can_make(&nsh.to_dd_state(e1, w1), self.target);
                    if self.dd_concrete.aborted() {
                        break;
                    }
                    if !ok1 {
                        let mut diffs: Vec<(u32, usize, u16, bool)> = Vec::new();
                        for s in 0..4 {
                            let live_s = next_sym.live_cards_in_suit(s);
                            let mut m = (e0[s] ^ e1[s]) & state.floating[s] & next_sym.floating[s];
                            while m != 0 {
                                let r = 15 - m.leading_zeros() as u8;
                                let bit = 1u16 << r;
                                m ^= bit;
                                diffs.push((
                                    (live_s & (bit - 1)).count_ones(),
                                    s,
                                    bit,
                                    (e0[s] & bit) != 0,
                                ));
                            }
                        }
                        diffs.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                        let mut split_choice: Option<(usize, u16, bool)> = None;
                        let mut pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
                        let make_pin = |s: usize, bit: u16, in_e: bool| {
                            let (mut pe, mut pw) = (*base_pe, *base_pw);
                            if in_e {
                                pe[s] |= bit;
                            } else {
                                pw[s] |= bit;
                            }
                            (pe, pw)
                        };
                        // 1. Disjunctive `LOSS -> WIN` flips on `w1` (exposes standalone 1-pin rescues).
                        for &(_, s, bit, in_e0) in &diffs {
                            let Some((eb, wb)) =
                                swap_floating_card(e1, w1, next_sym.floating[s], s, bit, !in_e0)
                            else {
                                continue;
                            };
                            self.dd_concrete.reset_search_limits(Some(50_000));
                            let (okb, _) = self
                                .dd_concrete
                                .can_make(&nsh.to_dd_state(eb, wb), self.target);
                            if !self.dd_concrete.aborted() && okb {
                                if split_choice.is_none() {
                                    split_choice = Some((s, bit, in_e0));
                                }
                                let p = make_pin(s, bit, in_e0);
                                if !pins.contains(&p) {
                                    pins.push(p);
                                    if pins.len() >= 4 {
                                        break;
                                    }
                                }
                            }
                        }
                        // 2. Conjunctive `WIN -> LOSS` flips on `w0`.
                        if pins.len() < 4 {
                            for &(_, s, bit, in_e0) in &diffs {
                                let p = make_pin(s, bit, in_e0);
                                if pins.contains(&p) {
                                    continue;
                                }
                                let Some((ea, wa)) =
                                    swap_floating_card(e0, w0, next_sym.floating[s], s, bit, in_e0)
                                else {
                                    continue;
                                };
                                self.dd_concrete.reset_search_limits(Some(50_000));
                                let (oka, _) = self
                                    .dd_concrete
                                    .can_make(&nsh.to_dd_state(ea, wa), self.target);
                                if !self.dd_concrete.aborted() && !oka {
                                    if split_choice.is_none() {
                                        split_choice = Some((s, bit, in_e0));
                                    }
                                    pins.push(p);
                                    if pins.len() >= 4 {
                                        break;
                                    }
                                }
                            }
                        }
                        let (s, bit, win_in_e) = split_choice?;
                        let (mut pe_l, mut pw_r) = (*base_pe, *base_pw);
                        pe_l[s] |= bit;
                        pw_r[s] |= bit;
                        let est = build_state_with_explicit_pins(
                            &self.root,
                            self.ctx,
                            state.valid_shapes,
                            &pe_l,
                            base_pw,
                        )?;
                        let wst = build_state_with_explicit_pins(
                            &self.root,
                            self.ctx,
                            state.valid_shapes,
                            base_pe,
                            &pw_r,
                        )?;
                        return Some(if win_in_e {
                            (est, wst, pins)
                        } else {
                            (wst, est, pins)
                        });
                    }
                }
                cur_sym = next_sym;
            } else {
                let is_east = cp == crate::types::Player::East;
                let (h0, o0, h1, o1) = if is_east {
                    (&mut e0, &mut w0, &mut e1, &mut w1)
                } else {
                    (&mut w0, &mut e0, &mut w1, &mut e1)
                };
                let _ = o0;
                let cs = if cur_sym.trick_len > 0 {
                    let ls = cur_sym.trick_cards[0].suit_idx();
                    if h0[ls] != 0 && h1[ls] != 0 {
                        Some(ls)
                    } else if h0[ls] == 0 && h1[ls] == 0 {
                        (0..4)
                            .find(|&s| (h0[s] & h1[s]) != 0)
                            .or_else(|| (0..4).find(|&s| h0[s] != 0 && h1[s] != 0))
                    } else {
                        None
                    }
                } else {
                    (0..4)
                        .find(|&s| (h0[s] & h1[s]) != 0)
                        .or_else(|| (0..4).find(|&s| h0[s] != 0 && h1[s] != 0))
                }?;
                let shared_m = h0[cs] & h1[cs];
                let r = if shared_m != 0 {
                    shared_m.trailing_zeros() as u8
                } else {
                    // Disjoint extremes (e.g. `low-to-East` vs `high-to-East`): align a floating
                    // low spot card `r0` from `o1[cs]` with `h1[cs]`'s lowest floating card `r1`,
                    // preserving suit lengths and every high honor in `(e1, w1)`.
                    let fl = cur_sym.floating[cs];
                    let m0 = h0[cs] & o1[cs] & fl;
                    let m1 = h1[cs] & fl;
                    if m0 == 0 || m1 == 0 {
                        return None;
                    }
                    let r0 = m0.trailing_zeros() as u8;
                    let r1 = m1.trailing_zeros() as u8;
                    let swap = (1u16 << r0) | (1u16 << r1);
                    h1[cs] ^= swap;
                    o1[cs] ^= swap;
                    r0
                };
                let bit = 1u16 << r;
                let card = Card::new(crate::types::Suit::from_usize(cs), r);
                cur_sym = cur_sym.apply_move(self.ctx, card)?;
                h0[cs] ^= bit;
                h1[cs] ^= bit;
            }
        }
        None
    }

        /// Generates up to 6 deterministic concrete witnesses forming a strength-2 covering array over
    /// the 4 suits: for every pair of suits `(s1, s2)`, all 4 honor-orientation combinations
    /// `(E,E), (E,W), (W,E), (W,W)` are tested! This immediately exposes opposite-direction
    /// 2-finesse disjunctions (e.g. `♦K(E) ∨ ♣Q(W)`) in ~1ms instead of falsely passing 2/2.
    pub(super) fn extract_covering_witnesses(&self, st: &State) -> Vec<([SuitMask; 4], [SuitMask; 4])> {
        covering_witnesses_for(st, self.ctx)
    }

    pub(super) fn do_global_dd_step(&mut self) {
        // Deficit-based dead/live interleaving: 1:4 during bootstrap, 1:2 once lines exist.
        let dead_ratio = if self.lines.is_empty() { 3u64 } else { 1u64 };
        let use_dead = !self.dead_heap.is_empty()
            && (self.dd_heap.is_empty()
                || self.sched.global_dead_steps.saturating_mul(dead_ratio)
                    < self.sched.global_live_steps);
        if use_dead {
            self.sched.global_dead_steps = self.sched.global_dead_steps.saturating_add(1);
        } else {
            self.sched.global_live_steps = self.sched.global_live_steps.saturating_add(1);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if use_dead && self.dead_heap.len() >= 4 && parallel_phase_a::is_parallel() {
            let mut popped = Vec::with_capacity(16);
            while popped.len() < 16 {
                let Some(it) = self.dead_heap.pop() else {
                    break;
                };
                popped.push(it);
            }
            let batch: Vec<(State, u64)> = popped
                .iter()
                .map(|it| {
                    let n_fl: u32 = it.state.floating.iter().map(|m| m.count_ones()).sum();
                    let eb = if n_fl > 18 {
                        (it.budget / 4).max(20_000)
                    } else {
                        it.budget
                    };
                    (it.state, eb)
                })
                .collect();
            let outcomes = parallel_phase_a::run_dd_dead_batch(&batch, self.ctx, self.target);
            for (it, out) in popped.into_iter().zip(outcomes) {
                match out {
                    parallel_phase_a::DdDeadOutcome::ProvenDead => {
                        self.record_dd_dead(&it.state, it.weight);
                    }
                    parallel_phase_a::DdDeadOutcome::AllWitnessesLost => {
                        if it.weight == 1 {
                            self.record_dd_dead(&it.state, it.weight);
                            continue;
                        }
                        if let Some((_, left, right)) =
                            split_dd_region_guided(&it.state, self.ctx, None)
                        {
                            let wl = count_layouts(&left, self.ctx);
                            let wr = count_layouts(&right, self.ctx);
                            if wl > 0 && wr > 0 && wl + wr == it.weight {
                                self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                                self.push_global_item(
                                    0,
                                    wl,
                                    self.cfg.initial_dd_dead_budget,
                                    left,
                                );
                                self.push_global_item(
                                    0,
                                    wr,
                                    self.cfg.initial_dd_dead_budget,
                                    right,
                                );
                                continue;
                            }
                        }
                        self.push_global_item(
                            0,
                            it.weight,
                            escalate_budget(it.budget),
                            it.state,
                        );
                    }
                    parallel_phase_a::DdDeadOutcome::HasWinOrAbort => {
                        self.push_global_item(1, it.weight, it.budget, it.state);
                    }
                }
            }
            return;
        }
        let Some(item) = (if use_dead {
            self.dead_heap.pop()
        } else {
            self.dd_heap.pop()
        }) else {
            return;
        };

        let st = item.state;
        let w = item.weight;
        let shared = SharedState::from_state(&st, self.ctx);
        let witnesses = extract_up_to_two_witnesses(&st, self.ctx);
        let mut any_win = false;
        let mut any_lose = false;
        let mut win_ws: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
        let mut first_loss_witness: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        let dd_lim = item.budget.max(100_000);
        for &(ew, ww) in &witnesses {
            self.dd_concrete.reset_search_limits(Some(dd_lim));
            let (ok, _) = self
                .dd_concrete
                .can_make(&shared.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok {
                    any_win = true;
                    win_ws.push((ew, ww));
                } else {
                    any_lose = true;
                    if first_loss_witness.is_none() {
                        first_loss_witness = Some((ew, ww));
                    }
                }
            }
        }
        let n_fl_st: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
        // Match `do_line_residual_step` witness coverage on large single-shape regions:
        // 1. If both low-to-East witnesses lost, probe the antipodal high-to-East witness (~0.2ms)
        //    so East-honor-dependent lines split immediately instead of diverting to `dead_heap`.
        // 2. If both extreme witnesses won, probe the OA(8,4,2,3) strength-3 covering array (~0.8ms)
        //    so opposite-direction 2/3-suit disjunctions split causally instead of burning millions
        //    of symbolic nodes on unpinned aborts.
        if (!self.lines.is_empty() || item.win_tier >= 2 || self.step_count >= 2)
            && !any_win
            && any_lose
            && n_fl_st > 12
        {
            if let Some((ew, ww)) = high_to_east_witness(&st, self.ctx) {
                if !witnesses.contains(&(ew, ww)) {
                    self.dd_concrete.reset_search_limits(Some(80_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        any_win = true;
                        win_ws.push((ew, ww));
                    }
                }
            }
            // If no line has spawned after the initial shapes, also probe the OA(8,4,2,3) covering
            // array on substantial single-shape regions (~0.4ms) so mixed East+West honor contracts
            // (where both all-W and all-E lose DD) split causally instead of emptying into `dead_heap`.
            if !any_win
                && self.lines.is_empty()
                && self.step_count >= 2
                && st.valid_shapes.single_index().is_some()
                && w.saturating_mul(128) >= self.total_layouts
            {
                for (ew, ww) in self.extract_covering_witnesses(&st) {
                    if witnesses.contains(&(ew, ww)) {
                        continue;
                    }
                    self.dd_concrete.reset_search_limits(Some(60_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        any_win = true;
                        win_ws.push((ew, ww));
                        break;
                    }
                }
            }
        } else if any_win && !any_lose && n_fl_st > 14 {
            for (ew, ww) in self.extract_covering_witnesses(&st) {
                if witnesses.contains(&(ew, ww)) {
                    continue;
                }
                self.dd_concrete.reset_search_limits(Some(80_000));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&shared.to_dd_state(ew, ww), self.target);
                if !self.dd_concrete.aborted() {
                    if ok {
                        if win_ws.len() < 4 {
                            win_ws.push((ew, ww));
                        }
                    } else {
                        any_lose = true;
                        first_loss_witness = Some((ew, ww));
                        break;
                    }
                }
            }
        }

        // Case 1: All sampled witnesses lost DD -> try certifying DD-dead, else split.
        if !any_win && any_lose {
            if w == 1 {
                self.record_dd_dead(&st, w);
                return;
            }
            let n_fl: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
            let eff_dead_b = if n_fl > 18 {
                (item.budget / 4).max(20_000)
            } else {
                item.budget
            };
            let (ce, ab, _) = can_ever_make_fast_with_tt_nodes(
                &st,
                self.ctx,
                self.target,
                eff_dead_b,
                &mut self.dd_concrete,
                &mut self.dead_tt,
                None,
            );
            if !ab && !ce {
                self.record_dd_dead(&st, w);
                return;
            }
            if let Some((_, left, right)) = split_dd_region_guided(&st, self.ctx, None) {
                let wl = count_layouts(&left, self.ctx);
                let wr = count_layouts(&right, self.ctx);
                if wl > 0 && wr > 0 && wl + wr == w {
                    self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                    self.push_global_item(0, wl, self.cfg.initial_dd_dead_budget, left);
                    self.push_global_item(0, wr, self.cfg.initial_dd_dead_budget, right);
                    return;
                }
            }
            // Unsplittable: if aborted, escalate to exact unbounded; otherwise it is live.
            if ab && item.budget < u64::MAX {
                self.push_global_item(0, w, escalate_budget(item.budget), st);
            } else if ce {
                self.push_global_item(1, w, escalate_budget(item.budget), st);
            } else {
                self.record_dd_dead(&st, w);
            }
            return;
        }

        // Depth-first continuation tier for the single active winning child during first-line
        // bootstrap: once a `win_tier >= 2` region already has `>= 4` explicit pins (`16 / 2^4 <= 1`),
        // promote only `win_c` to `win_tier = 3` so it finishes certifying the first seed in O(n_fl)
        // steps (then peels redundant pins in `unpin_seed`) instead of triggering breadth-first
        // splitting across hundreds of unsplit shapes while `lines` is still empty.
        let cur_npins: u32 = if self.lines.is_empty() && item.win_tier >= 2 {
            let (spe, spw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
            spe.iter().chain(spw.iter()).map(|m| m.count_ones()).sum()
        } else {
            0
        };
        let drill_wt: u8 = if self.lines.is_empty() && item.win_tier >= 2 && cur_npins >= 3 {
            3
        } else {
            2
        };

        // Case 2: All sampled witnesses won DD -> try certifying SD-live, else escalate/split.
        if any_win && !any_lose {
            let n_sh = st.valid_shapes.iter_ones().count();
            let mut exact_refuted = false;
            if n_sh <= 4 || w <= 1 {
                // Fast unpinned bootstrap: if no line exists yet and an unpinned single shape has
                // all sampled witnesses winning DD, check single-card counterfactual flips first.
                // If any flip loses DD, split immediately (zero wasted symbolic solve); if every
                // single-card flip still wins DD, give `can_make` enough budget to certify the
                // core unpinned suit-break family in one step instead of 3 escalation rounds.
                let is_unpinned_bootstrap = self.lines.is_empty()
                    && n_sh == 1
                    && w.saturating_mul(32) >= self.total_layouts
                    && {
                        let (spe, spw) =
                            explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                        spe == [0; 4] && spw == [0; 4]
                    };
                if self.lines.is_empty() && n_sh == 1 {
                    // Counterfactual soundness: if flipping any single floating card in `win_ws[0]`
                    // loses DD, `st` contains a DD-dead layout and CANNOT be 100% SD-winnable —
                    // split immediately (~0.5ms) instead of running a doomed 1M-node solve. Passing
                    // `&win_ws[..1]` skips PV-divergence splits so truly 100%-SD-cold shapes go
                    // straight to `can_make(&st)`.
                    if let Some((win_c, lose_c, true)) =
                        self.split_region_causal(&st, None, &win_ws[..1], None)
                    {
                        let wl = count_layouts(&win_c, self.ctx);
                        let wr = count_layouts(&lose_c, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                            self.push_global_item(
                                drill_wt,
                                wl,
                                self.cfg.initial_dd_win_budget,
                                win_c,
                            );
                            self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, lose_c);
                            return;
                        }
                    }
                }
                let pre_b = if is_unpinned_bootstrap {
                    item.budget.max(1_200_000)
                } else if self.lines.is_empty() && item.budget == self.cfg.initial_dd_win_budget {
                    // Fast first-line bootstrap on pinned single-shape regions: certify fast 1/2-pin
                    // seeds in ~50ms and split slow multi-way junctions causally without burning 1M
                    // nodes per intermediate split (unsplittable regions still escalate 2× to ∞).
                    self.cfg.initial_leaf_budget.max(250_000).min(item.budget)
                } else {
                    item.budget
                };
                self.solver.clear_hint_tt();
                self.solver.reset_search_limits(Some(pre_b));
                let (ok, _) = self.solver.can_make(&st, self.ctx, self.target);
                if !self.solver.aborted() && ok {
                    let leads = extract_line_leads(
                        &st,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        pre_b.min(300_000),
                    );
                    self.dd_win_layouts = self.dd_win_layouts.saturating_add(w);
                    self.dd_unknown_layouts = self.dd_unknown_layouts.saturating_sub(w);
                    self.live_regions_count = self.live_regions_count.saturating_add(1);
                    self.route_global_live_block(st, leads);
                    return;
                }
                if !self.solver.aborted() && !ok {
                    exact_refuted = true;
                    if w <= 1 {
                        self.record_dd_dead(&st, w);
                        return;
                    }
                }
                // If a 1-shape region with 2/2 winning witnesses aborted, first test counterfactual
                // flips: if a concrete DD-losing layout exists inside `st`, split immediately!
                // Only escalate budget when no single-card flip loses DD.
                if self.solver.aborted() && n_sh == 1 {
                    if let Some((win_c, lose_c, true)) =
                        self.split_region_causal(&st, None, &win_ws, first_loss_witness)
                    {
                        let wl = count_layouts(&win_c, self.ctx);
                        let wr = count_layouts(&lose_c, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                            self.push_global_item(
                                drill_wt,
                                wl,
                                self.cfg.initial_dd_win_budget,
                                win_c,
                            );
                            self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, lose_c);
                            return;
                        }
                    }
                    if self.lines.is_empty() {
                        // On a standalone 1-pin region whose extreme, covering, and 1-card-flip
                        // witnesses all won DD, run one full-budget certification pass before
                        // splitting further so 500K-1.2M-node 1-pin seeds certify intact; `>= 2`-pin
                        // regions drill straight down and relax redundant pins via `unpin_seed` +
                        // factor relaxation instead of stalling on false multi-pin disjunctions.
                        let esc_b = self
                            .cfg
                            .initial_dd_win_budget
                            .max(self.cfg.initial_leaf_budget.saturating_mul(3));
                        if pre_b < esc_b {
                            let (spe, spw) =
                                explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                            let sp_npins = count_pins(&spe, &spw);
                            if sp_npins >= 1 && sp_npins <= 2 {
                                self.push_global_item(item.win_tier, w, esc_b, st);
                                return;
                            }
                        }
                    } else if item.budget < 3_000_000 {
                        self.push_global_item(
                            item.win_tier,
                            w,
                            escalate_budget(item.budget),
                            st,
                        );
                        return;
                    }
                }
            }
            if let Some((win_c, lose_c, proved_mixed)) =
                self.split_region_causal(&st, None, &win_ws, first_loss_witness)
            {
                let wl = count_layouts(&win_c, self.ctx);
                let wr = count_layouts(&lose_c, self.ctx);
                if wl > 0 && wr > 0 && wl + wr == w {
                    self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                    // Keep initial unpinned non-causal splits at `tier = 1` so a sibling shape with
                    // a clean 1-pin causal split can run first, but preserve `tier = 2` once an
                    // active causal drill-down is already underway (or after 4 initial splits) so
                    // high-slack deals finish certifying their first seed (`unpin_seed` strips any
                    // redundant pins) instead of cycling across all shapes at depth 2.
                    let win_tier = if proved_mixed
                        || !self.lines.is_empty()
                        || item.win_tier >= 2
                        || self.dd_splits_used >= 4
                    {
                        drill_wt
                    } else {
                        1
                    };
                    self.push_global_item(win_tier, wl, self.cfg.initial_dd_win_budget, win_c);
                    self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, lose_c);
                    return;
                }
            }
            if exact_refuted || item.budget == u64::MAX {
                self.record_dd_dead(&st, w);
                return;
            }
            self.push_global_item(
                item.win_tier.max(2),
                w,
                escalate_budget(item.budget),
                st,
            );
            return;
        }

        // Case 3: Mixed witnesses -> counterfactual causal split!
        // `win_child` contains the winning witness (boost to tier 2/3 for depth-first drill-down).
        if let Some((win_child, lose_child, _)) =
            self.split_region_causal(&st, None, &win_ws, first_loss_witness)
        {
            let wl = count_layouts(&win_child, self.ctx);
            let wr = count_layouts(&lose_child, self.ctx);
            if wl > 0 && wr > 0 && wl + wr == w {
                self.dd_splits_used = self.dd_splits_used.saturating_add(1);
                self.push_global_item(drill_wt, wl, self.cfg.initial_dd_win_budget, win_child);
                self.push_global_item(1, wr, self.cfg.initial_dd_win_budget, lose_child);
                return;
            }
        }
        if item.budget < u64::MAX {
            self.push_global_item(1, w, escalate_budget(item.budget), st);
        }
    }

    /// Anytime root-play coverage: periodically picks the least-explored legal root move not yet
    /// represented in `lines`, drills down causally on a top live shape, and spawns its line if a
    /// seed certifies within the escalating budget (doubling on revisit so no lead is ever starved).
    pub(super) fn try_seed_unspawned_root_play(&mut self) -> bool {
        if !self.root.current_player().is_declarer_side() {
            return false;
        }
        let mut root_plays: Vec<Card> = Vec::new();
        self.root.legal_moves_equiv(self.ctx, &mut root_plays);
        let mut suit_active = [false; 4];
        for l in &self.lines {
            if let Some(rl) = l.root_lead {
                suit_active[rl.suit_idx()] = true;
            }
        }
        let mut chosen: Option<(Card, (bool, u64, bool))> = None;
        for c in root_plays {
            let c = self.root.canonicalize_touching_card(c);
            if self.is_root_lead_active_or_retired(c) {
                continue;
            }
            let deprio = self.preferred_lower_mid_trick_root_play(c).is_some();
            let prev = self.unspawned_lead_budgets.get(&c).copied().unwrap_or(0);
            // Explore unrepresented suits before secondary cards of an already-active suit within
            // each budget tier (`prev`), so every unprobed primary card (`prev == 0`) gets a pass
            // before dead unrepresented suits escalate (`300K -> 600K -> 1.2M -> ...`).
            let key = (deprio, prev, suit_active[c.suit_idx()]);
            if chosen.is_none_or(|(_, best_k)| key < best_k) {
                chosen = Some((c, key));
            }
        }
        let Some((lead, (_, prev_b, _))) = chosen else {
            return false;
        };
        let base_b = self.cfg.initial_leaf_budget.max(300_000);
        let budget = if prev_b == 0 {
            base_b
        } else {
            prev_b.saturating_mul(2).min(u64::MAX / 2)
        };
        self.unspawned_lead_budgets.insert(lead, budget);

        // Probe `lead` on up to 3 heaviest single-shape slices of already-proven incumbent states
        // (~0.1ms DD witness filter + fast symbolic check) immediately for any unrepresented suit
        // and on escalated passes (`prev_b > 0`) for secondary cards in an already-active suit:
        // when the initial global-DD seed shape was specific to Line 0's entry order (e.g. `4♠` T2
        // `♣A` vs `♥K`), a sibling shape or primary family already merged into `L*` spawns `lead`
        // directly without repeating a cold multi-ply causal drill-down from `root`.
        if !suit_active[lead.suit_idx()] || prev_b > 0 || self.root.trick_len > 0 {
        if let Some(bi) = self.best_line_idx() {
            let mut peer_seeds: Vec<(u128, State)> = Vec::new();
            for st in &self.lines[bi].combo.states {
                let (spe, spw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                let mut st_ones: Vec<(u128, State)> = st
                    .valid_shapes
                    .iter_ones()
                    .filter_map(|si| {
                        let mut one = ShapeSet::EMPTY;
                        one.set(si);
                        let s1 =
                            build_state_with_explicit_pins(&self.root, self.ctx, one, &spe, &spw)?;
                        let w = count_layouts(&s1, self.ctx);
                        (w > 0).then_some((w, s1))
                    })
                    .collect();
                st_ones.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                peer_seeds.extend(st_ones.into_iter().take(2));
            }
            peer_seeds.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let max_peer = 3usize.saturating_add(sat_usize(budget / 600_000));
            for (_, pst) in peer_seeds.into_iter().take(max_peer) {
                let Some(pa) = pst.apply_move(self.ctx, lead) else {
                    continue;
                };
                let (pwins, ploss) = self.sample_lead_witnesses(&pa);
                if pwins.is_empty() || ploss.is_some() {
                    continue;
                }
                self.solver.clear_hint_tt();
                self.solver.reset_search_limits(Some(budget));
                let (ok, _) = self.solver.can_make(&pa, self.ctx, self.target);
                if !self.solver.aborted() && ok {
                    let gen = self.unpin_seed(pst, Some(lead), budget.min(300_000));
                    self.spawn_line(gen, vec![lead]);
                    return true;
                }
            }
        }
        }

        // Pick up to 4 heaviest non-dead root shapes and locate one with a DD-winning layout for `lead`.
        let mut top_shapes: Vec<(u128, usize)> = Vec::new();
        for sidx in self.root.valid_shapes.iter_ones() {
            if self.dead_shapes.contains(sidx) {
                continue;
            }
            let mut single = self.root;
            single.valid_shapes = ShapeSet::EMPTY;
            single.valid_shapes.set(sidx);
            let sw = count_layouts(&single, self.ctx);
            if sw > 0 {
                top_shapes.push((sw, sidx));
            }
        }
        top_shapes.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let round = if prev_b == 0 {
            0usize
        } else {
            (budget / base_b).ilog2() as usize
        };
        let shape_limit = 4usize.saturating_mul(1usize << round.min(20));
        let scanned_all = shape_limit >= top_shapes.len();
        let mut start: Option<(State, Vec<([SuitMask; 4], [SuitMask; 4])>, Option<([SuitMask; 4], [SuitMask; 4])>)> =
            None;
        for &(_, sidx) in top_shapes.iter().take(shape_limit) {
            let mut single = self.root;
            single.valid_shapes = ShapeSet::EMPTY;
            single.valid_shapes.set(sidx);
            let Some(after) = single.apply_move(self.ctx, lead) else {
                continue;
            };
            let (wins, loss) = self.sample_lead_witnesses(&after);
            if !wins.is_empty() {
                start = Some((single, wins, loss));
                break;
            }
        }
        let Some((mut cur_st, mut cur_wins, mut cur_loss)) = start else {
            if scanned_all {
                if let Some(root_after) = self.root.apply_move(self.ctx, lead) {
                    let (ce, ab, _) = can_ever_make_fast_with_tt_nodes(
                        &root_after,
                        self.ctx,
                        self.target,
                        budget,
                        &mut self.dd_concrete,
                        &mut self.dead_tt,
                        None,
                    );
                    if !ab && !ce {
                        self.retired_root_leads.insert(lead);
                    }
                }
            }
            return false;
        };

        let max_depth = 3usize.saturating_add(sat_usize(budget / 500_000));
        for depth in 0..=max_depth {
            let mut sd_refuted_dd_taut = false;
            if cur_loss.is_none() {
                if let Some(after) = cur_st.apply_move(self.ctx, lead) {
                    self.solver.clear_hint_tt();
                    self.solver.reset_search_limits(Some(budget));
                    let (ok, _) = self.solver.can_make(&after, self.ctx, self.target);
                    if !self.solver.aborted() && ok {
                        let gen = self.unpin_seed(cur_st, Some(lead), budget.min(300_000));
                        self.spawn_line(gen, vec![lead]);
                        return true;
                    }
                    sd_refuted_dd_taut = !self.solver.aborted() && !ok;
                }
            }
            if depth == max_depth {
                break;
            }
            let split = self.split_region_causal(&cur_st, Some(lead), &cur_wins, cur_loss);
            // When `cur_st` is DD-tautological (`cur_loss == None`, zero DD-causal flips) yet
            // unpinned SD was definitely refuted (e.g. a high-ruff or two-way finesse root play
            // whose 1-card locate is invisible to concrete DD), probe each suit's top floating
            // stopper candidate on both sides before falling back to blind structural splitting.
            if sd_refuted_dd_taut
                && !split.as_ref().is_some_and(|s| s.2)
                && cur_st.valid_shapes.iter_ones().count() == 1
            {
                if let Some(pin_seed) = self.find_dd_taut_1pin_seed(&cur_st, lead, budget) {
                    let gen = self.unpin_seed(pin_seed, Some(lead), budget.min(300_000));
                    self.spawn_line(gen, vec![lead]);
                    return true;
                }
            }
            let Some((win_c, _, _)) = split else {
                break;
            };
            let Some(wc_after) = win_c.apply_move(self.ctx, lead) else {
                break;
            };
            let (wins, loss) = self.sample_lead_witnesses(&wc_after);
            if wins.is_empty() {
                break;
            }
            cur_st = win_c;
            cur_wins = wins;
            cur_loss = loss;
        }
        false
    }

    /// Probes single-card pins of each suit's top floating stopper candidate (`W` and `E`) on a
    /// DD-tautological, SD-refuted 1-shape state `cur_st` for `lead` (strictly rank-relabeling
    /// invariant). Returns the first 1-pin refinement that is exact-SD makeable.
    fn find_dd_taut_1pin_seed(&mut self, cur_st: &State, lead: Card, budget: u64) -> Option<State> {
        let one_sh = cur_st.valid_shapes;
        let (base_pe, base_pw) = explicit_pins_relative_to_root(cur_st, &self.root, self.ctx);
        let probe_b = (budget / 2).max(150_000);
        for s in 0..4 {
            let cm = cur_st.floating_stopper_candidates(s);
            if cm == 0 {
                continue;
            }
            let bit = 1u16 << (15 - cm.leading_zeros() as u8);
            for is_e in [false, true] {
                let (mut pe, mut pw) = (base_pe, base_pw);
                if is_e {
                    pe[s] |= bit;
                } else {
                    pw[s] |= bit;
                }
                let Some(pst) =
                    build_state_with_explicit_pins(&self.root, self.ctx, one_sh, &pe, &pw)
                else {
                    continue;
                };
                let Some(pa) = pst.apply_move(self.ctx, lead) else {
                    continue;
                };
                let xsv = self.xor_solver.get_or_insert_with(|| {
                    Box::new(Solver::new(SolveConfig {
                        tt_mb: 2,
                        ..SolveConfig::default()
                    }))
                });
                xsv.clear_hint_tt();
                xsv.reset_search_limits(Some(probe_b));
                let (ok, _) = xsv.can_make(&pa, self.ctx, self.target);
                if !xsv.aborted() && ok {
                    return Some(pst);
                }
            }
        }
        None
    }

    pub(super) fn sample_lead_witnesses(
        &mut self,
        after: &State,
    ) -> (
        Vec<([SuitMask; 4], [SuitMask; 4])>,
        Option<([SuitMask; 4], [SuitMask; 4])>,
    ) {
        let sh = SharedState::from_state(after, self.ctx);
        let mut ws = extract_up_to_two_witnesses(after, self.ctx);
        let mut wins = Vec::new();
        let mut loss = None;
        for &(ew, ww) in &ws {
            self.dd_concrete.reset_search_limits(Some(60_000));
            let (ok, _) = self.dd_concrete.can_make(&sh.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok {
                    wins.push((ew, ww));
                } else if loss.is_none() {
                    loss = Some((ew, ww));
                }
            }
        }
        if wins.is_empty() {
            if let Some(hi) = high_to_east_witness(after, self.ctx) {
                if !ws.contains(&hi) {
                    ws.push(hi);
                    self.dd_concrete.reset_search_limits(Some(60_000));
                    let (ok, _) =
                        self.dd_concrete.can_make(&sh.to_dd_state(hi.0, hi.1), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        wins.push(hi);
                    }
                }
            }
        } else if loss.is_none() {
            for cw in self.extract_covering_witnesses(after) {
                if ws.contains(&cw) {
                    continue;
                }
                self.dd_concrete.reset_search_limits(Some(60_000));
                let (ok, _) =
                    self.dd_concrete.can_make(&sh.to_dd_state(cw.0, cw.1), self.target);
                if !self.dd_concrete.aborted() {
                    if ok {
                        if wins.len() < 4 {
                            wins.push(cw);
                        }
                    } else {
                        loss = Some(cw);
                        break;
                    }
                }
            }
        }
        (wins, loss)
    }

    /// Evaluates whether a concrete defender layout `(ew, ww)` of `cur_sym` wins when declarer
    /// obeys every committed move in `self.solver`'s current hint table and plays freely (DD) only
    /// after leaving the committed hint tree. Used strictly for heuristic causal pin discovery;
    /// tree/DD limits scale smoothly with the caller's split budget `scale`.
    pub(super) fn concrete_makes_under_hints(
        &mut self,
        cur_sym: &State,
        ew: [SuitMask; 4],
        ww: [SuitMask; 4],
        depth: u8,
        scale: u32,
        nodes: &mut u32,
    ) -> Option<bool> {
        if cur_sym.tricks_ns >= self.target {
            return Some(true);
        }
        let rem = cur_sym.remaining_tricks_ctx(self.ctx);
        if rem == 0 || cur_sym.tricks_ns + rem < self.target {
            return Some(false);
        }
        let max_tree_nodes = 36u32.saturating_mul(scale);
        let branch_nodes = 24u32.saturating_mul(scale);
        let max_branch_depth = 5u8.saturating_add(scale.saturating_sub(1).min(48) as u8);
        let dd_cap = 50_000u64.saturating_mul(scale as u64);
        if *nodes >= max_tree_nodes {
            return None;
        }
        *nodes += 1;

        let cp = cur_sym.current_player();
        if cp.is_declarer_side() {
            if let Some(hc) = self.solver.probe_strategy_hint(cur_sym, self.ctx.trump) {
                if let Some(next_sym) = cur_sym.apply_move(self.ctx, hc) {
                    return self.concrete_makes_under_hints(
                        &next_sym,
                        ew,
                        ww,
                        depth + 1,
                        scale,
                        nodes,
                    );
                }
            }
            let sh = SharedState::from_state(cur_sym, self.ctx);
            self.dd_concrete.reset_search_limits(Some(dd_cap));
            let (ok, _) = self.dd_concrete.can_make(&sh.to_dd_state(ew, ww), self.target);
            return (!self.dd_concrete.aborted()).then_some(ok);
        }

        let sh = SharedState::from_state(cur_sym, self.ctx);
        self.dd_concrete.reset_search_limits(Some(dd_cap));
        let (dd_ok, dd_mv, _) = self
            .dd_concrete
            .can_make_full(&sh.to_dd_state(ew, ww), self.target);
        if self.dd_concrete.aborted() {
            return None;
        }
        if !dd_ok {
            return Some(false);
        }
        let is_east = cp == crate::types::Player::East;
        let step_def = |c: Card| -> (Option<State>, [SuitMask; 4], [SuitMask; 4]) {
            let (mut ne, mut nw) = (ew, ww);
            let s = c.suit_idx();
            let bit = 1u16 << c.rank();
            if is_east {
                ne[s] &= !bit;
            } else {
                nw[s] &= !bit;
            }
            (cur_sym.apply_move(self.ctx, c), ne, nw)
        };
        if depth >= max_branch_depth || *nodes >= branch_nodes {
            let dc = dd_mv?;
            let (next_opt, ne, nw) = step_def(dc);
            let next_sym = next_opt?;
            return self.concrete_makes_under_hints(&next_sym, ne, nw, depth + 1, scale, nodes);
        }

        let hand = if is_east { ew } else { ww };
        let other = if is_east { ww } else { ew };
        let mut cands: Vec<Card> = Vec::with_capacity(8);
        if let Some(dc) = dd_mv {
            cands.push(dc);
        }
        let suit_range = if cur_sym.trick_len > 0 {
            let ls = cur_sym.trick_cards[0].suit_idx();
            if hand[ls] != 0 { ls..ls + 1 } else { 0..4 }
        } else {
            0..4
        };
        for s in suit_range {
            let h = hand[s];
            if h == 0 {
                continue;
            }
            let others_live = cur_sym.ns_cards[0][s] | cur_sym.ns_cards[1][s] | other[s];
            let mut m = h;
            let mut prev_r: Option<u8> = None;
            while m != 0 {
                let r = m.trailing_zeros() as u8;
                let bit = 1u16 << r;
                m ^= bit;
                let same_run = prev_r.is_some_and(|pr| {
                    let between = bit.wrapping_sub(1) & !((1u16 << (pr + 1)).wrapping_sub(1));
                    (others_live & between) == 0
                });
                prev_r = Some(r);
                if !same_run {
                    let c = Card::new(crate::types::Suit::ALL[s], r);
                    if !cands.contains(&c) {
                        cands.push(c);
                    }
                }
            }
        }
        let mut saw_abort = false;
        for c in cands {
            let (Some(next_sym), ne, nw) = step_def(c) else {
                continue;
            };
            match self.concrete_makes_under_hints(&next_sym, ne, nw, depth + 1, scale, nodes) {
                Some(false) => return Some(false),
                Some(true) => {}
                None => saw_abort = true,
            }
        }
        if saw_abort { None } else { Some(true) }
    }

    /// Strategy-conditioned counterfactual split for a residual region `r_st` where unconstrained
    /// DD cannot separate the line-compatible slice (e.g. `r_st` is DD-live via an incompatible
    /// line, yet a subset `W:♦K ∨ W:♦Q` or `E:♣A` or `E:♦K` merges cleanly into `lines[idx]`).
    /// Finds a witness pair `(w_ok, w_bad)` that splits under `lines[idx]`'s current `hint_tt`,
    /// tests both `WIN -> LOSS` and `LOSS -> WIN` single-card flips, and returns `(win_c, lose_c,
    /// discovered_pins)` for immediate standalone-1-pin promotion and sweep.
    pub(super) fn split_region_strategy_causal(
        &mut self,
        idx: usize,
        r_st: &State,
        r_after: &State,
        seed_ws: &[([SuitMask; 4], [SuitMask; 4])],
        sweep_b: u64,
    ) -> Option<(State, State, Vec<([u16; 4], [u16; 4])>)> {
        if r_st.valid_shapes.iter_ones().count() != 1 || self.lines[idx].hint_overlay.is_empty() {
            return None;
        }
        let mut pool: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::with_capacity(12);
        let max_ws = 4usize.saturating_add(sat_usize(sweep_b / 1_000_000));
        for &w in seed_ws.iter().take(max_ws) {
            if !pool.contains(&w) {
                pool.push(w);
            }
        }
        if let Some(hi) = high_to_east_witness(r_after, self.ctx) {
            if !pool.contains(&hi) {
                pool.push(hi);
            }
        }
        for cw in self.extract_covering_witnesses(r_after) {
            if !pool.contains(&cw) {
                pool.push(cw);
            }
        }
        let sim_scale = 1u32.saturating_add((sweep_b / 1_600_000).min(16) as u32);
        let (base_pe, base_pw) = explicit_pins_relative_to_root(r_st, &self.root, self.ctx);
        let mut ok_ws: Vec<([SuitMask; 4], [SuitMask; 4])> =
            Vec::with_capacity(max_ws.min(pool.len()));
        let mut w_bad: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        for (ew, ww) in pool {
            let mut nodes = 0;
            match self.concrete_makes_under_hints(r_after, ew, ww, 0, sim_scale, &mut nodes) {
                Some(true) => {
                    if ok_ws.len() < max_ws {
                        ok_ws.push((ew, ww));
                    }
                }
                Some(false) if w_bad.is_none() => w_bad = Some((ew, ww)),
                _ => {}
            }
            if !ok_ws.is_empty() && w_bad.is_some() {
                break;
            }
        }
        let &(e_ok, w_ok_h) = ok_ws.first()?;
        let Some((e_bad, w_bad_h)) = w_bad else {
            // Every sampled witness succeeded when leaving `hint_tt` via free DD (e.g. a multi-way
            // off-hint disjunction `E:♦Q ∨ W:♥K` or `W:♦K ∨ W:♦Q`): isolate the causal off-hint
            // card where `ok_ws[0]`'s continuation diverges from an antipodal witness in `ok_ws`.
            return self.split_by_pv_divergence_pins(
                r_st, r_after, &base_pe, &base_pw, &ok_ws, true,
            );
        };
        let mut diffs: Vec<(u8, usize, u16, bool)> = Vec::new();
        for s in 0..4 {
            let diff_s = (e_ok[s] ^ e_bad[s]) & r_st.floating[s] & r_after.floating[s];
            let mut m = r_after.run_top_mask(s, diff_s);
            while m != 0 {
                let r = 15 - m.leading_zeros() as u8;
                let bit = 1u16 << r;
                m ^= bit;
                diffs.push((
                    r_after.higher_live_count(s, r),
                    s,
                    bit,
                    (e_ok[s] & bit) != 0,
                ));
            }
        }
        diffs.sort_unstable_by_key(|&(hl, s, _, in_e)| (hl, s, !in_e));

        let mut split_choice: Option<(usize, u16, bool)> = None;
        let mut pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
        let make_pin = |s: usize, bit: u16, in_e: bool| {
            let (mut pe, mut pw) = (base_pe, base_pw);
            if in_e {
                pe[s] |= bit;
            } else {
                pw[s] |= bit;
            }
            (pe, pw)
        };

        // 1. Disjunctive `LOSS -> WIN` flips on `w_bad` (directly isolates single-card rescues `B`
        //    in `A ∨ B`, e.g. `E:♣A`, `E:♦Q`, `E:♦A`, `E:♦K`, `W:♦Q`, `W:♦K`).
        for &(_, s, bit, in_e_ok) in &diffs {
            let Some((eb, wb)) =
                swap_floating_card(e_bad, w_bad_h, r_after.floating[s], s, bit, !in_e_ok)
            else {
                continue;
            };
            let mut nodes = 0;
            if self.concrete_makes_under_hints(r_after, eb, wb, 0, sim_scale, &mut nodes)
                == Some(true)
            {
                if split_choice.is_none() {
                    split_choice = Some((s, bit, in_e_ok));
                }
                let p = make_pin(s, bit, in_e_ok);
                if !pins.contains(&p)
                    && !self.lines[idx]
                        .swept_pins
                        .get(&p)
                        .is_some_and(|&pb| pb >= sweep_b)
                {
                    pins.push(p);
                    if pins.len() >= 4 {
                        break;
                    }
                }
            }
        }
        // 2. Conjunctive `WIN -> LOSS` flips on `w_ok` (also exposes `W:♦K` & `W:♦Q` when `w_ok`
        //    holds `W:♦KQ` and losing either card crosses into a narrow old hint branch).
        if pins.len() < 4 {
            for &(_, s, bit, in_e_ok) in &diffs {
                let p = make_pin(s, bit, in_e_ok);
                if pins.contains(&p) {
                    continue;
                }
                let Some((ea, wa)) =
                    swap_floating_card(e_ok, w_ok_h, r_after.floating[s], s, bit, in_e_ok)
                else {
                    continue;
                };
                let mut nodes = 0;
                if self.concrete_makes_under_hints(r_after, ea, wa, 0, sim_scale, &mut nodes)
                    == Some(false)
                {
                    if split_choice.is_none() {
                        split_choice = Some((s, bit, in_e_ok));
                    }
                    if !self.lines[idx]
                        .swept_pins
                        .get(&p)
                        .is_some_and(|&pb| pb >= sweep_b)
                    {
                        pins.push(p);
                        if pins.len() >= 4 {
                            break;
                        }
                    }
                }
            }
        }

        let (s, bit, win_in_e) = split_choice?;
        let (mut pe_e, mut pw_w) = (base_pe, base_pw);
        pe_e[s] |= bit;
        pw_w[s] |= bit;
        let est =
            build_state_with_explicit_pins(&self.root, self.ctx, r_st.valid_shapes, &pe_e, &base_pw)?;
        let wst =
            build_state_with_explicit_pins(&self.root, self.ctx, r_st.valid_shapes, &base_pe, &pw_w)?;
        let (win_c, lose_c) = if win_in_e { (est, wst) } else { (wst, est) };
        Some((win_c, lose_c, pins))
    }
}
