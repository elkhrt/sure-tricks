//! Partition-preserving monotone strategy upgrades (multi-state & single-family core synthesis).

use super::*;

impl<'a> WorklistSymbolicSuitPlay<'a> {
    /// Commits a strictly larger, certified `new_combo` on `lines[idx]`, draining the active hint
    /// write log into `hint_overlay`, subtracting newly absorbed states from `pending`, returning
    /// dropped states to `pending_live` with exact `UB` preservation, and optionally sweeping
    /// `(pe, pw)` to generalize the freshly synthesized strategy.
    #[allow(clippy::too_many_arguments)]
    fn commit_upgraded_line_combo(
        &mut self,
        idx: usize,
        new_combo: SingleDummyCombination,
        absorbed_from_pending: &[State],
        returned_to_pending: Vec<(u128, State)>,
        warm_b: u64,
        expected_ub: u128,
        sweep_after: Option<([u16; 4], [u16; 4])>,
    ) {
        self.lines[idx].combo = new_combo;
        self.lines[idx].vc_pruned_moves.clear();
        self.solver
            .drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
        for st in absorbed_from_pending {
            self.lines[idx].subtract_from_pending(&self.root, self.ctx, st);
        }
        let ret_b = self.cfg.initial_leaf_budget.max(300_000);
        for (dw, dst) in returned_to_pending {
            let (dpe, dpw) = explicit_pins_relative_to_root(&dst, &self.root, self.ctx);
            if let Some(pb) = self.lines[idx].swept_pins.get_mut(&(dpe, dpw)) {
                if *pb == u64::MAX {
                    *pb = warm_b;
                }
            }
            self.lines[idx].push_item(1, dw, ret_b, dst);
        }
        debug_assert_eq!(self.lines[idx].ub(), expected_ub);
        if let Some((pe, pw)) = sweep_after {
            self.sweep_pin_with_hints(idx, pe, pw, warm_b, true, true, true);
        }
    }

    /// Exact strictly-monotonic core supersede: when `lines[idx]` seeded on a tiny multi-pin sliver
    /// (`!has_vc_unmergeable`, `forbidden`-clean on `sh_st`) and a single `<= 1`-pin shape `sh_st`
    /// alone has strictly more layouts than `lines[idx].lb()` (`sh_w > old_lb`) and is proven
    /// individually SD-winnable (with an active `solo_tx` containing ONLY `sh_st`'s clean strategy
    /// on top of a cleared `hint_tt`), atomically replaces `combo` with `{sh_st}` (returning all
    /// old states to `pending_live` so `UB` is bit-exact invariant) and sweeps `(pe, pw)` to
    /// harvest the full 0/1-pin family. Commits or rolls back `solo_tx` internally.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_supersede_tiny_combo(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        pe: [u16; 4],
        pw: [u16; 4],
        sh_st: State,
        budget: u64,
        extra_nodes: &mut u64,
    ) -> bool {
        if self.lines[idx].has_vc_unmergeable {
            return false;
        }
        let old_lb = self.lines[idx].lb();
        let sh_w = count_layouts(&sh_st, self.ctx);
        let new_npins = count_pins(&pe, &pw);
        let has_queued_1pin = new_npins == 2
            && self.lines[idx].queued_2pins.iter().any(|(&(qpe, qpw), &qw)| {
                qw > 0
                    && count_pins(&qpe, &qpw) <= 1
                    && !self.lines[idx].swept_pins.contains_key(&(qpe, qpw))
            });
        let mut min_commit_lb = old_lb;
        let family_generalize = sh_w <= old_lb
            && new_npins <= 2
            && !has_queued_1pin
            && self.lines[idx].forbidden.is_empty()
            && if new_npins <= 1 {
                old_lb.saturating_mul(10) < self.total_layouts
                    && sh_w.saturating_mul(16) >= old_lb
            } else {
                old_lb.saturating_mul(32) < self.total_layouts
                    || (self.lines[idx].steps_taken >= 4
                        && old_lb.saturating_mul(12) < self.total_layouts)
            }
            && {
                let mut hi_w = 0u128;
                let mut peer2_w = 0u128;
                let mut same_w = 0u128;
                let mut repl_w = 0u128;
                let mut same_shapes = 0u32;
                let hi_thresh = new_npins.max(1);
                for s in &self.lines[idx].combo.states {
                    let (spe, spw) = explicit_pins_relative_to_root(s, &self.root, self.ctx);
                    let w = count_layouts(s, self.ctx);
                    if (spe, spw) == (pe, pw) {
                        same_w = same_w.saturating_add(w);
                        repl_w = repl_w.saturating_add(w);
                        same_shapes = same_shapes.saturating_add(s.valid_shapes.count_ones());
                    } else {
                        let s_np = count_pins(&spe, &spw);
                        if s_np > hi_thresh {
                            hi_w = hi_w.saturating_add(w);
                            repl_w = repl_w.saturating_add(w);
                        } else if new_npins == 2
                            && s_np == 2
                            && old_lb.saturating_mul(32) < self.total_layouts
                        {
                            peer2_w = peer2_w.saturating_add(w);
                            repl_w = repl_w.saturating_add(w);
                        }
                    }
                }
                if new_npins == 2 && peer2_w > 0 {
                    min_commit_lb = old_lb.saturating_mul(2);
                }
                let size_ok = new_npins <= 1
                    || same_w.saturating_add(sh_w.saturating_mul(24)) >= old_lb;
                size_ok
                    && (hi_w > 0 || peer2_w > 0)
                    && same_shapes <= 8
                    && repl_w.saturating_mul(4) >= old_lb.saturating_mul(3)
            };
        if sh_w <= old_lb && !family_generalize {
            return false;
        }
        if !self.lines[idx].forbidden.is_empty() {
            let allowed_w: u128 = self
                .subtract_forbidden(&sh_st, &self.lines[idx].forbidden)
                .iter()
                .map(|p| count_layouts(p, self.ctx))
                .sum();
            if allowed_w < sh_w {
                return false;
            }
        }
        let Some(probe) = apply_root_lead(&sh_st, self.ctx, first_lead) else {
            return false;
        };
        let saved_overlay = std::mem::take(&mut self.lines[idx].hint_overlay);
        self.solver.clear_hint_tt();
        let solo_tx = self.solver.begin_hint_tx();
        let probe_b = budget.max(350_000);
        self.solver.reset_search_limits(Some(probe_b));
        let (ok, _) = self.solver.can_make(&probe, self.ctx, self.target);
        let seed_nodes = self.solver.nodes();
        *extra_nodes = extra_nodes.saturating_add(seed_nodes);
        if self.solver.aborted() || !ok {
            self.solver.finish_hint_tx(solo_tx, false);
            self.lines[idx].hint_overlay = saved_overlay;
            self.solver
                .apply_hint_overlay(&self.lines[idx].hint_overlay);
            return false;
        }
        let mut commit_st = sh_st;
        let mut used_prefix_only = false;
        if family_generalize {
            // Fast hint-guided multi-shape harvest across `(pe, pw)`: when a line bootstrapped on
            // a narrow `>= 2`-pin sliver (`old_lb` > single shape `sh_w`) and a strictly more
            // general `0/1`-pin family `(pe, pw)` solves cleanly on `sh_st`, harvest compatible
            // sibling shapes under `sh_st`'s clean strategy and certify the combined single `State`
            // directly so the entire `0/1`-pin core supersedes the sliver in one pass.
            let mut cert_sh = sh_st.valid_shapes;
            let mut cert_w = sh_w;
            let live_sh = self.root.valid_shapes.and_not(self.dead_shapes);
            let mut sibs: Vec<(u128, usize, State)> = Vec::new();
            let mut max_w = sh_w;
            for si in live_sh.iter_ones() {
                if cert_sh.contains(si) {
                    continue;
                }
                let mut one = ShapeSet::EMPTY;
                one.set(si);
                let Some(sst) = build_state_with_explicit_pins(&self.root, self.ctx, one, &pe, &pw)
                else {
                    continue;
                };
                let Some(sp) = apply_root_lead(&sst, self.ctx, first_lead) else {
                    continue;
                };
                if self.has_cached_dd_loss(first_lead, si, &sp) {
                    continue;
                }
                let sw = count_layouts(&sst, self.ctx);
                if sw > 0 {
                    max_w = max_w.saturating_add(sw);
                    sibs.push((sw, si, sp));
                }
            }
            if max_w > min_commit_lb {
                sibs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let follow_b = (probe_b / 5)
                    .max(seed_nodes)
                    .min(probe_b / 2)
                    .max(40_000);
                let fail_cap = if new_npins <= 1 {
                    probe_b.saturating_mul(2)
                } else {
                    probe_b
                };
                let zero_cap = 3u16.saturating_add((probe_b / 600_000).min(1_000) as u16);
                let iso_cap = 2u16.saturating_add((probe_b / 800_000).min(1_000) as u16);
                let mut sl_wins = [[0u16; 14]; 4];
                let mut sl_fails = [[0u16; 14]; 4];
                let mut sl_iso = [[0u16; 14]; 4];
                if let Some(s0) = sh_st.valid_shapes.iter_ones().next() {
                    let sh0 = self.ctx.shapes[s0];
                    for s in 0..4 {
                        sl_wins[s][sh0[s] as usize] = 1;
                    }
                }
                let mut fail_nodes = 0u64;
                let mut ordered_hits: Vec<(u128, usize)> = Vec::new();
                let harv_tx = self.solver.begin_hint_tx();
                let mut harv_open = true;
                for (sw, si, sp) in sibs {
                    if fail_nodes >= fail_cap {
                        break;
                    }
                    let sh = self.ctx.shapes[si];
                    if (0..4).any(|s| {
                        let l = sh[s] as usize;
                        sl_wins[s][l] == 0
                            && (sl_fails[s][l] >= zero_cap || sl_iso[s][l] >= iso_cap)
                    }) {
                        continue;
                    }
                    let n_fl: u32 = sp.floating.iter().map(|m| m.count_ones()).sum();
                    let (dd_loss, dd_nodes, _) = phase_a_dd_loss(
                        &mut self.dd_concrete,
                        &sp,
                        self.ctx,
                        self.target,
                        n_fl,
                        follow_b,
                        true,
                    );
                    if let Some(lw) = dd_loss {
                        self.record_dd_loss_witness(first_lead, si, lw);
                        fail_nodes = fail_nodes.saturating_add(dd_nodes / 4);
                        *extra_nodes = extra_nodes.saturating_add(dd_nodes / 4);
                        continue;
                    }
                    let htx = self.solver.begin_hint_tx();
                    self.solver.reset_search_limits(Some(follow_b));
                    let hok = self
                        .solver
                        .can_make_following_hints(&sp, self.ctx, self.target);
                    let hused = self.solver.nodes();
                    self.solver.finish_hint_tx(htx, hok);
                    if hok {
                        for s in 0..4 {
                            sl_wins[s][sh[s] as usize] =
                                sl_wins[s][sh[s] as usize].saturating_add(1);
                        }
                        cert_sh.set(si);
                        cert_w = cert_w.saturating_add(sw);
                        ordered_hits.push((sw, si));
                    } else {
                        super::pin_sweep::record_suit_len_fail(
                            sh,
                            &sl_wins,
                            &mut sl_fails,
                            &mut sl_iso,
                            zero_cap,
                            iso_cap,
                        );
                        fail_nodes = fail_nodes.saturating_add(hused);
                        *extra_nodes = extra_nodes.saturating_add(hused / 2);
                    }
                }
                // Certify the single combined `State` (falling back to the minimal `> old_lb`
                // heaviest-first prefix — guided first, then full single-`State` `can_make` — if a
                // tail shape's empty-slot fill conflicted, then sweeping the rest of `(pe, pw)`).
                let cert_b = probe_b.saturating_mul(3) / 2;
                let mut certify = |shapes: ShapeSet, full: bool, this: &mut Self| -> Option<State> {
                    let cst =
                        build_state_with_explicit_pins(&this.root, this.ctx, shapes, &pe, &pw)?;
                    let ca = apply_root_lead(&cst, this.ctx, first_lead)?;
                    let ctx_tx = this.solver.begin_hint_tx();
                    this.solver.reset_search_limits(Some(cert_b));
                    let cok = if full {
                        let (ok, _) = this.solver.can_make(&ca, this.ctx, this.target);
                        ok && !this.solver.aborted()
                    } else {
                        this.solver
                            .can_make_following_hints(&ca, this.ctx, this.target)
                    };
                    *extra_nodes = extra_nodes.saturating_add(this.solver.nodes() / 2);
                    this.solver.finish_hint_tx(ctx_tx, cok);
                    cok.then_some(cst)
                };
                if cert_w > min_commit_lb {
                    if let Some(cst) = certify(cert_sh, false, self) {
                        commit_st = cst;
                    } else {
                        let mut pref_sh = sh_st.valid_shapes;
                        let mut pref_w = sh_w;
                        let mut n_pref = 0usize;
                        for &(sw, si) in &ordered_hits {
                            pref_sh.set(si);
                            pref_w = pref_w.saturating_add(sw);
                            n_pref += 1;
                            if pref_w > min_commit_lb {
                                break;
                            }
                        }
                        if pref_w > min_commit_lb {
                            let guided = certify(pref_sh, false, self);
                            let chosen = if guided.is_some() {
                                guided
                            } else {
                                // Drop conflicting tail empty-slot hints before clean full `can_make`.
                                self.solver.finish_hint_tx(harv_tx, false);
                                harv_open = false;
                                certify(pref_sh, true, self)
                            };
                            if let Some(cst) = chosen {
                                commit_st = cst;
                                let mut cur = n_pref;
                                while cur < ordered_hits.len() {
                                    let next =
                                        cur.saturating_mul(2).max(cur + 4).min(ordered_hits.len());
                                    for &(_, si) in &ordered_hits[cur..next] {
                                        pref_sh.set(si);
                                    }
                                    if let Some(ext) = certify(pref_sh, false, self) {
                                        commit_st = ext;
                                        cur = next;
                                    } else {
                                        break;
                                    }
                                }
                                used_prefix_only = cur < ordered_hits.len();
                            }
                        }
                    }
                }
                if harv_open {
                    self.solver.finish_hint_tx(harv_tx, commit_st.valid_shapes != sh_st.valid_shapes);
                }
            }
        }
        let mut new_combo = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads: self.lines[idx].combo.leads.clone(),
            states: Vec::new(),
            clauses: Vec::new(),
        };
        insert_merged_state_into_combo(
            &self.root,
            self.ctx,
            self.total_layouts,
            &mut new_combo,
            commit_st,
        );
        if new_combo.layouts <= min_commit_lb {
            self.solver.finish_hint_tx(solo_tx, false);
            self.lines[idx].hint_overlay = saved_overlay;
            self.solver
                .apply_hint_overlay(&self.lines[idx].hint_overlay);
            return false;
        }
        let old_ub = self.lines[idx].ub();
        let mut returned: Vec<(u128, State)> = Vec::new();
        for old_st in &self.lines[idx].combo.states {
            for dst in subtract_combo_from_state(&self.root, self.ctx, old_st, &new_combo) {
                let dw = count_layouts(&dst, self.ctx);
                if dw > 0 {
                    returned.push((dw, dst));
                }
            }
        }
        self.solver.finish_hint_tx(solo_tx, true);
        self.lines[idx].core_synth_fail_budget = 0;
        self.commit_upgraded_line_combo(
            idx,
            new_combo,
            std::slice::from_ref(&commit_st),
            returned,
            probe_b,
            old_ub,
            (!family_generalize || used_prefix_only).then_some((pe, pw)),
        );
        if family_generalize && !used_prefix_only {
            self.lines[idx]
                .swept_pins
                .entry((pe, pw))
                .and_modify(|b| *b = (*b).max(probe_b))
                .or_insert(probe_b);
            if new_npins == 1 || new_npins == 2 {
                self.lines[idx].queued_2pins.clear();
            }
            if new_npins == 1 {
                self.enqueue_1pin_refinements_after_chunked_spawn(idx, first_lead, pe, pw, probe_b);
                self.enqueue_1pin_complement_fallbacks(idx, first_lead, pe, pw, probe_b);
            } else if new_npins == 2 {
                self.enqueue_2pin_completion_and_pivots(idx, first_lead, pe, pw, probe_b, true);
            }
            if new_npins == 1 || new_npins == 2 {
                let cur_lb = self.lines[idx].lb();
                let live_sh = self.root.valid_shapes.and_not(self.dead_shapes);
                let total_pw =
                    build_state_with_explicit_pins(&self.root, self.ctx, live_sh, &pe, &pw)
                        .map_or(cur_lb, |full| count_layouts(&full, self.ctx));
                self.promote_adjacent_tenace_pins(
                    idx, first_lead, pe, pw, new_npins, cur_lb, total_pw, 0, probe_b, false,
                );
            }
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_sweep_sliver_upgrade(
        &mut self,
        idx: usize,
        pe: [u16; 4],
        pw: [u16; 4],
        swept_n_pins: u32,
        first_lead: Option<Card>,
        root_eff: &State,
        seed: Option<State>,
        merged_w: u128,
        rejected_w: u128,
        budget: u64,
    ) -> bool {
        if swept_n_pins > 2 || !self.lines[idx].forbidden.is_empty() {
            return false;
        }
        let Some(u_seed) = seed else {
            return false;
        };
        let Some((uw, u_piece)) =
            subtract_combo_from_state(&self.root, self.ctx, &u_seed, &self.lines[idx].combo)
                .into_iter()
                .map(|p| (count_layouts(&p, self.ctx), p))
                .filter(|&(w, _)| {
                    w > 1 && w.max(rejected_w) > merged_w.saturating_mul(4)
                })
                .max_by_key(|&(w, _)| w)
        else {
            return false;
        };
        let Some(ua) = apply_root_lead(&u_piece, self.ctx, first_lead) else {
            return false;
        };
        let pre_up = self.lines[idx].lb();
        // On a broad single-family core (`>= 16` shapes already merged), defer expensive multi-shape
        // core re-synthesis on microscopic `< lb / (32 * budget_scale)` tail slivers to escalated
        // re-sweeps so primary disjunctive families expand first without 5s latency spikes.
        if self.lines[idx].combo.states.len() == 1
            && self.lines[idx].combo.states[0].valid_shapes.count_ones() >= 16
        {
            let tail_scale = 32u128.saturating_mul((budget / 400_000).max(1) as u128);
            if uw.max(rejected_w).saturating_mul(tail_scale) < pre_up {
                return false;
            }
        }
        if !self.try_monotone_sliver_upgrade(
            idx,
            first_lead,
            root_eff,
            u_piece,
            ua,
            uw,
            rejected_w,
            budget,
            false,
        ) {
            return false;
        }
        let gained = self.lines[idx].lb().saturating_sub(pre_up);
        if swept_n_pins == 1 && gained.saturating_mul(64) >= pre_up.max(1) {
            self.bump_parent_1pin_for_conjunctions(idx, pe, pw, budget);
        }
        true
    }

    /// Exact strictly-monotonic sliver-drop strategy upgrade.
    ///
    /// When a candidate region `r_st` (weight `r_w`, disjoint from `lines[idx].combo`) fails joint
    /// union with `combo` only because small corner shapes locked a suboptimal move order, warms
    /// `[core_rep(combo[0]), r_after]`, drops only failing shapes, harvests compatible sibling
    /// shapes of `r_st`'s pin when needed, certifies the entire `(combo \ dropped) ∪ added` union
    /// under a single zero-fusion strategy, and commits iff `new_combo.layouts > old_lb` (returning
    /// dropped shapes to `pending_live` so `UB` stays exact and unchanged).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_monotone_sliver_upgrade(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        root_after: &State,
        r_st: State,
        r_after: State,
        r_w: u128,
        projected_gain: u128,
        budget: u64,
        sweep_after: bool,
    ) -> bool {
        if r_w <= 1 || self.lines[idx].combo.states.is_empty() {
            return false;
        }
        let Some(s0) = self.lines[idx]
            .combo
            .states
            .iter()
            .copied()
            .filter(|s| s.valid_shapes.count_ones() > 1)
            .max_by_key(|s| count_layouts(s, self.ctx))
            .or_else(|| {
                self.lines[idx]
                    .combo
                    .states
                    .iter()
                    .copied()
                    .max_by_key(|s| count_layouts(s, self.ctx))
            })
        else {
            return false;
        };
        let (s0_pe, s0_pw) = explicit_pins_relative_to_root(&s0, &self.root, self.ctx);
        let Some((_, core0_after)) = s0
            .valid_shapes
            .iter_ones()
            .filter_map(|si| {
                let mut one = ShapeSet::EMPTY;
                one.set(si);
                let st =
                    build_state_with_explicit_pins(&self.root, self.ctx, one, &s0_pe, &s0_pw)?;
                let w = count_layouts(&st, self.ctx);
                Some((w, apply_root_lead(&st, self.ctx, first_lead)?))
            })
            .max_by_key(|&(w, _)| w)
        else {
            return false;
        };
        let (pe, pw) = explicit_pins_relative_to_root(&r_st, &self.root, self.ctx);
        let r_npins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
        let tx = self.solver.begin_hint_tx();
        let pair = compress_states_by_pins(root_after, self.ctx, &[core0_after, r_after]);
        let same_fam = pair.len() == 1;
        let warm_b = budget.max(if same_fam { 500_000 } else { 400_000 });
        // Constrained-shape-first safety-play warm: when `core0_after` and `r_after` share the
        // same pin family (`same_fam`, e.g. `3-2` + `4-1` trumps), solve the tighter `r_after`
        // first so its universal safety/ruff line warms `hint_tt` directly and extends onto
        // `core0_after` in milliseconds; fall back to full joint `can_make_union` if needed.
        let mut pair_ok = false;
        if same_fam {
            let sub_tx = self.solver.begin_hint_tx();
            self.solver.reset_search_limits(Some(warm_b));
            let (rok, _) = self.solver.can_make(&r_after, self.ctx, self.target);
            if !self.solver.aborted() && rok {
                pair_ok = can_make_union_following_hints(
                    &pair,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    (warm_b / 2).max(200_000),
                );
            }
            self.solver.finish_hint_tx(sub_tx, pair_ok);
        }
        if !pair_ok {
            pair_ok = can_make_union(&pair, self.ctx, self.target, &mut self.solver, warm_b)
                == Some(true);
        }
        if !pair_ok {
            self.solver.finish_hint_tx(tx, false);
            return false;
        }
        let mut seed_pair_sh = pair[0].valid_shapes;
        let old_states = self.lines[idx].combo.states.clone();
        let old_lb = self.lines[idx].lb();
        // Allow single-family chunked core synthesis even when `combo` still carries minor
        // residual/bootstrap parasite states (`<= 1/4` of `old_lb`, e.g. a narrow multi-pin seed
        // before a dominant 1-pin merged): any dropped parasite returns cleanly to `pending_live`
        // with exact `UB` preservation, and commit requires strict `new_combo.layouts > old_lb`.
        let same_fam_w: u128 = old_states
            .iter()
            .filter(|s| explicit_pins_relative_to_root(s, &self.root, self.ctx) == (pe, pw))
            .map(|s| count_layouts(s, self.ctx))
            .sum();
        let can_chunk_core = same_fam
            && r_npins <= 1
            && !self.lines[idx].has_vc_unmergeable
            && same_fam_w.saturating_mul(4) >= old_lb.saturating_mul(3);
        // Capture the true pre-upgrade UB: when called from Case B (`sweep_after == true`), `r_st`
        // was already popped from `pending_live` (decrementing `pending_layouts` by `r_w`).
        let old_ub = self.lines[idx]
            .ub()
            .saturating_add(if sweep_after { r_w } else { 0 });
        // If `unmergeable_layouts` already contains `C`-conditional exclusions, only permit
        // zero-drop upgrades (`new_combo ⊇ old_combo`), keeping `unmergeable_layouts` and `UB`
        // 100% sound and strictly monotonic without re-proving prior exclusions. For `<= 1`-pin
        // superset upgrades, allow intermediate drops up to `old_lb / 4` so full compatible sibling
        // gains are weighed before enforcing strict `new_combo.layouts > old_lb`.
        let max_drop = if self.lines[idx].has_vc_unmergeable {
            0
        } else {
            let drop_div = if r_npins <= 1 { 4 } else { 32 };
            (old_lb / drop_div).max(r_w).max(projected_gain)
        };
        let shape_b = (warm_b / 3).max(160_000);
        let keep_node_cap = warm_b.saturating_mul(6);
        let mut tx = tx;
        let mut cegis_tried = !same_fam;
        let (mut kept_root, dropped_root, dropped_w) = 'keep_scan: loop {
            let mut kept: Vec<State> = Vec::with_capacity(old_states.len() + 8);
            let mut dropped: Vec<(u128, State)> = Vec::new();
            let mut dw_sum = 0u128;
            let mut keep_spent = 0u64;
            let mut exceeded = false;
            for st in &old_states {
                if let Some(st_a) = apply_root_lead(st, self.ctx, first_lead) {
                    let sub_tx = self.solver.begin_hint_tx();
                    self.solver.reset_search_limits(Some(shape_b));
                    let whole_ok = self
                        .solver
                        .can_make_following_hints(&st_a, self.ctx, self.target);
                    keep_spent = keep_spent.saturating_add(self.solver.nodes());
                    self.solver.finish_hint_tx(sub_tx, whole_ok);
                    if whole_ok {
                        kept.push(*st);
                        continue;
                    }
                }
                if st.valid_shapes.count_ones() <= 1 || keep_spent >= keep_node_cap {
                    let dw = count_layouts(st, self.ctx);
                    dw_sum = dw_sum.saturating_add(dw);
                    if dw > 0 {
                        dropped.push((dw, *st));
                    }
                    if dw_sum > max_drop {
                        exceeded = true;
                        break;
                    }
                    continue;
                }
                let mut keep_sh = ShapeSet::EMPTY;
                // Order shapes heaviest-first so mainstream breaks lock their continuations before
                // tiny extreme corner shapes and never drop due to `keep_node_cap`.
                let mut ordered_sh: Vec<(u128, usize, State)> = st
                    .valid_shapes
                    .iter_ones()
                    .map(|si| {
                        let mut one_st = *st;
                        one_st.valid_shapes = ShapeSet::EMPTY;
                        one_st.valid_shapes.set(si);
                        one_st.propagate_forced_pins(self.ctx);
                        (count_layouts(&one_st, self.ctx), si, one_st)
                    })
                    .collect();
                ordered_sh.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for (one_w, si, one_st) in ordered_sh {
                    let ok = if keep_spent >= keep_node_cap {
                        false
                    } else {
                        apply_root_lead(&one_st, self.ctx, first_lead).is_some_and(|oa| {
                            if crate::exact_sd::can_make_union_strict_hints_with_hull(
                                std::slice::from_ref(&oa),
                                oa.valid_shapes,
                                self.ctx,
                                self.target,
                                &self.solver,
                                4_096,
                            )
                            .0
                            {
                                return true;
                            }
                            let sub_tx = self.solver.begin_hint_tx();
                            self.solver.reset_search_limits(Some(shape_b));
                            let r = self
                                .solver
                                .can_make_following_hints(&oa, self.ctx, self.target);
                            keep_spent = keep_spent.saturating_add(self.solver.nodes());
                            self.solver.finish_hint_tx(sub_tx, r);
                            r
                        })
                    };
                    if ok {
                        keep_sh.set(si);
                    } else {
                        let dw = one_w;
                        dw_sum = dw_sum.saturating_add(dw);
                        if dw > 0 {
                            dropped.push((dw, one_st));
                        }
                        if dw_sum > max_drop {
                            exceeded = true;
                            break;
                        }
                    }
                }
                if exceeded {
                    break;
                }
                if !keep_sh.is_empty() {
                    let mut kst = *st;
                    kst.valid_shapes = keep_sh;
                    kst.propagate_forced_pins(self.ctx);
                    kept.push(kst);
                }
            }
            if !exceeded { break 'keep_scan (kept, dropped, dw_sum); }
            // Counterexample-guided same-family upgrade: if `{core0, r_after}` picked a shortcut
            // failing on a counterexample shape `cex ∈ old_states`, solve `{core0, cex, r_after}`
            // jointly (a single 3-shape native `State`) to synthesize the universal safety play.
            if !cegis_tried {
                self.solver.finish_hint_tx(tx, false);
                cegis_tried = true;
                let cex_opt = dropped
                    .iter()
                    .filter(|(_, ds)| {
                        ds.valid_shapes.count_ones() == 1
                            && explicit_pins_relative_to_root(ds, &self.root, self.ctx) == (pe, pw)
                    })
                    .max_by_key(|(dw, _)| *dw)
                    .and_then(|(_, ds)| apply_root_lead(ds, self.ctx, first_lead));
                if let Some(cex_after) = cex_opt {
                    tx = self.solver.begin_hint_tx();
                    let triple = compress_states_by_pins(
                        root_after,
                        self.ctx,
                        &[core0_after, cex_after, r_after],
                    );
                    if can_make_union(
                        &triple,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        warm_b.saturating_mul(2),
                    ) == Some(true)
                    {
                        seed_pair_sh = triple[0].valid_shapes;
                        continue 'keep_scan;
                    }
                    if can_chunk_core
                        && self.try_same_family_chunked_core_upgrade(
                            idx,
                            first_lead,
                            pe,
                            pw,
                            seed_pair_sh,
                            &r_st,
                            r_w,
                            warm_b,
                            old_lb,
                            sweep_after,
                            tx,
                        )
                    {
                        return true;
                    }
                    self.solver.finish_hint_tx(tx, false);
                }
                return false;
            }
            if can_chunk_core
                && self.try_same_family_chunked_core_upgrade(
                    idx,
                    first_lead,
                    pe,
                    pw,
                    seed_pair_sh,
                    &r_st,
                    r_w,
                    warm_b,
                    old_lb,
                    sweep_after,
                    tx,
                )
            {
                return true;
            }
            self.solver.finish_hint_tx(tx, false);
            return false;
        };
        kept_root.push(r_st);
        let mut extra_added: Vec<State> = Vec::new();
        let mut added_w = r_w;
        let sib_tx = self.solver.begin_hint_tx();
        // Harvest sibling uncovered shapes of `(pe, pw)` that already pass the upgraded hints
        // whenever `dropped_w >= r_w`, on same-family superset upgrades, or from a pin sweep.
        if added_w <= dropped_w || same_fam || !sweep_after {
            if r_npins <= 2 {
                let live_sh = self.root.valid_shapes.and_not(self.dead_shapes);
                let mut sibs: Vec<(u128, State, State)> = Vec::new();
                for si in live_sh.iter_ones() {
                    if r_st.valid_shapes.contains(si) {
                        continue;
                    }
                    let mut one = ShapeSet::EMPTY;
                    one.set(si);
                    let Some(cand) =
                        build_state_with_explicit_pins(&self.root, self.ctx, one, &pe, &pw)
                    else {
                        continue;
                    };
                    let uncov = uncovered_weight_vs_combo(
                        &self.root,
                        self.ctx,
                        &cand,
                        &self.lines[idx].combo,
                    );
                    if uncov == 0 {
                        continue;
                    }
                    if let Some(ca) = apply_root_lead(&cand, self.ctx, first_lead) {
                        sibs.push((uncov, cand, ca));
                    }
                }
                sibs.sort_by_key(|x| std::cmp::Reverse(x.0));
                let sib_cap = if same_fam { warm_b.saturating_mul(2) } else { warm_b };
                let sib_tot_cap = warm_b.saturating_mul(8);
                let sib_b = if same_fam { shape_b } else { shape_b / 2 };
                let mut sib_fail_nodes = 0u64;
                let mut sib_tot_nodes = 0u64;
                for (uncov, cand, ca) in sibs {
                    let ok = if crate::exact_sd::can_make_union_strict_hints_with_hull(
                        std::slice::from_ref(&ca),
                        ca.valid_shapes,
                        self.ctx,
                        self.target,
                        &self.solver,
                        4_096,
                    )
                    .0
                    {
                        true
                    } else if sib_fail_nodes < sib_cap && sib_tot_nodes < sib_tot_cap {
                        let sub_tx = self.solver.begin_hint_tx();
                        self.solver.reset_search_limits(Some(sib_b));
                        let r = self
                            .solver
                            .can_make_following_hints(&ca, self.ctx, self.target);
                        let sn = self.solver.nodes();
                        sib_tot_nodes = sib_tot_nodes.saturating_add(sn);
                        if !r {
                            sib_fail_nodes = sib_fail_nodes.saturating_add(sn);
                        }
                        self.solver.finish_hint_tx(sub_tx, r);
                        r
                    } else {
                        false
                    };
                    if ok {
                        for piece in subtract_combo_from_state(
                            &self.root,
                            self.ctx,
                            &cand,
                            &self.lines[idx].combo,
                        ) {
                            let pw_c = count_layouts(&piece, self.ctx);
                            if pw_c > 0 {
                                kept_root.push(piece);
                                extra_added.push(piece);
                            }
                        }
                        added_w = added_w.saturating_add(uncov);
                    }
                }
            }
        }
        if added_w <= dropped_w {
            self.solver.finish_hint_tx(sib_tx, false);
            if can_chunk_core
                && self.try_same_family_chunked_core_upgrade(
                    idx,
                    first_lead,
                    pe,
                    pw,
                    seed_pair_sh,
                    &r_st,
                    r_w,
                    warm_b,
                    old_lb,
                    sweep_after,
                    tx,
                )
            {
                return true;
            }
            self.solver.finish_hint_tx(tx, false);
            return false;
        }
        let mut dropped_root = dropped_root;
        let mut dropped_w = dropped_w;
        let certify_roots = |roots: &[State], solver: &mut Solver, vb: u64| -> bool {
            let after: Vec<State> = roots
                .iter()
                .filter_map(|s| apply_root_lead(s, self.ctx, first_lead))
                .collect();
            if after.len() != roots.len() {
                return false;
            }
            let mut tc = compress_states_by_pins(root_after, self.ctx, &after);
            compress_union_states(&mut tc);
            let eff_vb = vb.saturating_mul(if tc.len() == 1 { 3 } else { 2 });
            {
                let mut hull = ShapeSet::EMPTY;
                for s in &tc {
                    hull = hull.or(s.valid_shapes);
                }
                let ext_tx = solver.begin_hint_tx();
                let mut locked = LockedHintSet::new();
                let (e_ok, _) = extend_strict_hints_with_hull(
                    &tc,
                    hull,
                    &mut locked,
                    self.ctx,
                    self.target,
                    solver,
                    eff_vb,
                    (eff_vb / 8).max(80_000),
                    4,
                );
                solver.finish_hint_tx(ext_tx, e_ok);
                if e_ok {
                    return true;
                }
            }
            if can_make_union_following_hints(&tc, self.ctx, self.target, solver, eff_vb) {
                return true;
            }
            // For compact 1-state or 2-state native PartitionTT unions (e.g. a full `3-2 + 4-1 + 1-4`
            // safety-play superset), solve `tc` jointly when an unhinted branch caused `follow_hints`
            // to split across shapes: synthesizes and certifies the unified strategy in one pass!
            tc.len() <= 2 && can_make_union(&tc, self.ctx, self.target, solver, vb) == Some(true)
        };
        if certify_roots(&kept_root, &mut self.solver, warm_b) {
            self.solver.finish_hint_tx(sib_tx, true);
        } else {
            let mut salvaged = false;
            // Secondary-pin sliver salvage: when tiny auxiliary pin states in `old_states` cause a
            // large `<= 1`-pin superset upgrade (e.g. `3-2` -> `3-2 + 4-1 + 1-4`) to fail or abort
            // multi-state verification, return only those tiny auxiliary states to `pending_live`
            // (preserving exact UB) while keeping the unified core + sibling superset!
            let old_kept_len = kept_root.len().saturating_sub(1 + extra_added.len());
            let try_drop_secondary =
                |roots: &[State], old_len: usize, add_w: u128, drop_w: u128| {
                    if self.lines[idx].has_vc_unmergeable || r_npins > 1 {
                        return None;
                    }
                    let mut core = Vec::with_capacity(roots.len());
                    let mut sec_drop = Vec::new();
                    let mut sec_w = 0u128;
                    for (i, &st) in roots.iter().enumerate() {
                        if i < old_len {
                            let kp = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                            if kp != (pe, pw) && kp != (s0_pe, s0_pw) {
                                let sw = count_layouts(&st, self.ctx);
                                sec_w = sec_w.saturating_add(sw);
                                if sw > 0 {
                                    sec_drop.push((sw, st));
                                }
                                continue;
                            }
                        }
                        core.push(st);
                    }
                    if core.len() < roots.len() && add_w > drop_w.saturating_add(sec_w) {
                        Some((core, sec_drop, sec_w))
                    } else {
                        None
                    }
                };
            if let Some((core_kept, sec_dropped, sec_w)) =
                try_drop_secondary(&kept_root, old_kept_len, added_w, dropped_w)
            {
                if certify_roots(&core_kept, &mut self.solver, warm_b) {
                    self.solver.finish_hint_tx(sib_tx, true);
                    kept_root = core_kept;
                    dropped_w = dropped_w.saturating_add(sec_w);
                    dropped_root.extend(sec_dropped);
                    salvaged = true;
                }
            }
            // Heavy-prefix sibling salvage: `extra_added` is sorted heaviest-first, so if a single
            // tail corner shape prevented `certify_roots`, keep the heaviest half before dropping all.
            if !salvaged && extra_added.len() >= 2 {
                let half = extra_added.len() / 2;
                let base_len = kept_root.len() - extra_added.len();
                let pref_w: u128 = extra_added[..half]
                    .iter()
                    .map(|s| count_layouts(s, self.ctx))
                    .sum();
                if r_w.saturating_add(pref_w) > dropped_w
                    && certify_roots(&kept_root[..base_len + half], &mut self.solver, warm_b)
                {
                    self.solver.finish_hint_tx(sib_tx, true);
                    kept_root.truncate(base_len + half);
                    extra_added.truncate(half);
                    salvaged = true;
                }
            }
            if !salvaged {
                self.solver.finish_hint_tx(sib_tx, false);
                if !extra_added.is_empty() {
                    kept_root.truncate(kept_root.len() - extra_added.len());
                    extra_added.clear();
                    if r_w > dropped_w && certify_roots(&kept_root, &mut self.solver, warm_b) {
                        salvaged = true;
                    } else if let Some((core_kept, sec_dropped, _)) =
                        try_drop_secondary(&kept_root, old_kept_len, r_w, dropped_w)
                    {
                        if certify_roots(&core_kept, &mut self.solver, warm_b) {
                            kept_root = core_kept;
                            dropped_root.extend(sec_dropped);
                            salvaged = true;
                        }
                    }
                }
            }
            if !salvaged {
                if can_chunk_core
                    && self.try_same_family_chunked_core_upgrade(
                        idx,
                        first_lead,
                        pe,
                        pw,
                        seed_pair_sh,
                        &r_st,
                        r_w,
                        warm_b,
                        old_lb,
                        sweep_after,
                        tx,
                    )
                {
                    return true;
                }
                self.solver.finish_hint_tx(tx, false);
                return false;
            }
        }
        let mut new_combo = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads: self.lines[idx].combo.leads.clone(),
            states: Vec::new(),
            clauses: Vec::new(),
        };
        insert_merged_states_into_combo(
            &self.root,
            self.ctx,
            self.total_layouts,
            &mut new_combo,
            &kept_root,
        );
        if new_combo.layouts <= old_lb {
            self.solver.finish_hint_tx(tx, false);
            return false;
        }
        // If a single-state unpinned core upgrade gained only a small slice (`< old_lb / 8`) while
        // substantial uncovered weight remains (e.g. a universal safety play absorbed 1 `4-1` shape
        // instead of the full `3-2 ∪ 4-1 ∪ 1-4` core), try escalating multi-shape core synthesis
        // to harvest all major breaks in one pass; keep the standard `new_combo` if not strictly larger.
        let std_gain = new_combo.layouts.saturating_sub(old_lb);
        if can_chunk_core
            && old_states.len() == 1
            && std_gain.saturating_mul(8) < old_lb
            && self.total_layouts.saturating_sub(new_combo.layouts) > old_lb / 6
            && self.try_same_family_chunked_core_upgrade(
                idx,
                first_lead,
                pe,
                pw,
                seed_pair_sh,
                &r_st,
                r_w,
                warm_b,
                new_combo.layouts,
                sweep_after,
                tx,
            )
        {
            return true;
        }
        self.solver.finish_hint_tx(tx, true);
        let mut absorbed = Vec::with_capacity(1 + extra_added.len());
        absorbed.push(r_st);
        absorbed.extend_from_slice(&extra_added);
        self.commit_upgraded_line_combo(
            idx,
            new_combo,
            &absorbed,
            dropped_root,
            warm_b,
            old_ub,
            sweep_after.then_some((pe, pw)),
        );
        if !sweep_after && (r_npins == 1 || r_npins == 2) {
            if dropped_w == old_lb && !self.lines[idx].queued_2pins.is_empty() {
                self.lines[idx].queued_2pins.clear();
            }
            let live_sh = self.root.valid_shapes.and_not(self.dead_shapes);
            let total_pw =
                build_state_with_explicit_pins(&self.root, self.ctx, live_sh, &pe, &pw)
                    .map_or(added_w, |full| count_layouts(&full, self.ctx));
            self.promote_adjacent_tenace_pins(
                idx, first_lead, pe, pw, r_npins, added_w, total_pw, 0, warm_b, false,
            );
        }
        true
    }

    /// Escalating single-`State` multi-shape core synthesis and chunked certification for
    /// same-family `<= 1`-pin upgrades. Caller passes an active hint transaction `tx` (already
    /// warmed on `seed_sh ⊇ r_st.valid_shapes`); on `true` the upgraded line and `tx` are
    /// committed (with exact `UB` preservation), and on `false` `tx` is left intact so the caller
    /// can fall back to the general multi-state upgrade path.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_same_family_chunked_core_upgrade(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        pe: [u16; 4],
        pw: [u16; 4],
        seed_sh: ShapeSet,
        r_st: &State,
        r_w: u128,
        warm_b: u64,
        min_beat_lb: u128,
        sweep_after: bool,
        tx: (usize, usize),
    ) -> bool {
        debug_assert!(!self.lines[idx].has_vc_unmergeable);
        let prev_fail = self.lines[idx].core_synth_fail_budget;
        if prev_fail > 0 && warm_b < prev_fail.saturating_mul(2) {
            return false;
        }
        let old_lb = self.lines[idx].lb().max(min_beat_lb);
        let old_ub = self.lines[idx]
            .ub()
            .saturating_add(if sweep_after { r_w } else { 0 });

        // Rank all DD-live shapes of `(pe, pw)` heaviest-first, skipping O(1) cached DD losses.
        let live_sh = self.root.valid_shapes.and_not(self.dead_shapes);
        let lead_key = first_lead;
        let mut ranked: Vec<(bool, u128, usize)> = Vec::new();
        let mut max_possible = 0u128;
        #[cfg(not(target_arch = "wasm32"))]
        let mut par_dd_cands: Vec<(usize, u128, State)> = Vec::new();
        #[cfg(not(target_arch = "wasm32"))]
        let use_par_dd = parallel_phase_a::is_parallel();
        for si in live_sh.iter_ones() {
            let mut one = ShapeSet::EMPTY;
            one.set(si);
            let Some(st) = build_state_with_explicit_pins(&self.root, self.ctx, one, &pe, &pw)
            else {
                continue;
            };
            let Some(probe) = apply_root_lead(&st, self.ctx, first_lead) else {
                continue;
            };
            // On conflict-constrained branches (`!forbidden.is_empty()`), include only shapes
            // completely disjoint from `D` so the single-`State` core preserves `C ∩ D = ∅`.
            let w = count_layouts(&st, self.ctx);
            if w == 0 {
                continue;
            }
            if !self.lines[idx].forbidden.is_empty() {
                let allowed_w: u128 = self
                    .subtract_forbidden(&st, &self.lines[idx].forbidden)
                    .iter()
                    .map(|p| count_layouts(p, self.ctx))
                    .sum();
                if allowed_w < w {
                    continue;
                }
            }
            if !seed_sh.contains(si) && self.has_cached_dd_loss(lead_key, si, &probe) {
                continue;
            }
            // Fast dual-polarity concrete DD filter (~0.02ms/shape): drops shapes with a proven
            // DD-losing witness (caching the witness), and defers DD-aborted shapes behind proven
            // dual-witness DD winners so unverified shapes never poison Stage 1 prefix doubling.
            let mut dd_aborted = false;
            if !seed_sh.contains(si) {
                #[cfg(not(target_arch = "wasm32"))]
                if use_par_dd {
                    par_dd_cands.push((si, w, probe));
                    continue;
                }
                match core_dd_screen(&mut self.dd_concrete, &probe, si, self.ctx, self.target) {
                    CoreDdResult::Clean => {}
                    CoreDdResult::Aborted => dd_aborted = true,
                    CoreDdResult::Failed(lw) => {
                        self.record_dd_loss_witness(lead_key, si, lw);
                        continue;
                    }
                }
            }
            max_possible = max_possible.saturating_add(w);
            ranked.push((dd_aborted, w, si));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if !par_dd_cands.is_empty() {
            let outs = parallel_phase_a::run_core_dd_batch(&par_dd_cands, self.ctx, self.target);
            for ((si, w, _), out) in par_dd_cands.into_iter().zip(outs) {
                match out {
                    CoreDdResult::Clean => {
                        max_possible = max_possible.saturating_add(w);
                        ranked.push((false, w, si));
                    }
                    CoreDdResult::Aborted => {
                        max_possible = max_possible.saturating_add(w);
                        ranked.push((true, w, si));
                    }
                    CoreDdResult::Failed(lw) => {
                        self.record_dd_loss_witness(lead_key, si, lw);
                    }
                }
            }
        }
        if max_possible <= old_lb || ranked.len() <= seed_sh.count_ones() as usize {
            return false;
        }
        ranked.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let n_clean = ranked
            .iter()
            .take_while(|&&(ab, _, _)| !ab)
            .count()
            .max(1);

        let build_after = |shapes: ShapeSet| -> Option<State> {
            let st = build_state_with_explicit_pins(&self.root, self.ctx, shapes, &pe, &pw)?;
            apply_root_lead(&st, self.ctx, first_lead)
        };

        let core_tx = self.solver.begin_hint_tx();
        let synth_b = warm_b.saturating_mul(2).max(1_000_000);
        let mut cert_sh = ShapeSet::EMPTY;
        let mut cert_w: u128 = 0;
        for &(_, w, si) in &ranked {
            if seed_sh.contains(si) {
                cert_sh.set(si);
                cert_w = cert_w.saturating_add(w);
            }
        }
        if cert_sh != seed_sh && !cert_sh.is_empty() {
            // Re-verify `cert_sh` if any seed shape was excluded by `forbidden`.
            if build_after(cert_sh).is_none() {
                self.solver.finish_hint_tx(core_tx, false);
                return false;
            }
        }

        let mut cert_nodes: u64 = 0;
        let try_synth =
            |shapes: ShapeSet, solver: &mut Solver, b: u64, out_nodes: &mut u64| -> bool {
                let Some(cand_a) = build_after(shapes) else {
                    return false;
                };
                let step_tx = solver.begin_hint_tx();
                solver.reset_search_limits(Some(b));
                let (ok, _) = solver.can_make(&cand_a, self.ctx, self.target);
                let won = ok && !solver.aborted();
                if won {
                    *out_nodes = solver.nodes();
                    if solver.overwrote_hint_since(step_tx) {
                        solver.retain_only_hint_writes_since(step_tx);
                    }
                }
                solver.finish_hint_tx(step_tx, won);
                won
            };
        let try_follow = |shapes: ShapeSet, solver: &mut Solver, b: u64| -> (bool, u64, bool) {
            let Some(cand_a) = build_after(shapes) else {
                return (false, 0, false);
            };
            let step_tx = solver.begin_hint_tx();
            solver.reset_search_limits(Some(b));
            let ok = solver.can_make_following_hints(&cand_a, self.ctx, self.target);
            let used = solver.nodes();
            let retryable = solver.last_hint_restricted() || solver.aborted();
            solver.finish_hint_tx(step_tx, ok);
            (ok, used, retryable)
        };

        // Stage 1: Doubling multi-shape core synthesis (`8 -> 16 -> 32 -> 64 -> ...`).
        // Solving the heaviest shapes jointly in one native `State` forces the strategy to handle
        // every mainstream trump and side-suit break simultaneously (guided by `pair`'s hints).
        let prefix_with_cert = |n: usize, base: ShapeSet, base_w: u128| -> (ShapeSet, u128) {
            let mut sh = base;
            let mut w = base_w;
            for &(_, sw, si) in &ranked[..n.min(n_clean)] {
                if !sh.contains(si) {
                    sh.set(si);
                    w = w.saturating_add(sw);
                }
            }
            (sh, w)
        };
        let mut last_ok_k = 0usize;
        let mut k = 8usize;
        loop {
            let kk = k.min(n_clean);
            let (cand_sh, cand_w) = prefix_with_cert(kk, cert_sh, cert_w);
            if cand_sh != cert_sh {
                if !try_synth(cand_sh, &mut self.solver, synth_b, &mut cert_nodes) {
                    // Logarithmic binary search in `(last_ok_k, kk)` (at most 3 probes) to capture
                    // the maximal compatible heavy-shape prefix right up to the first outlier.
                    if last_ok_k == 0 && kk > 4 {
                        // Top-8 hit an early outlier or budget cliff: probe the top-4 mainstream
                        // shapes jointly so `1`-pin/low-coverage cores still synthesize a shape-
                        // oblivious strategy and warm mainstream suit lengths before Stage 2.
                        let (m_sh, m_w) = prefix_with_cert(4, cert_sh, cert_w);
                        if m_sh != cert_sh
                            && try_synth(m_sh, &mut self.solver, synth_b, &mut cert_nodes)
                        {
                            cert_sh = m_sh;
                            cert_w = m_w;
                        }
                    } else if last_ok_k >= 8 {
                        let (mut lo, mut hi) = (last_ok_k, kk);
                        while hi > lo + 2 {
                            let mid = (lo + hi) / 2;
                            let (m_sh, m_w) = prefix_with_cert(mid, cert_sh, cert_w);
                            if m_sh == cert_sh
                                || try_synth(m_sh, &mut self.solver, synth_b, &mut cert_nodes)
                            {
                                cert_sh = m_sh;
                                cert_w = m_w;
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                    }
                    break;
                }
                cert_sh = cand_sh;
                cert_w = cand_w;
            }
            last_ok_k = kk;
            if kk >= n_clean {
                break;
            }
            k = k.saturating_mul(2);
        }

        // Stage 2: Heaviest-first decomposable O(1)-per-shape locked-domain extension across all
        // remaining DD-live shapes (with targeted `can_make` adaptation + re-lock when a heavy
        // shape requires revising a locked hint, and full `try_follow` fallback if `cert_sh` used
        // private-pin quick-tricks not lockable via `public_hull_quick_tricks_makes`).
        // By the monotone locked-domain theorem, every accepted `si` freezes all public strategy
        // keys consulted on `cert_sh` and prior shapes while filling only fresh unlocked show-out
        // slots, certifying `cert_sh` under ONE single public strategy (zero strategy fusion) in
        // ~10-100x fewer nodes than re-solving `cert_sh | add` per candidate shape!
        let rem: Vec<(u128, usize)> = ranked
            .into_iter()
            .filter_map(|(_, w, si)| (!cert_sh.contains(si)).then_some((w, si)))
            .collect();
        let mut full_hull = cert_sh;
        for &(_, si) in &rem {
            full_hull.set(si);
        }
        let mut rem_left: u128 = rem.iter().map(|&(w, _)| w).sum();
        let min_ext_b = cert_nodes.saturating_add(cert_nodes / 2).min(synth_b);
        let chunk_b = warm_b.max(400_000).max(min_ext_b);
        let one_b = (warm_b / 2).max(250_000).max(min_ext_b);
        let ext_fill_b = one_b;
        let fail_cap = synth_b.saturating_mul(4);
        let tot_cap = synth_b.saturating_mul(16);
        let resynth_cap = synth_b.saturating_mul(5);
        let mut fail_nodes = 0u64;
        let mut tot_nodes = 0u64;
        let mut resynth_nodes = 0u64;
        // Halt back-to-back failing multi-shape `try_synth` timeouts after `consec_rs_cap`
        // consecutive failures (resetting to 0 on every win, escalating smoothly with `warm_b`),
        // so winning multi-break adaptations chain freely while walls of unmergeable breaks fall
        // straight through to fast hint-guided harvesting across the remaining shapes.
        let consec_rs_cap = 2u32.saturating_add(sat_u32(warm_b / 1_200_000));
        let mut consec_rs_fails = 0u32;
        // Track winning and resynth-failing suit lengths across `cert_sh` so isolated cold breaks
        // (0 wins and >= `rs_cold_cap` failed solo/joint syntheses, escalating smoothly with
        // `warm_b`) skip repeated multi-shape `try_synth` timeouts while still running fast hint
        // extension on every remaining shape.
        let rs_cold_cap = 2u16.saturating_add((warm_b / 800_000).min(1_000) as u16);
        let mut rs_wins = [[0u16; 14]; 4];
        let mut rs_fails = [[0u16; 14]; 4];
        for csi in cert_sh.iter_ones() {
            let csh = self.ctx.shapes[csi];
            for s in 0..4 {
                rs_wins[s][csh[s] as usize] = rs_wins[s][csh[s] as usize].saturating_add(1);
            }
        }
        let mark_rs_win = |si: usize, wins: &mut [[u16; 14]; 4]| {
            let sh = self.ctx.shapes[si];
            for s in 0..4 {
                wins[s][sh[s] as usize] = wins[s][sh[s] as usize].saturating_add(1);
            }
        };
        let is_rs_cold = |si: usize, wins: &[[u16; 14]; 4], fails: &[[u16; 14]; 4]| -> bool {
            let sh = self.ctx.shapes[si];
            (0..4).any(|s| {
                let l = sh[s] as usize;
                wins[s][l] == 0 && fails[s][l] >= rs_cold_cap
            })
        };
        let mark_rs_fail = |si: usize, wins: &[[u16; 14]; 4], fails: &mut [[u16; 14]; 4]| {
            let sh = self.ctx.shapes[si];
            let mut only_s: Option<usize> = None;
            for s in 0..4 {
                if wins[s][sh[s] as usize] == 0 {
                    if only_s.is_some() {
                        return;
                    }
                    only_s = Some(s);
                }
            }
            if let Some(s) = only_s {
                let l = sh[s] as usize;
                fails[s][l] = fails[s][l].saturating_add(1);
            }
        };

        let lock_b = (synth_b / 2)
            .max(cert_nodes.saturating_mul(4))
            .min(synth_b);
        let mut core_locked = LockedHintSet::new();
        let mut core_locked_ok = if !rem.is_empty()
            && !cert_sh.is_empty()
            && cert_nodes.saturating_mul(8) <= synth_b
        {
            if let Some(cert_a) = build_after(cert_sh) {
                let (lok, lused) = extend_strict_hints_with_hull(
                    std::slice::from_ref(&cert_a),
                    full_hull,
                    &mut core_locked,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    lock_b,
                    ext_fill_b,
                    2,
                );
                tot_nodes = tot_nodes.saturating_add(lused);
                lok
            } else {
                false
            }
        } else {
            false
        };

        if core_locked_ok {
            // Strictly heaviest-first locked-domain extension: tries zero-fill -> unlocked-slot
            // fill -> single-shape necessary-condition screen + `try_synth` rewrite in descending
            // weight order, so a tiny tail shape never locks out a heavier multi-break adaptation!
            #[cfg(not(target_arch = "wasm32"))]
            let mut strict_dirty = true;
            #[cfg(not(target_arch = "wasm32"))]
            let mut strict_base = 0usize;
            #[cfg(not(target_arch = "wasm32"))]
            let mut strict_cache: Vec<(bool, u64, Vec<u64>)> = Vec::new();
            for (idx_r, &(w, si)) in rem.iter().enumerate() {
                if fail_nodes >= fail_cap
                    || tot_nodes >= tot_cap
                    || cert_w.saturating_add(rem_left) <= old_lb
                {
                    break;
                }
                rem_left = rem_left.saturating_sub(w);
                #[cfg(not(target_arch = "wasm32"))]
                if strict_dirty
                    && core_locked_ok
                    && rem.len() - idx_r >= 8
                    && parallel_phase_a::is_parallel()
                {
                    strict_dirty = false;
                    strict_base = idx_r;
                    let batch_states: Vec<State> = rem[idx_r..]
                        .iter()
                        .filter_map(|&(_, bsi)| {
                            let mut one = ShapeSet::EMPTY;
                            one.set(bsi);
                            build_after(one)
                        })
                        .collect();
                    strict_cache = if batch_states.len() == rem.len() - idx_r {
                        parallel_phase_a::run_phase_b_strict_batch(
                            &batch_states,
                            full_hull,
                            self.ctx,
                            self.target,
                            &self.solver,
                            ext_fill_b.saturating_mul(2),
                        )
                    } else {
                        Vec::new()
                    };
                }
                #[cfg(not(target_arch = "wasm32"))]
                if core_locked_ok && !strict_cache.is_empty() {
                    let (s_ok, s_nodes, ref s_locks) = strict_cache[idx_r - strict_base];
                    if s_ok {
                        for &lk in s_locks {
                            core_locked.insert(lk);
                        }
                        tot_nodes = tot_nodes.saturating_add(s_nodes);
                        cert_sh.set(si);
                        cert_w = cert_w.saturating_add(w);
                        mark_rs_win(si, &mut rs_wins);
                        continue;
                    }
                }
                let mut one = ShapeSet::EMPTY;
                one.set(si);
                let Some(st_a) = build_after(one) else {
                    continue;
                };
                let (ok, used, retryable) = if core_locked_ok {
                    // Single call handles both zero-fill fast path (when all hints already exist)
                    // and monotone unlocked-slot filling (when `si` reveals a new show-out).
                    let (e_ok, e_nodes) = extend_strict_hints_with_hull(
                        std::slice::from_ref(&st_a),
                        full_hull,
                        &mut core_locked,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        ext_fill_b.saturating_mul(2),
                        ext_fill_b,
                        2,
                    );
                    #[cfg(not(target_arch = "wasm32"))]
                    if e_ok {
                        strict_dirty = true;
                        strict_cache.clear();
                    }
                    (e_ok, e_nodes, true)
                } else {
                    let mut cand_sh = cert_sh;
                    cand_sh.set(si);
                    try_follow(cand_sh, &mut self.solver, one_b)
                };
                tot_nodes = tot_nodes.saturating_add(used);
                if ok {
                    cert_sh.set(si);
                    cert_w = cert_w.saturating_add(w);
                    mark_rs_win(si, &mut rs_wins);
                    continue;
                }
                if retryable
                    && resynth_nodes < resynth_cap
                    && consec_rs_fails < consec_rs_cap
                    && fail_nodes < fail_cap
                    && tot_nodes < tot_cap
                    && w.saturating_mul(160) >= old_lb.max(cert_w)
                    && !is_rs_cold(si, &rs_wins, &rs_fails)
                {
                    // Necessary-condition screen: if `st_a` alone is unconditionally unwinnable,
                    // `cert_sh | {si}` is impossible — skip multi-shape `try_synth` and preserve
                    // `resynth_cap` for genuinely winnable shapes needing hint adaptation.
                    let solo_tx = self.solver.begin_hint_tx();
                    self.solver.reset_search_limits(Some(one_b));
                    let (solo_ok, _) = self.solver.can_make(&st_a, self.ctx, self.target);
                    let solo_ab = self.solver.aborted();
                    let solo_used = self.solver.nodes();
                    self.solver.finish_hint_tx(solo_tx, false);
                    tot_nodes = tot_nodes.saturating_add(solo_used);
                    if !solo_ok && !solo_ab {
                        mark_rs_fail(si, &rs_wins, &mut rs_fails);
                        fail_nodes = fail_nodes.saturating_add(solo_used);
                        continue;
                    }
                    if solo_ab {
                        resynth_nodes = resynth_nodes.saturating_add(solo_used);
                    }
                    let mut cand_sh = cert_sh;
                    cand_sh.set(si);
                    let s_ok = try_synth(cand_sh, &mut self.solver, synth_b, &mut cert_nodes);
                    let rnodes = self.solver.nodes();
                    resynth_nodes = resynth_nodes.saturating_add(rnodes);
                    tot_nodes = tot_nodes.saturating_add(rnodes);
                    if s_ok {
                        cert_sh = cand_sh;
                        cert_w = cert_w.saturating_add(w);
                        consec_rs_fails = 0;
                        mark_rs_win(si, &mut rs_wins);
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            strict_dirty = true;
                            strict_cache.clear();
                        }
                        if idx_r + 1 < rem.len() {
                            core_locked = LockedHintSet::new();
                            core_locked_ok = if let Some(cert_a) = build_after(cert_sh) {
                                let (lok, lused) = extend_strict_hints_with_hull(
                                    std::slice::from_ref(&cert_a),
                                    full_hull,
                                    &mut core_locked,
                                    self.ctx,
                                    self.target,
                                    &mut self.solver,
                                    synth_b,
                                    ext_fill_b,
                                    2,
                                );
                                tot_nodes = tot_nodes.saturating_add(lused);
                                lok
                            } else {
                                false
                            };
                        }
                    } else {
                        consec_rs_fails = consec_rs_fails.saturating_add(1);
                        mark_rs_fail(si, &rs_wins, &mut rs_fails);
                        fail_nodes = fail_nodes.saturating_add(rnodes);
                    }
                } else {
                    fail_nodes = fail_nodes.saturating_add(used);
                }
            }
        } else {
        'grow: for chunk in rem.chunks(8) {
            if fail_nodes >= fail_cap
                || tot_nodes >= tot_cap
                || cert_w.saturating_add(rem_left) <= old_lb
            {
                break;
            }
            if chunk.len() >= 2 {
                let mut cand_sh = cert_sh;
                let mut add_w = 0u128;
                for &(w, si) in chunk {
                    cand_sh.set(si);
                    add_w = add_w.saturating_add(w);
                }
                let (ok, used, _) = try_follow(cand_sh, &mut self.solver, chunk_b);
                tot_nodes = tot_nodes.saturating_add(used);
                if ok {
                    for &(_, si) in chunk {
                        mark_rs_win(si, &mut rs_wins);
                    }
                    cert_sh = cand_sh;
                    cert_w = cert_w.saturating_add(add_w);
                    rem_left = rem_left.saturating_sub(add_w);
                    continue;
                }
                // Charge only a fraction of exploratory 8-batch probes against `fail_cap` so
                // one outlier shape per batch doesn't halt per-shape harvesting prematurely.
                fail_nodes = fail_nodes.saturating_add(used / 3);
            }
            for sub in chunk.chunks(4) {
                if sub.len() >= 2
                    && chunk.len() > 4
                    && fail_nodes < fail_cap
                    && tot_nodes < tot_cap
                {
                    let mut sub_sh = cert_sh;
                    let mut sub_w = 0u128;
                    for &(w, si) in sub {
                        sub_sh.set(si);
                        sub_w = sub_w.saturating_add(w);
                    }
                    let (ok, used, _) = try_follow(sub_sh, &mut self.solver, chunk_b);
                    tot_nodes = tot_nodes.saturating_add(used);
                    if ok {
                        for &(_, si) in sub {
                            mark_rs_win(si, &mut rs_wins);
                        }
                        cert_sh = sub_sh;
                        cert_w = cert_w.saturating_add(sub_w);
                        rem_left = rem_left.saturating_sub(sub_w);
                        continue;
                    }
                    fail_nodes = fail_nodes.saturating_add(used / 3);
                }
                for &(w, si) in sub {
                    if fail_nodes >= fail_cap
                        || tot_nodes >= tot_cap
                        || cert_w.saturating_add(rem_left) <= old_lb
                    {
                        break 'grow;
                    }
                    rem_left = rem_left.saturating_sub(w);
                    let mut cand_sh = cert_sh;
                    cand_sh.set(si);
                    let (mut ok, used, retryable) = try_follow(cand_sh, &mut self.solver, one_b);
                    tot_nodes = tot_nodes.saturating_add(used);
                    if !ok
                        && retryable
                        && resynth_nodes < resynth_cap
                        && consec_rs_fails < consec_rs_cap
                        && fail_nodes < fail_cap
                        && tot_nodes < tot_cap
                        && w.saturating_mul(160) >= old_lb.max(cert_w)
                        && !is_rs_cold(si, &rs_wins, &rs_fails)
                    {
                        // Necessary-condition screen: skip full multi-shape `try_synth` if single
                        // shape `si` is unconditionally unwinnable on its own.
                        let mut one = ShapeSet::EMPTY;
                        one.set(si);
                        let solo_dead = if let Some(st_a) = build_after(one) {
                            let solo_tx = self.solver.begin_hint_tx();
                            self.solver.reset_search_limits(Some(one_b));
                            let (solo_ok, _) = self.solver.can_make(&st_a, self.ctx, self.target);
                            let solo_ab = self.solver.aborted();
                            let dead = !solo_ok && !solo_ab;
                            let solo_used = self.solver.nodes();
                            self.solver.finish_hint_tx(solo_tx, false);
                            tot_nodes = tot_nodes.saturating_add(solo_used);
                            if dead {
                                mark_rs_fail(si, &rs_wins, &mut rs_fails);
                                fail_nodes = fail_nodes.saturating_add(solo_used);
                            } else if solo_ab {
                                resynth_nodes = resynth_nodes.saturating_add(solo_used);
                            }
                            dead
                        } else {
                            true
                        };
                        if !solo_dead {
                            ok = try_synth(cand_sh, &mut self.solver, synth_b, &mut cert_nodes);
                            let rnodes = self.solver.nodes();
                            resynth_nodes = resynth_nodes.saturating_add(rnodes);
                            tot_nodes = tot_nodes.saturating_add(rnodes);
                            if ok {
                                consec_rs_fails = 0;
                            } else {
                                consec_rs_fails = consec_rs_fails.saturating_add(1);
                                mark_rs_fail(si, &rs_wins, &mut rs_fails);
                                fail_nodes = fail_nodes.saturating_add(rnodes);
                            }
                        }
                    } else if !ok {
                        fail_nodes = fail_nodes.saturating_add(used);
                    }
                    if ok {
                        cert_sh = cand_sh;
                        cert_w = cert_w.saturating_add(w);
                        consec_rs_fails = 0;
                        mark_rs_win(si, &mut rs_wins);
                    }
                }
            }
        }
        }

        if cert_w <= old_lb {
            self.lines[idx].core_synth_fail_budget = warm_b;
            self.solver.finish_hint_tx(core_tx, false);
            return false;
        }
        let Some(core_root) =
            build_state_with_explicit_pins(&self.root, self.ctx, cert_sh, &pe, &pw)
        else {
            self.solver.finish_hint_tx(core_tx, false);
            return false;
        };
        let mut new_combo = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads: self.lines[idx].combo.leads.clone(),
            states: Vec::new(),
            clauses: Vec::new(),
        };
        insert_merged_states_into_combo(
            &self.root,
            self.ctx,
            self.total_layouts,
            &mut new_combo,
            std::slice::from_ref(&core_root),
        );
        if new_combo.layouts <= old_lb {
            self.lines[idx].core_synth_fail_budget = warm_b;
            self.solver.finish_hint_tx(core_tx, false);
            return false;
        }
        self.lines[idx].core_synth_fail_budget = 0;

        // Exact disjoint redistribution: `old_combo \ new_combo` returns to `pending_live`, while
        // `new_combo` is subtracted from `pending_live` (and any unabsorbed piece of popped `r_st`
        // returns too), keeping `LB + pending == UB` bit-for-bit identical to `old_ub`!
        let mut returned: Vec<(u128, State)> = Vec::new();
        for old_st in &self.lines[idx].combo.states {
            for dst in subtract_combo_from_state(&self.root, self.ctx, old_st, &new_combo) {
                let dw = count_layouts(&dst, self.ctx);
                if dw > 0 {
                    returned.push((dw, dst));
                }
            }
        }
        if sweep_after {
            for rst_rem in subtract_combo_from_state(&self.root, self.ctx, r_st, &new_combo) {
                let rw = count_layouts(&rst_rem, self.ctx);
                if rw > 0 {
                    returned.push((rw, rst_rem));
                }
            }
        }

        self.solver.finish_hint_tx(core_tx, true);
        self.solver.finish_hint_tx(tx, true);
        // `try_same_family_chunked_core_upgrade` already scanned every live `(pe, pw)` shape at
        // `synth_b = 2 * warm_b`, so avoid re-sweeping `(pe, pw)` synchronously at `warm_b`
        // (which wasted 3-4s on already-rejected shapes and re-entered sliver upgrade at `warm_b`);
        // instead record `warm_b` for anytime `2 * warm_b` re-sweep escalation and, on 1-pin cores,
        // queue 2-pin/complement refinements (plus a fast hint-only partial-`D` sweep if forbidden).
        self.commit_upgraded_line_combo(
            idx,
            new_combo,
            std::slice::from_ref(&core_root),
            returned,
            warm_b,
            old_ub,
            None,
        );
        if sweep_after {
            self.lines[idx]
                .swept_pins
                .entry((pe, pw))
                .and_modify(|b| *b = (*b).max(warm_b))
                .or_insert(warm_b);
            if !self.lines[idx].forbidden.is_empty() {
                self.sweep_pin_with_hints(idx, pe, pw, warm_b, false, false, false);
            }
            if count_pins(&pe, &pw) == 1 {
                self.enqueue_1pin_refinements_after_chunked_spawn(idx, first_lead, pe, pw, warm_b);
                self.enqueue_1pin_complement_fallbacks(idx, first_lead, pe, pw, warm_b);
            }
        }
        true
    }

}
