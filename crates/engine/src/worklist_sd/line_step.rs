//! CandidateLine residual steps, conflict-driven spawning, peer fusion, and strict dominance.

use super::*;

impl<'a> WorklistSymbolicSuitPlay<'a> {
    /// Same-Lead Peer Fusion: when two active lines `A` and `B` share the same opening lead `c0`
    /// and `B` covers a pin family `(b_pe, b_pw)` with uncovered weight outside `A` (e.g. `♥J(W)`
    /// on `4♠ T2` vs `A`'s `♥J(E)`, or `♣Q(W)∧♣J(W)` / `♦K(E)` on `6NT T2` vs `A`'s `♣Q(W)`),
    /// warm `hint_tt` on a compact Core Pair `[1-shape rep(A), 1-shape rep(B)]` (~50ms) and
    /// sweep `(b_pe, b_pw)` directly into `A` via `sweep_pin_with_hints`!
    /// 100% sound (Phase B verifies the full exact union against `A`), zero new lines spawned!
    pub(super) fn try_fuse_same_lead_peer(&mut self, allow_sub_incumbent: bool) {
        if self.lines.len() < 2 {
            return;
        }
        let shift = (self.step_count / 64).min(40) as u32;
        let mult = 1u64.checked_shl(shift).unwrap_or(u64::MAX / 2);
        let fuse_b = self
            .cfg
            .initial_leaf_budget
            .max(600_000)
            .saturating_mul(mult)
            .min(u64::MAX / 2);

        // Pick the unfused same-lead pair `(A, B)` maximizing projected post-fusion LB
        // `LB(A) + uncov(B \ A)`. Routine fusion passes require `proj > best_lb`; periodic
        // consolidation passes (`allow_sub_incumbent`) also merge secondary same-lead branches.
        let best_lb = self.best_line_idx().map_or(0, |bi| self.lines[bi].lb());
        let mut target_pair: Option<(u128, u128, usize, State, [u16; 4], [u16; 4], Option<Card>)> =
            None;
        for ai in 0..self.lines.len() {
            let c0 = self.lines[ai].root_lead;
            let a_id = self.lines[ai].id;
            let a_lb = self.lines[ai].lb();
            for bi in 0..self.lines.len() {
                if bi == ai || self.lines[bi].root_lead != c0 {
                    continue;
                }
                // Fuse when `A` is at least half as strong as `B` (`2 * LB(A) >= LB(B)`):
                // skips tiny junk lines (`0.4%`) while letting strong same-lead challengers
                // (`28%` vs `31%`) absorb compatible pin families from their sibling!
                if a_lb.saturating_mul(2) < self.lines[bi].lb() {
                    continue;
                }
                for st in &self.lines[bi].combo.states {
                    let (b_pe, b_pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                    if self
                        .fused_peer_pins
                        .get(&(a_id, b_pe, b_pw))
                        .is_some_and(|&prev_b| prev_b >= fuse_b)
                    {
                        continue;
                    }
                    // Never fuse a region that overlaps `A`'s explicit forbidden set `D`.
                    let st_allowed = self.subtract_forbidden(st, &self.lines[ai].forbidden);
                    let uncov: u128 = st_allowed
                        .iter()
                        .map(|p| {
                            uncovered_weight_vs_combo(&self.root, self.ctx, p, &self.lines[ai].combo)
                        })
                        .sum();
                    let proj = a_lb.saturating_add(uncov);
                    if uncov > 0
                        && (allow_sub_incumbent || proj > best_lb)
                        && target_pair.as_ref().map_or(true, |tp| {
                            (proj, uncov) > (tp.0, tp.1)
                        })
                    {
                        target_pair = Some((proj, uncov, ai, *st, b_pe, b_pw, c0));
                    }
                }
            }
        }

        let Some((_, _, ai, b_st, b_pe, b_pw, c0)) = target_pair else {
            return;
        };
        let a_id = self.lines[ai].id;
        self.fused_peer_pins.insert((a_id, b_pe, b_pw), fuse_b);

        let Some(root_after) = apply_root_lead(&self.root, self.ctx, c0) else {
            return;
        };
        // Pick 1 heaviest shape from `A`'s heaviest state + 1 heaviest uncovered shape from `b_st`.
        let a_rep_after = self.lines[ai]
            .combo
            .states
            .iter()
            .max_by_key(|s| count_layouts(s, self.ctx))
            .and_then(|s0| {
                let (ape, apw) = explicit_pins_relative_to_root(s0, &self.root, self.ctx);
                s0.valid_shapes
                    .iter_ones()
                    .filter_map(|si| {
                        let mut one_sh = ShapeSet::EMPTY;
                        one_sh.set(si);
                        let one_st = build_state_with_explicit_pins(
                            &self.root, self.ctx, one_sh, &ape, &apw,
                        )?;
                        let w = count_layouts(&one_st, self.ctx);
                        let after = apply_root_lead(&one_st, self.ctx, c0)?;
                        Some((w, after))
                    })
                    .max_by_key(|&(w, _)| w)
                    .map(|(_, after)| after)
            });
        let mut b_cands: Vec<(u128, [u8; 4], State)> = b_st
            .valid_shapes
            .iter_ones()
            .filter_map(|si| {
                let mut one_sh = ShapeSet::EMPTY;
                one_sh.set(si);
                let one_st = build_state_with_explicit_pins(
                    &self.root, self.ctx, one_sh, &b_pe, &b_pw,
                )?;
                let uncov = uncovered_weight_vs_combo(
                    &self.root,
                    self.ctx,
                    &one_st,
                    &self.lines[ai].combo,
                );
                if uncov == 0 {
                    return None;
                }
                let after = apply_root_lead(&one_st, self.ctx, c0)?;
                Some((uncov, self.ctx.shapes[si], after))
            })
            .collect();

        if let Some(ra) = a_rep_after {
            self.solver.apply_hint_overlay(&self.lines[ai].hint_overlay);
            self.solver.clear_hint_write_log();
            let mut failed_shapes: Vec<[u8; 4]> = Vec::new();
            for _ in 0..3 {
                if b_cands.is_empty() {
                    break;
                }
                let Some(pi) = pick_farthest_shape_idx(&b_cands, &failed_shapes) else {
                    break;
                };
                let (_, b_sh, rb) = b_cands.swap_remove(pi);
                let pair = compress_states_by_pins(&root_after, self.ctx, &[ra, rb]);
                let fuse_tx = self.solver.begin_hint_tx();
                let fuse_res =
                    can_make_union(&pair, self.ctx, self.target, &mut self.solver, fuse_b);
                if fuse_res == Some(true) && self.solver.overwrote_hint_since(fuse_tx) {
                    self.solver.retain_only_hint_writes_since(fuse_tx);
                }
                self.solver.finish_hint_tx(fuse_tx, fuse_res == Some(true));
                match fuse_res {
                    Some(true) => {
                        // Save the freshly-warmed joint `[ra, rb]` hints into `ai`'s overlay so
                        // `sweep_pin_with_hints` does NOT overwrite them with stale pre-fusion hints!
                        let mut merged_overlay = self.lines[ai].hint_overlay.clone();
                        self.solver.drain_hint_writes_into(&mut merged_overlay);
                        let prev_lb = self.lines[ai].lb();
                        let saved_overlay =
                            std::mem::replace(&mut self.lines[ai].hint_overlay, merged_overlay);
                        self.sweep_pin_with_hints(ai, b_pe, b_pw, fuse_b, true, false, true);
                        if self.lines[ai].lb() == prev_lb {
                            // Restore old overlay if fusion didn't grow `ai`.
                            self.lines[ai].hint_overlay = saved_overlay;
                        }
                        break;
                    }
                    Some(false) => {
                        failed_shapes.push(b_sh);
                    }
                    None => break,
                }
            }
        }
    }


    /// Handles a newly proven individually SD-winnable block `seed_st` from `GlobalDdStep`:
    /// - Spawns a `CandidateLine` for `leads[0]` if not yet represented.
    /// - Also probes any other unrepresented legal root play on `seed_st` so alternative opening
    ///   leads (e.g. `♥K` vs `♣A` on `4♠` T2) are never masked by move ordering!
    /// - Promotes any uncovered residual of `seed_st` onto the best existing line at `tier = 2`.
    pub(super) fn route_global_live_block(&mut self, seed_st: State, leads: Vec<Card>) {
        let mut seed_root_lead = self.canonical_root_lead(&leads);
        if let Some(lead0) = seed_root_lead {
            // If a mid-trick seed happened to solve with a non-unblocking higher same-outcome card
            // (e.g. `♠Q` under `♠A` or 4th-seat `♥Q` ruff), prefer its strictly lower canonical
            // counterpart `c_lo` whenever `c_lo` also certifies `seed_st`.
            let mut chosen = lead0;
            if let Some(c_lo) = self.preferred_lower_mid_trick_root_play(lead0) {
                if !self.is_root_lead_active_or_retired(c_lo) {
                    if let Some(lo_after) = seed_st.apply_move(self.ctx, c_lo) {
                        let lo_b = self.cfg.initial_leaf_budget.max(400_000);
                        let lo_tx = self.solver.begin_hint_tx();
                        self.solver.reset_search_limits(Some(lo_b));
                        let (lo_ok, _) = self.solver.can_make(&lo_after, self.ctx, self.target);
                        let won = !self.solver.aborted() && lo_ok;
                        self.solver.finish_hint_tx(lo_tx, won);
                        if won {
                            chosen = c_lo;
                            seed_root_lead = Some(c_lo);
                        }
                    }
                }
            }
            if !self.is_root_lead_active_or_retired(chosen) {
                let mut canon_leads = leads.clone();
                if let Some(first) = canon_leads.first_mut() {
                    *first = chosen;
                }
                self.spawn_line(seed_st, canon_leads);
            }
        } else if !self.root.current_player().is_declarer_side() && self.lines.is_empty() {
            self.spawn_line(seed_st, leads.clone());
            return;
        }

        if self.root.current_player().is_declarer_side() {
            let seed_w = count_layouts(&seed_st, self.ctx);
            if seed_w > 0 {
                let init_alt_b = self.cfg.initial_leaf_budget.max(250_000);
                let mut root_plays: Vec<Card> = Vec::new();
                self.root.legal_moves_equiv(self.ctx, &mut root_plays);
                let mut by_suit: [Vec<Card>; 4] = Default::default();
                for c in root_plays {
                    let c = self.root.canonicalize_touching_card(c);
                    if self.is_root_lead_active_or_retired(c)
                        || self.preferred_lower_mid_trick_root_play(c).is_some()
                    {
                        continue;
                    }
                    by_suit[c.suit_idx()].push(c);
                }
                let mut suit_seen = [false; 4];
                for l in &self.lines {
                    if let Some(rl) = l.root_lead {
                        suit_seen[rl.suit_idx()] = true;
                    }
                }
                for &rl in &self.retired_root_leads {
                    suit_seen[rl.suit_idx()] = true;
                }
                // Enqueue one representative per unrepresented suit first so every legal suit gets
                // an initial line before probing secondary cards in an already-spawned suit, then
                // interleave remaining cards round-robin across suits.
                let mut cursor = [0usize; 4];
                let mut enqueue_alt = |c: Card| {
                    if let Some(existing) = self.pending_alt_leads.iter_mut().find(|e| e.2 == c) {
                        if seed_w > existing.0 {
                            *existing = (seed_w, seed_st, c, existing.3.min(init_alt_b));
                        }
                    } else {
                        self.pending_alt_leads
                            .push_back((seed_w, seed_st, c, init_alt_b));
                    }
                };
                for s in 0..4 {
                    if !suit_seen[s] {
                        if let Some(&c) = by_suit[s].first() {
                            enqueue_alt(c);
                            cursor[s] = 1;
                        }
                    }
                }
                loop {
                    let mut any = false;
                    for s in 0..4 {
                        if let Some(&c) = by_suit[s].get(cursor[s]) {
                            any = true;
                            cursor[s] += 1;
                            enqueue_alt(c);
                        }
                    }
                    if !any {
                        break;
                    }
                }
            }
        }

        // Promote only portions of `seed_st` still present in `pending` (keeping `UB` strictly
        // monotone), and offer excluded same-lead live blocks as conflict branches.
        if let Some(bi) = self.best_line_idx() {
            let uncov =
                uncovered_weight_vs_combo(&self.root, self.ctx, &seed_st, &self.lines[bi].combo);
            if uncov > 0 {
                let promo_tier = if self.lines[bi].combo.states.len() >= 2 { 2 } else { 1 };
                let promo_b = self.cfg.initial_leaf_budget.max(300_000);
                let mut in_pending = 0u128;
                for p in subtract_combo_from_state(
                    &self.root,
                    self.ctx,
                    &seed_st,
                    &self.lines[bi].combo,
                ) {
                    if count_layouts(&p, self.ctx) > 0 {
                        in_pending = in_pending.saturating_add(
                            self.lines[bi].promote_pending_intersecting(
                                &self.root,
                                self.ctx,
                                &p,
                                promo_tier,
                                promo_b,
                            ),
                        );
                    }
                }
                if in_pending < uncov && self.lines[bi].root_lead == seed_root_lead {
                    self.offer_incompatible_seed(bi, seed_st, leads);
                }
            }
        }
    }

    /// Offers an individually SD-winnable region `seed_st` that was PROVEN INCOMPATIBLE with an
    /// existing line `src_idx` as a new `CandidateLine` if `src_idx` is still contending
    /// (`src_idx == best_idx || UB(src_idx) > best_LB`) AND `seed_st \ ⋃_{same lead} Covered(L_j)`
    /// is non-empty.
    pub(super) fn offer_incompatible_seed(&mut self, src_idx: usize, seed_st: State, leads: Vec<Card>) {
        let w = count_layouts(&seed_st, self.ctx);
        if w == 0 {
            return;
        }
        let src_id = self.lines[src_idx].id;
        // Defer conflict-branch spawning onto its own scheduler turn so primary 1-pin/conjunction
        // sweeps complete in sub-second steps without nested multi-second spawn cascades.
        if self.deferred_spawns.iter().any(|&(_, sid, st, ref lds)| {
            sid == src_id
                && st.valid_shapes == seed_st.valid_shapes
                && st.pinned_e == seed_st.pinned_e
                && st.pinned_w == seed_st.pinned_w
                && self.canonical_root_lead(lds) == self.canonical_root_lead(&leads)
        }) {
            return;
        }
        self.deferred_spawns.push((w, src_id, seed_st, leads));
    }

    /// Drains queued alternative root plays until one spawns a new `CandidateLine` or the per-step
    /// probe budget is reached (so refuted leads clear quickly while live leads spawn one per step).
    pub(super) fn pop_pending_alt_lead(&mut self) -> bool {
        let alt_lead_b = self.cfg.initial_leaf_budget.max(250_000);
        let step_probe_cap = alt_lead_b.saturating_mul(3);
        let mut probe_spent = 0u64;
        let max_iters = self.pending_alt_leads.len();
        for _ in 0..max_iters {
            let Some((seed_w, seed_st, c, item_b)) = self.pending_alt_leads.pop_front() else {
                break;
            };
            let c = self.root.canonicalize_touching_card(c);
            if self.is_root_lead_active_or_retired(c) {
                continue;
            }
            let Some(st_after) = seed_st.apply_move(self.ctx, c) else {
                continue;
            };
            let probe_b = item_b.max(alt_lead_b);
            let dd_b = if item_b > alt_lead_b {
                (probe_b / 3).max(80_000)
            } else {
                60_000
            };
            let shared = SharedState::from_state(&st_after, self.ctx);
            let mut dd_lost = false;
            let base_ws = extract_up_to_two_witnesses(&st_after, self.ctx);
            for &(ew, ww) in &base_ws {
                self.dd_concrete.reset_search_limits(Some(dd_b));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&shared.to_dd_state(ew, ww), self.target);
                if !self.dd_concrete.aborted() && !ok {
                    dd_lost = true;
                    break;
                }
            }
            if !dd_lost && item_b > alt_lead_b {
                for (ew, ww) in self.extract_covering_witnesses(&st_after) {
                    if base_ws.contains(&(ew, ww)) {
                        continue;
                    }
                    self.dd_concrete.reset_search_limits(Some(dd_b));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() && !ok {
                        dd_lost = true;
                        break;
                    }
                }
            }
            if dd_lost {
                continue;
            }
            let pre_n = self.lines.len();
            self.solver.clear_hint_tt();
            self.solver.reset_search_limits(Some(probe_b));
            let (ok, _) = self.solver.can_make(&st_after, self.ctx, self.target);
            probe_spent = probe_spent.saturating_add(self.solver.nodes());
            if self.solver.aborted() {
                self.pending_alt_leads.push_back((
                    seed_w,
                    seed_st,
                    c,
                    escalate_budget(probe_b),
                ));
            } else if ok {
                self.spawn_line(seed_st, vec![c]);
                if self.lines.len() > pre_n {
                    return true;
                }
            }
            if probe_spent >= step_probe_cap {
                return true;
            }
        }
        // Only consume the whole step when the probe spent substantial work; cheap DD/symbolic
        // refutations fall through so the scheduled line step still executes immediately.
        probe_spent >= alt_lead_b
    }

    /// Maximum explicit-pin count treated as a primary strategic conflict fork off `src`: `1` in
    /// general, or `2` on low-coverage (`best_lb < 1/16`) deals where `src` itself carries only
    /// `>= 2`-pin states (so a heavier 2-pin conjunction is the primary strategic alternative).
    #[inline]
    fn primary_conflict_pin_cap(&self, src: &CandidateLine, best_lb: u128) -> u32 {
        let pure_2pin_src = best_lb.saturating_mul(16) < self.total_layouts
            && !src.combo.states.is_empty()
            && src.combo.states.iter().all(|st| {
                let (spe, spw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                count_pins(&spe, &spw) >= 2
            });
        if pure_2pin_src { 2 } else { 1 }
    }

    /// Returns `true` when `deferred_spawns` holds an immediately spawnable primary strategic
    /// branch off a matured contending line.
    pub(super) fn has_ready_primary_conflict_spawn(
        &self,
        best_idx: Option<usize>,
        best_lb: u128,
    ) -> bool {
        let best_id = best_idx.map(|i| self.lines[i].id);
        let min_steps = if self.pending_alt_leads.is_empty() { 1 } else { 2 };
        self.deferred_spawns.iter().any(|&(_, src_id, seed_st, _)| {
            let Some(src) = self.lines.iter().find(|l| l.id == src_id) else {
                return false;
            };
            if !(src.steps_taken >= min_steps || !src.has_work()) {
                return false;
            }
            let contending = src.ub() > best_lb
                || Some(src.id) == best_id
                || (src.forbidden.is_empty()
                    && src.has_vc_unmergeable
                    && best_idx.is_some_and(|bi| self.lines[bi].root_lead == src.root_lead));
            if !contending {
                return false;
            }
            let (pe, pw) = explicit_pins_relative_to_root(&seed_st, &self.root, self.ctx);
            let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
            np <= self.primary_conflict_pin_cap(src, best_lb)
        })
    }

    pub(super) fn pop_deferred_spawn(&mut self, max_pins: Option<u32>) -> bool {
        let best_lb = self.lines.iter().map(|l| l.lb()).max().unwrap_or(0);
        let best_id = self.best_line_idx().map(|i| self.lines[i].id);
        let any_contending_work = self
            .lines
            .iter()
            .any(|l| l.has_work() && (l.ub() > best_lb || Some(l.id) == best_id));
        loop {
            let best_pos = self
                .deferred_spawns
                .iter()
                .enumerate()
                .filter_map(|(pos, (w, src_id, seed_st, _))| {
                    let src = self.lines.iter().find(|l| l.id == *src_id);
                    let contending = src.is_some_and(|l| {
                        l.ub() > best_lb
                            || Some(l.id) == best_id
                            || (l.forbidden.is_empty()
                                && l.has_vc_unmergeable
                                && best_id.is_some_and(|bid| {
                                    self.lines
                                        .iter()
                                        .find(|b| b.id == bid)
                                        .is_some_and(|b| b.root_lead == l.root_lead)
                                }))
                    });
                    if let Some(mp) = max_pins {
                        if !contending && any_contending_work {
                            return None;
                        }
                        let src_l = src?;
                        let primary_cap = self.primary_conflict_pin_cap(src_l, best_lb);
                        let eff_mp = mp.max(primary_cap);
                        let (pe, pw) = explicit_pins_relative_to_root(seed_st, &self.root, self.ctx);
                        let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                        let min_steps =
                            if np <= primary_cap && self.pending_alt_leads.is_empty() {
                                1
                            } else {
                                2
                            };
                        if np > eff_mp
                            || !(src_l.steps_taken >= min_steps || !src_l.has_work())
                        {
                            return None;
                        }
                    }
                    Some((pos, (contending, *w, std::cmp::Reverse(pos))))
                })
                .max_by_key(|&(_, key)| key)
                .map(|(pos, _)| pos);
            let Some(best_pos) = best_pos else {
                return false;
            };
            let (_, src_id, seed_st, leads) = self.deferred_spawns.swap_remove(best_pos);
            let Some(src_idx) = self.lines.iter().position(|l| l.id == src_id) else {
                continue;
            };
            let pre_n = self.lines.len();
            self.offer_incompatible_seed_now(src_idx, seed_st, leads);
            if self.lines.len() > pre_n {
                return true;
            }
        }
    }

    pub(super) fn offer_incompatible_seed_now(&mut self, src_idx: usize, seed_st: State, leads: Vec<Card>) {
        let target_lead = self.canonical_root_lead(&leads);
        let same_lead_best_lb = self
            .lines
            .iter()
            .filter(|l| l.root_lead == target_lead)
            .map(|l| l.lb())
            .max()
            .unwrap_or(0);
        // Same-lead B&B only (Principle 8): skip spawning a conflict branch off `src_idx` only
        // when `src_idx` already has a restricted `forbidden` set whose `UB` cannot exceed the
        // best same-lead `LB` (never suppress a distinct opening lead using another lead's `LB`,
        // and never suppress an unforbidden line whose `V_C`-excluded layouts can form a stronger
        // same-lead line).
        if !self.lines[src_idx].forbidden.is_empty()
            && self.lines[src_idx].ub() <= same_lead_best_lb
        {
            return;
        }
        let mut rem = vec![seed_st];
        for (li, line) in self.lines.iter().enumerate() {
            if line.root_lead != target_lead {
                continue;
            }
            if li != src_idx
                && self.lines[src_idx].forbidden.is_empty()
                && !line.forbidden.is_empty()
                && line.ub() <= same_lead_best_lb
                && line.forbidden.iter().any(|lf| count_layouts(lf, self.ctx) > 0)
            {
                continue;
            }
            let mut next = Vec::new();
            for st in rem {
                next.extend(subtract_combo_from_state(
                    &self.root,
                    self.ctx,
                    &st,
                    &line.combo,
                ));
            }
            rem = next;
            if rem.is_empty() {
                return;
            }
        }
        let Some((_, u_st)) = rem
            .into_iter()
            .map(|st| (count_layouts(&st, self.ctx), st))
            .filter(|&(w, _)| w > 0)
            .max_by_key(|&(w, _)| w)
        else {
            return;
        };
        self.solver.clear_hint_tt();
        self.spawn_line_inner(u_st, leads, Some(src_idx));
        if src_idx < self.lines.len() {
            self.solver
                .apply_hint_overlay(&self.lines[src_idx].hint_overlay);
        }
    }

    pub(super) fn spawn_line(&mut self, seed_st: State, leads: Vec<Card>) {
        self.spawn_line_inner(seed_st, leads, None);
    }

    /// Spawns a new `(C, D, U)` branch. When `conflict_parent = Some(p_idx)`, performs
    /// **Conflict-Driven `(C_compat ∪ {R}, D ∪ Δ_conflict)` branching**:
    /// - Tests each symbolic pin family in `parent.combo` against `clean_seed` (`R`) using diverse
    ///   L1-shape representatives: compatible families join `C_new`, while conflicting families
    ///   are added to `D_new` (`forbidden`) so the new branch can NEVER re-absorb its parent's
    ///   conflicting commitment!
    pub(super) fn spawn_line_inner(
        &mut self,
        seed_st: State,
        leads: Vec<Card>,
        conflict_parent: Option<usize>,
    ) {
        let first_lead = self.canonical_root_lead(&leads);
        let mut leads = leads;
        if let Some(c0) = first_lead {
            if let Some(first) = leads.first_mut() {
                *first = c0;
            } else {
                leads.push(c0);
            }
        }
        let (orig_pe, orig_pw) = explicit_pins_relative_to_root(&seed_st, &self.root, self.ctx);
        let orig_npins: u32 = orig_pe
            .iter()
            .chain(orig_pw.iter())
            .map(|m| m.count_ones())
            .sum();
        let clean_seed = self.unpin_seed(
            seed_st,
            first_lead,
            self.cfg.initial_leaf_budget.max(300_000),
        );
        // Suppress duplicate same-lead clones: if `unpin_seed` generalized a tiny sliver back
        // into a region already 100% covered by an active (non-dominated) line with the same
        // opening lead, skip spawning a redundant copy!
        let cur_same_lead_lb = self
            .lines
            .iter()
            .filter(|l| l.root_lead == first_lead)
            .map(|l| l.lb())
            .max()
            .unwrap_or(0);
        if self.lines.iter().any(|l| {
            l.root_lead == first_lead
                && (l.forbidden.is_empty() || l.ub() > cur_same_lead_lb)
                && uncovered_weight_vs_combo(&self.root, self.ctx, &clean_seed, &l.combo) == 0
        })
        {
            return;
        }
        let (pe, pw) = explicit_pins_relative_to_root(&clean_seed, &self.root, self.ctx);

        let mut compat_reps: Vec<(State, [u16; 4], [u16; 4])> = Vec::new();
        let mut forbidden_d: Vec<State> = conflict_parent
            .filter(|&p| p < self.lines.len())
            .map(|p| self.lines[p].forbidden.clone())
            .unwrap_or_default();

        {
            if let Some(clean_after) = apply_root_lead(&clean_seed, self.ctx, first_lead) {
                if let Some(ra) = apply_root_lead(&self.root, self.ctx, first_lead) {
                    // Gather candidate symbolic pin families from `conflict_parent` (if present)
                    // or from the heaviest same-lead peer state otherwise.
                    let mut peer_fams: Vec<(u128, State, [u16; 4], [u16; 4])> = Vec::new();
                    if let Some(p_idx) = conflict_parent.filter(|&p| p < self.lines.len()) {
                        for st in &self.lines[p_idx].combo.states {
                            let (ope, opw) =
                                explicit_pins_relative_to_root(st, &self.root, self.ctx);
                            let w = count_layouts(st, self.ctx);
                            if w > 0 {
                                peer_fams.push((w, *st, ope, opw));
                            }
                        }
                        peer_fams.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                    } else {
                        let mut best_peer: Option<(u128, State, [u16; 4], [u16; 4])> = None;
                        for other in &self.lines {
                            if other.root_lead != first_lead {
                                continue;
                            }
                            for st in &other.combo.states {
                                let (ope, opw) =
                                    explicit_pins_relative_to_root(st, &self.root, self.ctx);
                                if ope == pe && opw == pw {
                                    continue;
                                }
                                let w = count_layouts(st, self.ctx);
                                if w <= 1 {
                                    continue;
                                }
                                if best_peer.as_ref().map_or(true, |bp| w > bp.0) {
                                    best_peer = Some((w, *st, ope, opw));
                                }
                            }
                        }
                        if let Some(bp) = best_peer {
                            peer_fams.push(bp);
                        }
                    }

                    let pair_b = if conflict_parent.is_some() {
                        self.cfg.initial_leaf_budget.max(400_000)
                    } else {
                        self.cfg.initial_leaf_budget.max(600_000)
                    };
                    let init_forb_len = forbidden_d.len();
                    // Check compact symbolic families (`n_pins <= 2`) first, and only probe deep
                    // subtraction slivers (`n_pins > 2`) if no conflict family has been identified
                    // yet (avoids 15+ multi-state probes when spawning from a fragmented parent).
                    peer_fams.sort_unstable_by(|a, b| {
                        let na: u32 = a.2.iter().chain(a.3.iter()).map(|m| m.count_ones()).sum();
                        let nb: u32 = b.2.iter().chain(b.3.iter()).map(|m| m.count_ones()).sum();
                        (na > 2).cmp(&(nb > 2)).then_with(|| b.0.cmp(&a.0))
                    });
                    let parent_lb = conflict_parent
                        .filter(|&p| p < self.lines.len())
                        .map_or(0, |p| self.lines[p].lb());
                    let max_peer_probes = 6usize.saturating_add(sat_usize(self.step_count / 128));
                    let mut forbidden_w: u128 = 0;
                    let mut aborts_seen: usize = 0;
                    let mut peer_probes: usize = 0;
                    let mut active_reps_after: Vec<State> = vec![clean_after];
                    for (peer_w, peer_st, ope, opw) in peer_fams {
                        let o_npins = count_pins(&ope, &opw);
                        if conflict_parent.is_some() {
                            if peer_probes >= max_peer_probes
                                || (peer_probes >= 3
                                    && forbidden_d.len() > init_forb_len
                                    && !compat_reps.is_empty())
                            {
                                break;
                            }
                            if o_npins > 2 && forbidden_d.len() > init_forb_len {
                                break;
                            }
                            if peer_w.saturating_mul(128) < parent_lb
                                && (forbidden_d.len() > init_forb_len || !compat_reps.is_empty())
                            {
                                continue;
                            }
                            if o_npins >= 2
                                && (forbidden_w.saturating_mul(2) > parent_lb
                                    || compat_reps.len() >= 2)
                            {
                                continue;
                            }
                            if aborts_seen >= 2 && o_npins >= 1 {
                                break;
                            }
                        }
                        let mut rep_cands: Vec<(u128, [u8; 4], State)> = Vec::new();
                        for si in peer_st.valid_shapes.iter_ones() {
                            let mut one_sh = ShapeSet::EMPTY;
                            one_sh.set(si);
                            if let Some(one_st) = build_state_with_explicit_pins(
                                &self.root, self.ctx, one_sh, &ope, &opw,
                            ) {
                                for piece in subtract_state_from_region(
                                    &self.root,
                                    self.ctx,
                                    &one_st,
                                    &clean_seed,
                                ) {
                                    let pw_l = count_layouts(&piece, self.ctx);
                                    if pw_l > 0 {
                                        rep_cands.push((pw_l, self.ctx.shapes[si], piece));
                                    }
                                }
                            }
                        }
                        let mut failed_shapes: Vec<[u8; 4]> = Vec::new();
                        let mut direct_false_reps: Vec<State> = Vec::new();
                        let mut fam_compat = false;
                        let mut saw_false = false;
                        let max_rep_tries = if conflict_parent.is_some() && active_reps_after.len() >= 2 {
                            1
                        } else if active_reps_after.len() >= 3 {
                            2
                        } else {
                            3
                        };
                        for _ in 0..max_rep_tries {
                            if rep_cands.is_empty() {
                                break;
                            }
                            let Some(pi) = pick_farthest_shape_idx(&rep_cands, &failed_shapes)
                            else {
                                break;
                            };
                            let (_, rep_sh, rep_st) = rep_cands.swap_remove(pi);
                            let Some(rep_after) = apply_root_lead(&rep_st, self.ctx, first_lead) else {
                                continue;
                            };
                            peer_probes += 1;
                            // Fast 2-state incompatibility pre-check before testing the full
                            // `active_reps_after` union: leverages native 2-state multi-pin
                            // Partition-TT (`try_build_native_cond_union`) and avoids burning
                            // k-state union nodes on families already incompatible with `clean_after`!
                            if active_reps_after.len() >= 2 {
                                let pair2 = compress_states_by_pins(
                                    &ra,
                                    self.ctx,
                                    &[clean_after, rep_after],
                                );
                                match can_make_union(
                                    &pair2,
                                    self.ctx,
                                    self.target,
                                    &mut self.solver,
                                    pair_b,
                                ) {
                                    Some(false) => {
                                        saw_false = true;
                                        failed_shapes.push(rep_sh);
                                        direct_false_reps.push(rep_st);
                                        continue;
                                    }
                                    None => {
                                        aborts_seen += 1;
                                        break;
                                    }
                                    Some(true) => {}
                                }
                            }
                            let mut trial = active_reps_after.clone();
                            trial.push(rep_after);
                            let pair = compress_states_by_pins(&ra, self.ctx, &trial);
                            match can_make_union(
                                &pair,
                                self.ctx,
                                self.target,
                                &mut self.solver,
                                pair_b,
                            ) {
                                Some(true) => {
                                    compat_reps.push((rep_st, ope, opw));
                                    active_reps_after.push(rep_after);
                                    fam_compat = true;
                                    break;
                                }
                                Some(false) => {
                                    saw_false = true;
                                    failed_shapes.push(rep_sh);
                                    if active_reps_after.len() == 1 {
                                        direct_false_reps.push(rep_st);
                                    }
                                }
                                None => {
                                    aborts_seen += 1;
                                    break;
                                }
                            }
                        }
                        // If this parent pin family conflicted with `clean_seed` (never compatible
                        // across diverse reps), add its conflicting anti-cell to `D_new`
                        // (`forbidden_d`) so this branch never re-absorbs the parent's conflicting
                        // commitment while keeping overlapping sub-cells compatible with `(pe, pw)`
                        // (e.g. `peer_st ∧ x∈W` when `clean_seed` pins `x∈W` and only `peer_st ∧ x∈E`
                        // conflicts!) completely open for the new branch to harvest.
                        let narrow_forb = |base_forb: State| -> State {
                            let (anti_pe, anti_pw) = if orig_npins == 2 {
                                (orig_pe, orig_pw)
                            } else {
                                (pe, pw)
                            };
                            if anti_pe != [0; 4] || anti_pw != [0; 4] {
                                let mut ape = ope;
                                let mut apw = opw;
                                for s in 0..4 {
                                    let free = !(ope[s] | opw[s]);
                                    ape[s] |= anti_pw[s] & free;
                                    apw[s] |= anti_pe[s] & free;
                                }
                                build_state_with_explicit_pins(
                                    &self.root,
                                    self.ctx,
                                    base_forb.valid_shapes,
                                    &ape,
                                    &apw,
                                )
                                .filter(|cand| {
                                    subtract_state_from_region(
                                        &self.root,
                                        self.ctx,
                                        cand,
                                        &clean_seed,
                                    )
                                    .iter()
                                    .any(|p| count_layouts(p, self.ctx) > 0)
                                })
                                .unwrap_or(base_forb)
                            } else {
                                base_forb
                            }
                        };
                        if conflict_parent.is_some() && !fam_compat && saw_false && (ope != pe || opw != pw) {
                            let base_forb = narrow_forb(peer_st);
                            let fw = count_layouts(&base_forb, self.ctx);
                            forbidden_d.push(base_forb);
                            forbidden_w = forbidden_w.saturating_add(fw);
                        } else if conflict_parent.is_some() && !direct_false_reps.is_empty() {
                            // Same-pin or partial within-family conflict: forbid only the exact
                            // shapes directly proven 2-state incompatible with `clean_seed`,
                            // leaving all compatible sibling shapes free while guaranteeing
                            // `D_child ⊋ D_parent` strictly (preventing empty-`D` upgrade loops).
                            for fr in direct_false_reps {
                                let forb_st = if ope == pe && opw == pw {
                                    fr
                                } else {
                                    narrow_forb(fr)
                                };
                                let fw = count_layouts(&forb_st, self.ctx);
                                forbidden_d.push(forb_st);
                                forbidden_w = forbidden_w.saturating_add(fw);
                            }
                        }
                    }
                    // Strict conflict-exclusion witness (`D_child ⊋ D_parent`): when sampled
                    // parent reps were all compatible with `clean_seed` (e.g. a within-family
                    // shape conflict), binary-search the parent's uncovered states in `O(log S)`
                    // probes to isolate a single shape incompatible with `active_reps_after`,
                    // preventing empty-`D` conflict children from cycling back into parent clones.
                    if let Some(p_idx) = conflict_parent.filter(|&p| {
                        p < self.lines.len() && forbidden_d.len() == init_forb_len && aborts_seen < 2
                    }) {
                        let mut rem_states: Vec<(u128, State)> = Vec::new();
                        for st in &self.lines[p_idx].combo.states {
                            let mut parts =
                                subtract_state_from_region(&self.root, self.ctx, st, &clean_seed);
                            for &(cr, _, _) in &compat_reps {
                                let mut nxt = Vec::new();
                                for p in parts {
                                    nxt.extend(subtract_state_from_region(
                                        &self.root, self.ctx, &p, &cr,
                                    ));
                                }
                                parts = nxt;
                                if parts.is_empty() {
                                    break;
                                }
                            }
                            for p in parts {
                                let pw_l = count_layouts(&p, self.ctx);
                                if pw_l > 0 {
                                    rem_states.push((pw_l, p));
                                }
                            }
                        }
                        rem_states.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                        let split_shapes_half = |st: &State| -> Option<(State, State)> {
                            let mut ones: Vec<usize> = st.valid_shapes.iter_ones().collect();
                            if ones.len() <= 1 {
                                return None;
                            }
                            let (ope, opw) =
                                explicit_pins_relative_to_root(st, &self.root, self.ctx);
                            // Group heavier shapes in `h1` and lighter fringe shapes in `h2` so a
                            // conflict against a fringe shape keeps all major shapes together in `h1`.
                            ones.sort_unstable_by_key(|&si| {
                                let mut single = ShapeSet::EMPTY;
                                single.set(si);
                                let w = build_state_with_explicit_pins(
                                    &self.root, self.ctx, single, &ope, &opw,
                                )
                                .map_or(0, |x| count_layouts(&x, self.ctx));
                                (std::cmp::Reverse(w), si)
                            });
                            let mid = ones.len() / 2;
                            let mut s1 = ShapeSet::EMPTY;
                            let mut s2 = ShapeSet::EMPTY;
                            for &si in &ones[..mid] {
                                s1.set(si);
                            }
                            for &si in &ones[mid..] {
                                s2.set(si);
                            }
                            Some((
                                build_state_with_explicit_pins(&self.root, self.ctx, s1, &ope, &opw)?,
                                build_state_with_explicit_pins(&self.root, self.ctx, s2, &ope, &opw)?,
                            ))
                        };
                        let extra_node_cap = pair_b.saturating_mul(4);
                        let mut extra_nodes = 0u64;
                        for (_, rem_st) in rem_states {
                            if aborts_seen >= 2 || extra_nodes >= extra_node_cap {
                                break;
                            }
                            let Some(rem_after) = apply_root_lead(&rem_st, self.ctx, first_lead)
                            else {
                                continue;
                            };
                            let mut trial = active_reps_after.clone();
                            trial.push(rem_after);
                            let pair = compress_states_by_pins(&ra, self.ctx, &trial);
                            let res = can_make_union(
                                &pair,
                                self.ctx,
                                self.target,
                                &mut self.solver,
                                pair_b,
                            );
                            extra_nodes = extra_nodes.saturating_add(self.solver.nodes());
                            match res {
                                Some(true) => {
                                    let (ope, opw) = explicit_pins_relative_to_root(
                                        &rem_st, &self.root, self.ctx,
                                    );
                                    compat_reps.push((rem_st, ope, opw));
                                    active_reps_after.push(rem_after);
                                }
                                None => aborts_seen += 1,
                                Some(false) => {
                                    // Invariant: `active_reps_after ∪ {cur}` is proven `Some(false)`.
                                    let mut cur = rem_st;
                                    let isolated = loop {
                                        let Some((h1, h2)) = split_shapes_half(&cur) else {
                                            break true;
                                        };
                                        if extra_nodes >= extra_node_cap {
                                            break false;
                                        }
                                        let Some(h1_after) =
                                            apply_root_lead(&h1, self.ctx, first_lead)
                                        else {
                                            break false;
                                        };
                                        let mut t1 = active_reps_after.clone();
                                        t1.push(h1_after);
                                        let p1 = compress_states_by_pins(&ra, self.ctx, &t1);
                                        let r1 = can_make_union(
                                            &p1,
                                            self.ctx,
                                            self.target,
                                            &mut self.solver,
                                            pair_b,
                                        );
                                        extra_nodes =
                                            extra_nodes.saturating_add(self.solver.nodes());
                                        match r1 {
                                            Some(false) => cur = h1,
                                            None => break false,
                                            Some(true) => {
                                                let Some(h2_after) =
                                                    apply_root_lead(&h2, self.ctx, first_lead)
                                                else {
                                                    break false;
                                                };
                                                let mut t2 = active_reps_after.clone();
                                                t2.push(h2_after);
                                                let p2 =
                                                    compress_states_by_pins(&ra, self.ctx, &t2);
                                                let r2 = can_make_union(
                                                    &p2,
                                                    self.ctx,
                                                    self.target,
                                                    &mut self.solver,
                                                    pair_b,
                                                );
                                                extra_nodes = extra_nodes
                                                    .saturating_add(self.solver.nodes());
                                                match r2 {
                                                    Some(false) => cur = h2,
                                                    Some(true) => {
                                                        // 3-way conflict across `h1` and `h2`:
                                                        // keep the heavier compatible half and
                                                        // isolate the conflict in the lighter half
                                                        // (never discard a major break to keep a
                                                        // lower-index fringe shape).
                                                        let (keep, keep_a, drop_h) =
                                                            if count_layouts(&h2, self.ctx)
                                                                > count_layouts(&h1, self.ctx)
                                                            {
                                                                (h2, h2_after, h1)
                                                            } else {
                                                                (h1, h1_after, h2)
                                                            };
                                                        let (ope, opw) =
                                                            explicit_pins_relative_to_root(
                                                                &keep, &self.root, self.ctx,
                                                            );
                                                        compat_reps.push((keep, ope, opw));
                                                        active_reps_after.push(keep_a);
                                                        cur = drop_h;
                                                    }
                                                    None => break false,
                                                }
                                            }
                                        }
                                    };
                                    if isolated {
                                        // Sub-shape anti-pin refinement: when `cur` is a single
                                        // shape and a card pinned (explicitly or by shape) in
                                        // `clean_seed` is still floating in `cur` (e.g. a show-out
                                        // finesse `E:♥K` where `cur` is an unpinned `1-1` shape
                                        // `{E:♥K, W:♥K}`), test pinning that card to the opposite
                                        // defender — if `active_reps_after ∪ {opp}` is already
                                        // `Some(false)`, forbid only `opp` so the compatible
                                        // `same` sub-cell stays free for the new branch to harvest.
                                        let (cpe, cpw) = explicit_pins_relative_to_root(
                                            &cur, &self.root, self.ctx,
                                        );
                                        'pin_narrow: for s in 0..4 {
                                            if extra_nodes >= extra_node_cap {
                                                break;
                                            }
                                            let fl_top = cur.run_top_mask(s, cur.floating[s]);
                                            let mut m = fl_top
                                                & (clean_seed.pinned_e[s] | clean_seed.pinned_w[s]);
                                            while m != 0 {
                                                let bit = 1u16 << (15 - m.leading_zeros() as u8);
                                                m ^= bit;
                                                let (mut npe, mut npw) = (cpe, cpw);
                                                if (clean_seed.pinned_e[s] & bit) != 0 {
                                                    npw[s] |= bit;
                                                } else {
                                                    npe[s] |= bit;
                                                }
                                                let Some(opp_st) = build_state_with_explicit_pins(
                                                    &self.root,
                                                    self.ctx,
                                                    cur.valid_shapes,
                                                    &npe,
                                                    &npw,
                                                ) else {
                                                    continue;
                                                };
                                                if count_layouts(&opp_st, self.ctx) == 0 {
                                                    continue;
                                                }
                                                let Some(opp_after) =
                                                    apply_root_lead(&opp_st, self.ctx, first_lead)
                                                else {
                                                    continue;
                                                };
                                                let mut to = active_reps_after.clone();
                                                to.push(opp_after);
                                                let po = compress_states_by_pins(&ra, self.ctx, &to);
                                                let ro = can_make_union(
                                                    &po,
                                                    self.ctx,
                                                    self.target,
                                                    &mut self.solver,
                                                    pair_b,
                                                );
                                                extra_nodes = extra_nodes
                                                    .saturating_add(self.solver.nodes());
                                                if ro == Some(false) {
                                                    cur = opp_st;
                                                    break 'pin_narrow;
                                                }
                                            }
                                        }
                                        forbidden_d.push(cur);
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // On a fresh unforbidden `<= 1`-pin root line with no cross-family `compat_reps`, attempt
        // a fast joint 4-shape heavy-core synthesis (`clean_seed` + up to 3 heaviest DD-clean live
        // sibling shapes) before constructing `combo`: replaces single-shape tactical shortcuts
        // with a strategy valid across mainstream suit breaks in one PartitionTT pass (e.g. a
        // safety play covering both `3-2` and `4-1` breaks immediately on spawn), rolling back
        // cleanly with zero hint pollution if any top shape conflicts or exceeds budget.
        let mut init_seed = clean_seed;
        let init_npins = count_pins(&pe, &pw);
        if conflict_parent.is_none()
            && init_npins == 0
            && compat_reps.is_empty()
            && count_layouts(&clean_seed, self.ctx) > 1
        {
            let core4_b = self.cfg.initial_leaf_budget.max(350_000);
            let first_c4_b = (core4_b / 4).max(80_000);
            let live_sh = self.root.valid_shapes.and_not(self.dead_shapes);
            let mut heavy_sibs: Vec<(u128, usize, State)> = Vec::new();
            for si in live_sh.iter_ones() {
                if clean_seed.valid_shapes.contains(si) {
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
                    heavy_sibs.push((sw, si, sp));
                }
            }
            heavy_sibs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            // Doubling multi-shape core synthesis (`4 -> 8 -> 16 -> 32 -> ...`): begins with a
            // 4-shape seed and keeps doubling across all DD-clean shapes whenever the previous
            // joint solve finished in `<= core4_b / 8` nodes (~10ms), certifying 32-128+ shapes
            // (including `4-1` safety plays) in one PartitionTT pass with zero latency on hard deals.
            let mut core_sh = clean_seed.valid_shapes;
            let mut sib_cursor = 0usize;
            let mut target_extra = 3usize;
            let mut clean_extra = 0usize;
            let mut prev_used = 0u64;
            let mut added: Vec<usize> = Vec::new();
            let (root_snap, ctx, target) = (self.root, self.ctx, self.target);
            let try_cert = |shapes: ShapeSet, cap: u64, solver: &mut Solver| -> (Option<State>, u64) {
                let Some(cst) =
                    build_state_with_explicit_pins(&root_snap, ctx, shapes, &pe, &pw)
                else {
                    return (None, 0);
                };
                let Some(ca) = apply_root_lead(&cst, ctx, first_lead) else {
                    return (None, 0);
                };
                let tx = solver.begin_hint_tx();
                solver.reset_search_limits(Some(cap));
                let (ok, _) = solver.can_make(&ca, ctx, target);
                let used = solver.nodes();
                let won = ok && !solver.aborted();
                solver.finish_hint_tx(tx, won);
                (won.then_some(cst), used)
            };
            loop {
                let prev_extra = clean_extra;
                let probe_limit = if prev_extra == 0 {
                    10usize
                } else {
                    target_extra.saturating_mul(3)
                };
                let mut batch_sh = core_sh;
                added.clear();
                let mut probes = 0usize;
                while clean_extra < target_extra
                    && sib_cursor < heavy_sibs.len()
                    && probes < probe_limit
                {
                    let (_, si, sp) = heavy_sibs[sib_cursor];
                    sib_cursor += 1;
                    probes += 1;
                    let n_fl: u32 = sp.floating.iter().map(|m| m.count_ones()).sum();
                    let (dd_loss, _, dd_ab) = phase_a_dd_loss(
                        &mut self.dd_concrete,
                        &sp,
                        self.ctx,
                        self.target,
                        n_fl,
                        core4_b / 8,
                        true,
                    );
                    if let Some(lw) = dd_loss {
                        self.record_dd_loss_witness(first_lead, si, lw);
                        continue;
                    }
                    if !dd_ab {
                        batch_sh.set(si);
                        added.push(si);
                        clean_extra += 1;
                    }
                }
                if added.is_empty() {
                    break;
                }
                let step_c4_b = if prev_extra == 0 { first_c4_b } else { core4_b };
                let (won_st, mut c4_used) = try_cert(batch_sh, step_c4_b, &mut self.solver);
                if let Some(core_st) = won_st {
                    core_sh = batch_sh;
                    init_seed = core_st;
                } else if prev_extra >= 7
                    && added.len() >= 2
                    && prev_used.saturating_mul(8) <= core4_b
                {
                    // Isolate an outlier break (e.g. a single unmakeable `5-0` split inside a
                    // 16-shape batch of compatible `4-1` breaks) by testing each half once.
                    let mid = added.len() / 2;
                    let mut any_half = false;
                    c4_used = 0;
                    for half in [&added[..mid], &added[mid..]] {
                        let mut h_sh = core_sh;
                        for &si in half {
                            h_sh.set(si);
                        }
                        let (hst, hu) = try_cert(h_sh, core4_b / 2, &mut self.solver);
                        if let Some(core_st) = hst {
                            core_sh = h_sh;
                            init_seed = core_st;
                            c4_used = c4_used.max(hu);
                            any_half = true;
                        }
                    }
                    if !any_half {
                        break;
                    }
                } else {
                    break;
                }
                prev_used = c4_used;
                if sib_cursor >= heavy_sibs.len() || c4_used.saturating_mul(4) > core4_b {
                    break;
                }
                target_extra = target_extra.saturating_mul(2).saturating_add(1);
            }
        }

        let mut combo = SingleDummyCombination {
            layouts: 0,
            prob_pct: 0.0,
            leads,
            states: Vec::new(),
            clauses: Vec::new(),
        };
        insert_merged_state_into_combo(
            &self.root,
            self.ctx,
            self.total_layouts,
            &mut combo,
            init_seed,
        );
        for &(rep_st, _, _) in &compat_reps {
            for piece in subtract_combo_from_state(&self.root, self.ctx, &rep_st, &combo) {
                if count_layouts(&piece, self.ctx) > 0 {
                    insert_merged_state_into_combo(
                        &self.root,
                        self.ctx,
                        self.total_layouts,
                        &mut combo,
                        piece,
                    );
                }
            }
        }
        if combo.layouts == 0 {
            return;
        }
        // Keep `forbidden_d` strictly disjoint from `combo` (`C ∩ D = ∅`), preserving each
        // inherited entry's pointwise-refinement flag across sub-pieces.
        let mut clean_forbidden: Vec<State> = Vec::new();
        let mut forb_refined: Vec<bool> = Vec::new();
        for (fi, f) in forbidden_d.into_iter().enumerate() {
            let is_ref = conflict_parent
                .filter(|&p| p < self.lines.len())
                .and_then(|p| self.lines[p].forb_refined.get(fi).copied())
                .unwrap_or(false);
            for piece in subtract_combo_from_state(&self.root, self.ctx, &f, &combo) {
                if count_layouts(&piece, self.ctx) > 0 {
                    clean_forbidden.push(piece);
                    forb_refined.push(is_ref);
                }
            }
        }
        // Suppress any conflict branch whose `(clean_seed, clean_forbidden)` is already subsumed
        // by an existing same-lead branch `l` (`clean_seed ⊆ C_l` and `D_l ⊆ clean_forbidden`),
        // guaranteeing strict progress and finite termination.
        if self.lines.iter().any(|l| {
            l.root_lead == first_lead
                && uncovered_weight_vs_combo(&self.root, self.ctx, &clean_seed, &l.combo) == 0
                    && l.forbidden.iter().all(|lf| {
                        let mut rem_f = vec![*lf];
                        for cf in &clean_forbidden {
                            let mut nxt = Vec::new();
                            for p in rem_f {
                                nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, cf));
                            }
                            rem_f = nxt;
                            if rem_f.is_empty() {
                                break;
                            }
                        }
                        rem_f.iter().all(|p| count_layouts(p, self.ctx) == 0)
                    })
            })
        {
            return;
        }
        let id = self.next_line_id;
        self.next_line_id += 1;
        let mut combo = combo;
        if combo.leads.is_empty() && first_lead.is_none() {
            combo.leads = extract_line_leads(&self.root, self.ctx, self.target, &mut self.solver, 8);
        }
        let mut line = CandidateLine {
            id,
            root_lead: first_lead,
            combo,
            forbidden: clean_forbidden,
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
            forb_refined,
            core_synth_fail_budget: 0,
        };
        // Initialize exact per-shape disjoint partition of `U = root \ (C ∪ D)` (excluding known
        // `dead_shapes`) so residual steps operate on clean single-shape regions immediately!
        let has_same_lead_peer = self.lines.iter().any(|l| l.root_lead == first_lead);
        for sidx in self.root.valid_shapes.iter_ones() {
            if self.dead_shapes.contains(sidx) {
                continue;
            }
            let mut sh_st = self.root;
            sh_st.valid_shapes = ShapeSet::EMPTY;
            sh_st.valid_shapes.set(sidx);
            sh_st.propagate_forced_pins(self.ctx);
            let mut rem_pieces = subtract_combo_from_state(&self.root, self.ctx, &sh_st, &line.combo);
            for f in &line.forbidden {
                let mut next = Vec::new();
                for p in rem_pieces {
                    next.extend(subtract_state_from_region(&self.root, self.ctx, &p, f));
                }
                rem_pieces = next;
                if rem_pieces.is_empty() {
                    break;
                }
            }
            for rem in rem_pieces {
                let w = count_layouts(&rem, self.ctx);
                if w > 0 {
                    let covered_by_peer = has_same_lead_peer
                        && self.lines.iter().any(|l| {
                            l.root_lead == first_lead
                                && uncovered_weight_vs_combo(&self.root, self.ctx, &rem, &l.combo) == 0
                        });
                    let init_tier = if has_same_lead_peer && !covered_by_peer { 2 } else { 1 };
                    line.push_item(init_tier, w, self.cfg.initial_leaf_budget.max(300_000), rem);
                }
            }
        }
        let idx = self.lines.len();
        self.lines.push(line);
        self.solver.drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
        let seed_npins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
        let sweep_b = if conflict_parent.is_some() {
            self.cfg.initial_leaf_budget.max(600_000)
        } else {
            self.cfg.initial_leaf_budget.max(350_000)
        };
        let warm_seed_sweep = seed_npins <= 4;
        // For a 1-pin conflict challenger without substantial cross-family `compat_reps` (e.g. a
        // primary honor-finesse plan branching off an unpinned drop parent), synthesize across all
        // DD-live non-forbidden shapes jointly in one native `State` first: prevents single-shape
        // side-suit shortcuts and certifies dozens of shapes in one PartitionTT pass (~0.5s vs 8s).
        let mut chunked_spawn_ok = false;
        let seed_w = count_layouts(&clean_seed, self.ctx);
        let low_cov_2pin =
            seed_npins == 2 && self.best_layouts().saturating_mul(16) < self.total_layouts;
        if conflict_parent.is_some()
            && (seed_npins == 1 || low_cov_2pin)
            && seed_w > 1
            && seed_w.saturating_mul(256) >= self.total_layouts
            && self.lines[idx].lb() <= seed_w.saturating_mul(4)
        {
            {
                let saved_overlay = std::mem::take(&mut self.lines[idx].hint_overlay);
                self.solver.clear_hint_tt();
                let sp_tx = self.solver.begin_hint_tx();
                let cur_lb = self.lines[idx].lb();
                if self.try_same_family_chunked_core_upgrade(
                    idx,
                    first_lead,
                    pe,
                    pw,
                    clean_seed.valid_shapes,
                    &clean_seed,
                    0,
                    sweep_b,
                    cur_lb,
                    false,
                    sp_tx,
                ) {
                    self.lines[idx].swept_pins.insert((pe, pw), sweep_b);
                    compat_reps.retain(|&(_, ope, opw)| {
                        self.lines[idx].combo.states.iter().any(|s| {
                            explicit_pins_relative_to_root(s, &self.root, self.ctx) == (ope, opw)
                        })
                    });
                    if seed_npins == 1 {
                        self.enqueue_1pin_refinements_after_chunked_spawn(
                            idx, first_lead, pe, pw, sweep_b,
                        );
                        self.enqueue_1pin_complement_fallbacks(
                            idx, first_lead, pe, pw, sweep_b,
                        );
                    } else if seed_npins == 2 {
                        self.enqueue_2pin_completion_and_pivots(
                            idx, first_lead, pe, pw, sweep_b, true,
                        );
                    }
                    chunked_spawn_ok = true;
                } else {
                    self.solver.finish_hint_tx(sp_tx, false);
                    self.lines[idx].hint_overlay = saved_overlay;
                    self.solver
                        .apply_hint_overlay(&self.lines[idx].hint_overlay);
                }
            }
        }
        if !chunked_spawn_ok {
            self.sweep_pin_with_hints(
                idx,
                pe,
                pw,
                sweep_b,
                warm_seed_sweep,
                false,
                warm_seed_sweep,
            );
            // Primary 1-pin (or low-coverage 2-pin) single-shape shortcut escape: if a newly
            // spawned line remained trapped on `<= 2` shapes after its initial sweep (e.g. its
            // seed shape took a side-suit shortcut that fails on every other break while the pin
            // itself wins across dozens of shapes), synthesize the multi-shape core jointly.
            let esc_2pin =
                seed_npins == 2 && self.best_layouts().saturating_mul(16) < self.total_layouts;
            let core_shapes: u32 = self.lines[idx]
                .combo
                .states
                .iter()
                .filter(|s| {
                    explicit_pins_relative_to_root(s, &self.root, self.ctx) == (pe, pw)
                })
                .map(|s| s.valid_shapes.count_ones())
                .sum();
            let cur_lb = self.lines[idx].lb();
            let low_cov_core = cur_lb.saturating_mul(8) < self.total_layouts;
            let max_esc_shapes = if low_cov_core { 3 } else { 2 };
            let max_esc_mult = if low_cov_core { 3 } else { 2 };
            if conflict_parent.is_none()
                && (seed_npins == 1 || esc_2pin)
                && seed_w > 1
                && seed_w.saturating_mul(256) >= self.total_layouts
                && !self.lines[idx].has_vc_unmergeable
                && core_shapes <= max_esc_shapes
                && cur_lb <= seed_w.saturating_mul(max_esc_mult)
            {
                let esc_b = sweep_b.max(500_000);
                let saved_overlay = std::mem::take(&mut self.lines[idx].hint_overlay);
                self.solver.clear_hint_tt();
                let sp_tx = self.solver.begin_hint_tx();
                let cur_lb = self.lines[idx].lb();
                if self.try_same_family_chunked_core_upgrade(
                    idx,
                    first_lead,
                    pe,
                    pw,
                    clean_seed.valid_shapes,
                    &clean_seed,
                    0,
                    esc_b,
                    cur_lb,
                    false,
                    sp_tx,
                ) {
                    self.lines[idx].swept_pins.insert((pe, pw), esc_b);
                    if seed_npins == 1 {
                        self.enqueue_1pin_refinements_after_chunked_spawn(
                            idx, first_lead, pe, pw, esc_b,
                        );
                    } else if seed_npins == 2 {
                        self.enqueue_2pin_completion_and_pivots(
                            idx, first_lead, pe, pw, esc_b, true,
                        );
                    }
                } else {
                    self.solver.finish_hint_tx(sp_tx, false);
                    self.lines[idx].hint_overlay = saved_overlay;
                    self.solver
                        .apply_hint_overlay(&self.lines[idx].hint_overlay);
                }
            }
        }
        // On a 2-pin conflict branch `a ∧ b` whose parent was narrowed via its anti-cell `¬a ∧ ¬b`,
        // sweep each 1-pin relaxation `a` and `b` directly (warming iff `a ∧ b` already covers a
        // substantial `>= 1/5` share of its parent's LB; otherwise zero-cost hint-only harvest):
        // captures full disjunctive `a ∨ b` coverage across the unlocked shapes at spawn time!
        if let Some(p_idx) = conflict_parent {
            if orig_npins == 2 {
                let warm_relax = self.lines[idx].lb().saturating_mul(5)
                    >= self.lines[p_idx].lb().max(1);
                for s in 0..4 {
                    for is_e in [true, false] {
                        let mut m = if is_e { orig_pe[s] } else { orig_pw[s] };
                        while m != 0 {
                            let bit = 1u16 << (m.trailing_zeros() as u8);
                            m ^= bit;
                            let mut rpe = [0u16; 4];
                            let mut rpw = [0u16; 4];
                            if is_e {
                                rpe[s] = bit;
                            } else {
                                rpw[s] = bit;
                            }
                            if !self.lines[idx].swept_pins.contains_key(&(rpe, rpw)) {
                                self.sweep_pin_with_hints(
                                    idx,
                                    rpe,
                                    rpw,
                                    sweep_b,
                                    false,
                                    false,
                                    warm_relax,
                                );
                            }
                        }
                    }
                }
                if warm_relax
                    && seed_npins == 1
                    && !self.lines[idx].swept_pins.contains_key(&(orig_pe, orig_pw))
                {
                    self.sweep_pin_with_hints(
                        idx, orig_pe, orig_pw, sweep_b, false, false, true,
                    );
                }
            }
        }
        if !compat_reps.is_empty() {
            // Warm the top 2 heaviest inherited `<= 1`-pin families immediately; harvest all
            // remaining inherited `<= 2`-pin families via fast hint-only sweep (avoiding O(k^2)
            // recursive 2-pin warm cascades during spawn — they escalate anytime via re-sweep
            // and same-lead peer fusion!).
            let mut warmed_compat = 0usize;
            for (_, ope, opw) in compat_reps {
                let cn: u32 = ope.iter().chain(opw.iter()).map(|m| m.count_ones()).sum();
                if cn <= 2 {
                    // Conflict branches seeded by an unpinned or 1-pin core continuation (e.g. a
                    // 4-1 trump safety play or 1-pin finesse competing against an unpinned drop)
                    // also warm the single heaviest compatible `<= 1`-pin parent family so they
                    // inherit all shared layouts immediately instead of stalling behind Line 0.
                    let warm_cap = if conflict_parent.is_none() {
                        2
                    } else if seed_npins <= 1 {
                        1
                    } else {
                        0
                    };
                    let do_warm = cn <= 1 && warmed_compat < warm_cap;
                    if do_warm {
                        warmed_compat += 1;
                    }
                    self.sweep_pin_with_hints(idx, ope, opw, sweep_b, do_warm, false, do_warm);
                }
            }
        } else if (pe != [0; 4] || pw != [0; 4]) && count_layouts(&clean_seed, self.ctx) > 1 {
            // Harvest hint-compatible unpinned shapes at spawn (~10ms); full unpinned joint
            // warming runs on the incumbent via `try_resweep_line_active_pin`.
            self.sweep_pin_with_hints(idx, [0; 4], [0; 4], sweep_b, false, false, false);
        }
        // E<->W defender symmetry: warm `(pw, pe)` synchronously on low-coverage two-way guesses
        // (`< 1/6` of layouts, e.g. a two-way jack/queen locate); on high-coverage one-way
        // finesses, defer warm mirror probing to `try_resweep_line_active_pin` after primary leads
        // and fallback 1-pins (hint-only harvest already ran when `(pe, pw)` merged).
        if seed_npins == 1
            && conflict_parent.is_none()
            && count_layouts(&clean_seed, self.ctx) > 1
            && self.lines[idx].lb().saturating_mul(6) < self.total_layouts
            && !self.lines[idx].swept_pins.contains_key(&(pw, pe))
        {
            self.sweep_pin_with_hints(idx, pw, pe, sweep_b, false, false, true);
        }
        if conflict_parent.is_none() && count_layouts(&clean_seed, self.ctx) > 1 {
            let mut peer_pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
            for (j, other) in self.lines.iter().enumerate() {
                if j == idx {
                    continue;
                }
                for st in &other.combo.states {
                    if count_layouts(st, self.ctx).saturating_mul(64) < self.total_layouts {
                        continue;
                    }
                    let (ope, opw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                    let np: u32 = ope.iter().chain(opw.iter()).map(|m| m.count_ones()).sum();
                    if np == 1
                        && (ope != pe || opw != pw)
                        && !self.lines[idx].swept_pins.contains_key(&(ope, opw))
                        && !peer_pins.contains(&(ope, opw))
                    {
                        peer_pins.push((ope, opw));
                    }
                }
            }
            for (ope, opw) in peer_pins {
                self.sweep_pin_with_hints(idx, ope, opw, sweep_b, false, false, false);
            }
        }
        // Exact lazy forbidden-set refinement before same-lead B&B: coarse anti-cells in
        // `forbidden` (`forb_refined[fi] == false`, `|f| > 1`) were only proven *existentially*
        // incompatible with a seed, not *pointwise* incompatible. If the coarse exclusion already
        // dropped `ub()` to or below `cur_same_lead_lb`, split with existential `V_C` so only
        // pointwise-conflicting sub-cells stay forbidden while compatible sub-cells merge or
        // return to `pending_live`.
        if self.lines[idx].ub() <= cur_same_lead_lb
            && self.lines[idx]
                .forbidden
                .iter()
                .enumerate()
                .any(|(fi, f)| {
                    !self.lines[idx].forb_refined.get(fi).copied().unwrap_or(false)
                        && count_layouts(f, self.ctx) > 1
                })
        {
            self.refine_overbroad_forbidden(idx, cur_same_lead_lb, sweep_b, false);
        }
    }

    fn refine_overbroad_forbidden(
        &mut self,
        idx: usize,
        cur_same_lead_lb: u128,
        sweep_b: u64,
        reassign_id_if_raised: bool,
    ) {
        let first_lead = self.lines[idx].root_lead;
        let pre_ub = self.lines[idx].ub();
        let Some(root_after) = apply_root_lead(&self.root, self.ctx, first_lead) else {
            return;
        };
        let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
        // Keep all already-refined entries `R(L)` verbatim (never shrinking `|R(L)|`), and
        // partition all coarse entries `U_f(L)` into disjoint sub-regions outside `combo ∪ R(L)`.
        // Requiring at least one new entry into `R(L')` strictly increases `(|R|, |R ∪ U_f|)` in
        // lexicographic order, guaranteeing finite termination.
        let old_forb = std::mem::take(&mut self.lines[idx].forbidden);
        let old_ref = std::mem::take(&mut self.lines[idx].forb_refined);
        let mut raw_coarse: Vec<State> = Vec::new();
        for (fi, f) in old_forb.into_iter().enumerate() {
            let is_ref = old_ref.get(fi).copied().unwrap_or(false);
            if is_ref || count_layouts(&f, self.ctx) <= 1 {
                self.lines[idx].forbidden.push(f);
                self.lines[idx].forb_refined.push(true);
            } else {
                raw_coarse.push(f);
            }
        }
        let mut work: Vec<(u128, State)> = Vec::new();
        for mut f in raw_coarse {
            f.valid_shapes = f.valid_shapes.and(live_shapes);
            if f.valid_shapes.is_empty() {
                continue;
            }
            f.propagate_forced_pins(self.ctx);
            let mut pieces =
                subtract_combo_from_state(&self.root, self.ctx, &f, &self.lines[idx].combo);
            for pf in &self.lines[idx].forbidden {
                let mut nxt = Vec::new();
                for p in pieces {
                    nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, pf));
                }
                pieces = nxt;
                if pieces.is_empty() {
                    break;
                }
            }
            for &(_, ref prev) in &work {
                let mut nxt = Vec::new();
                for p in pieces {
                    nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, prev));
                }
                pieces = nxt;
                if pieces.is_empty() {
                    break;
                }
            }
            for p in pieces {
                let w = count_layouts(&p, self.ctx);
                if w > 0 {
                    work.push((w, p));
                }
            }
        }
        let build_c_comp = |states: &[State], ctx: &RootContext| -> Vec<State> {
            let ca: Vec<State> = states
                .iter()
                .filter_map(|s| apply_root_lead(s, ctx, first_lead))
                .collect();
            compress_states_by_pins(&root_after, ctx, &ca)
        };
        self.solver.apply_hint_overlay(&self.lines[idx].hint_overlay);
        self.solver.clear_hint_write_log();
        let orig_c_comp = build_c_comp(&self.lines[idx].combo.states, self.ctx);
        let mut c_comp = orig_c_comp.clone();
        let vc_b = (sweep_b / 2).max(150_000);
        let max_splits = 32usize.saturating_add(sat_usize(self.step_count / 8));
        let mut splits = 0usize;
        let mut kept_forb: Vec<(State, bool)> = Vec::new();
        let mut released: Vec<(u128, State)> = Vec::new();
        while !work.is_empty() {
            let mut bi = 0usize;
            for i in 1..work.len() {
                if work[i].0 > work[bi].0 {
                    bi = i;
                }
            }
            let (w, f_st) = work.swap_remove(bi);
            let Some(f_after) = apply_root_lead(&f_st, self.ctx, first_lead) else {
                kept_forb.push((f_st, true));
                continue;
            };
            let (ce, ab, _) = can_ever_make_fast_with_vc(
                &f_after,
                &orig_c_comp,
                self.ctx,
                self.target,
                vc_b,
                &mut self.solver,
                &mut self.dd_concrete,
                &mut self.dead_tt,
                &mut self.lines[idx].vc_pruned_moves,
            );
            if !ab && !ce {
                kept_forb.push((f_st, true));
                continue;
            }
            // Maintain `|R(L')| > |R(L)|` (`!kept_forb.is_empty()`) unless merging `f_st` itself
            // already beats `cur_same_lead_lb` (strict global same-lead LB increase).
            let can_merge = !kept_forb.is_empty()
                || !work.is_empty()
                || self.lines[idx].lb().saturating_add(w) > cur_same_lead_lb;
            if splits < max_splits {
                let ures = if can_merge || w == 1 {
                    let mut trial = Vec::with_capacity(c_comp.len() + 1);
                    trial.extend_from_slice(&c_comp);
                    trial.push(f_after);
                    let trial = compress_states_by_pins(&root_after, self.ctx, &trial);
                    let tx = self.solver.begin_hint_tx();
                    let r = can_make_union(&trial, self.ctx, self.target, &mut self.solver, vc_b);
                    let accept = r == Some(true) && can_merge;
                    self.solver.finish_hint_tx(tx, accept);
                    if accept {
                        insert_merged_state_into_combo(
                            &self.root,
                            self.ctx,
                            self.total_layouts,
                            &mut self.lines[idx].combo,
                            f_st,
                        );
                        self.solver
                            .drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
                        c_comp = build_c_comp(&self.lines[idx].combo.states, self.ctx);
                        continue;
                    }
                    r
                } else {
                    None
                };
                if ures == Some(false) && w == 1 {
                    let mut ot = Vec::with_capacity(orig_c_comp.len() + 1);
                    ot.extend_from_slice(&orig_c_comp);
                    ot.push(f_after);
                    let ot = compress_states_by_pins(&root_after, self.ctx, &ot);
                    let otx = self.solver.begin_hint_tx();
                    let or = can_make_union(&ot, self.ctx, self.target, &mut self.solver, vc_b);
                    self.solver.finish_hint_tx(otx, false);
                    if or == Some(false) || (kept_forb.is_empty() && work.is_empty()) {
                        kept_forb.push((f_st, true));
                    } else {
                        released.push((w, f_st));
                    }
                    continue;
                }
                if w > 1 {
                    if let Some((_, l, r)) = split_dd_region_guided(&f_st, self.ctx, None) {
                        let wl = count_layouts(&l, self.ctx);
                        let wr = count_layouts(&r, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            splits += 1;
                            work.push((wl, l));
                            work.push((wr, r));
                            continue;
                        }
                    }
                }
            }
            if !kept_forb.is_empty() {
                released.push((w, f_st));
            } else {
                kept_forb.push((f_st, w <= 1));
            }
        }
        let strictly_grew = kept_forb.iter().any(|&(_, rf)| rf);
        for (st, rflag) in kept_forb {
            self.lines[idx].forbidden.push(st);
            self.lines[idx].forb_refined.push(rflag);
        }
        if strictly_grew {
            // Re-subtract any still-pending live regions before re-queueing `released` (which is
            // already pairwise-disjoint and disjoint from `combo ∪ forbidden ∪ dead_shapes`).
            let init_b = self.cfg.initial_leaf_budget.max(300_000);
            for (w, rel) in released {
                let mut pieces = vec![rel];
                for it in &self.lines[idx].pending_live {
                    let mut nxt = Vec::new();
                    for p in pieces {
                        nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, &it.state));
                    }
                    pieces = nxt;
                    if pieces.is_empty() {
                        break;
                    }
                }
                for it in &self.lines[idx].pending_dead {
                    let mut nxt = Vec::new();
                    for p in pieces {
                        nxt.extend(subtract_state_from_region(&self.root, self.ctx, &p, &it.state));
                    }
                    pieces = nxt;
                    if pieces.is_empty() {
                        break;
                    }
                }
                if pieces.len() == 1 && count_layouts(&pieces[0], self.ctx) == w {
                    self.lines[idx].push_item(1, w, init_b, pieces.pop().unwrap());
                } else {
                    for p in pieces {
                        let pw = count_layouts(&p, self.ctx);
                        if pw > 0 {
                            self.lines[idx].push_item(1, pw, init_b, p);
                        }
                    }
                }
            }
        }
        if reassign_id_if_raised && self.lines[idx].ub() > pre_ub {
            self.lines[idx].id = self.next_line_id;
            self.next_line_id += 1;
        }
    }

    /// Greedily removes any unnecessary explicit pins from a proven-winnable `seed_st` so newly
    /// spawned lines start as general as possible (e.g. stripping an irrelevant `♠Q` pin from
    /// `♠Q in East ∧ ♣Q in West` to yield pure `♣Q in West`).
    pub(super) fn unpin_seed(&mut self, mut st: State, first_lead: Option<Card>, budget: u64) -> State {
        let (mut pe, mut pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
        if pe == [0; 4] && pw == [0; 4] {
            return st;
        }
        let orig_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
        let allow_deep_esc = self.lines.is_empty() && orig_pins >= 3;
        let mut esc_left = 4u8;

        // Multi-pin suit relaxation for heavily pinned (`>= 3`-pin) suits: when a causal drill-down
        // pins all East and West cards in a suit (`floating[s] == 0`), dropping any single card is
        // a no-op because `propagate_forced_pins` immediately re-pins it from the fixed suit count!
        // Try unpinning the whole suit first, then keeping only its top 1 (or top 2) pinned honors,
        // and finally unlocking `floating[s] == 0` by dropping the lowest `(East, West)` pair together
        // so the 1-card pass below can peel every remaining non-essential pin.
        // Returns `(succeeded, symbolic_nodes_spent)`: exact concrete DD witness failures return
        // `(false, 0)` so only genuine symbolic `can_make` probes charge the relaxation budget.
        let mut try_multi_relax =
            |this: &mut Self, st_cur: &mut State, pe2: [u16; 4], pw2: [u16; 4]| -> (bool, u64) {
                let Some(cand) = build_state_with_explicit_pins(
                    &this.root,
                    this.ctx,
                    st_cur.valid_shapes,
                    &pe2,
                    &pw2,
                ) else {
                    return (false, 0);
                };
                if cand.floating == st_cur.floating {
                    return (false, 0);
                }
                let probe = match first_lead {
                    Some(c0) => match cand.apply_move(this.ctx, c0) {
                        Some(ca) => ca,
                        None => return (false, 0),
                    },
                    None => cand,
                };
                let shared = SharedState::from_state(&probe, this.ctx);
                let base_ws = extract_up_to_two_witnesses(&probe, this.ctx);
                for (ew, ww) in base_ws
                    .iter()
                    .copied()
                    .chain(high_to_east_witness(&probe, this.ctx))
                    .chain(this.extract_covering_witnesses(&probe))
                {
                    this.dd_concrete.reset_search_limits(Some(50_000));
                    let (wok, _) = this
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), this.target);
                    if !this.dd_concrete.aborted() && !wok {
                        return (false, 0);
                    }
                }
                this.solver.reset_search_limits(Some(budget));
                let (mut ok, _) = this.solver.can_make(&probe, this.ctx, this.target);
                let mut used = this.solver.nodes();
                let mut aborted = this.solver.aborted();
                if aborted && allow_deep_esc && esc_left > 0 {
                    let cand_np: u32 = pe2.iter().chain(pw2.iter()).map(|m| m.count_ones()).sum();
                    if cand_np <= 8 {
                        esc_left -= 1;
                        let esc_b = budget.saturating_mul(3).max(1_000_000);
                        this.solver.reset_search_limits(Some(esc_b));
                        ok = this.solver.can_make(&probe, this.ctx, this.target).0;
                        used = used.saturating_add(this.solver.nodes());
                        aborted = this.solver.aborted();
                    }
                }
                if !aborted && ok {
                    *st_cur = cand;
                    (true, used)
                } else {
                    (false, used)
                }
            };

        // Top-down small-subset relaxation for multi-pin drill-down seeds (`orig_pins >= 3`):
        // tests DD-consistent 0-pin, 1-pin, and 2-pin subsets over ALL contiguous-run-top explicit
        // pins ordered strictly by relative suit depth (`higher_live_count`, completely invariant
        // under order-preserving card-rank relabeling — no special treatment of honors) within a
        // budget-proportional symbolic node allowance before bottom-up peeling.
        if orig_pins >= 3 {
            let td_cap = budget.saturating_mul(4);
            let (ok0, mut td_spent) = try_multi_relax(self, &mut st, [0; 4], [0; 4]);
            if ok0 {
                return st;
            }
            let mut run_pins: Vec<(u8, usize, u16, bool)> = Vec::new();
            for s in 0..4 {
                for (is_e, mask) in [(true, pe[s]), (false, pw[s])] {
                    let mut m = self.root.run_top_mask(s, mask);
                    while m != 0 {
                        let r = 15 - m.leading_zeros() as u8;
                        let bit = 1u16 << r;
                        m ^= bit;
                        run_pins.push((self.root.higher_live_count(s, r), s, bit, is_e));
                    }
                }
            }
            run_pins.sort_unstable_by_key(|&(hl, s, _, is_e)| (hl, s, !is_e));

            for &(_, s, bit, is_e) in &run_pins {
                if td_spent >= td_cap {
                    break;
                }
                let (mut pe1, mut pw1) = ([0u16; 4], [0u16; 4]);
                if is_e {
                    pe1[s] = bit;
                } else {
                    pw1[s] = bit;
                }
                let (ok1, u1) = try_multi_relax(self, &mut st, pe1, pw1);
                if ok1 {
                    return st;
                }
                td_spent = td_spent.saturating_add(u1);
            }
            if orig_pins >= 4 && run_pins.len() >= 2 && td_spent < td_cap {
                let mut pairs: Vec<(usize, usize)> =
                    Vec::with_capacity(run_pins.len() * (run_pins.len() - 1) / 2);
                for i in 0..run_pins.len() {
                    for j in (i + 1)..run_pins.len() {
                        pairs.push((i, j));
                    }
                }
                pairs.sort_unstable_by_key(|&(i, j)| {
                    (
                        run_pins[i].1 == run_pins[j].1,
                        run_pins[i].0.saturating_add(run_pins[j].0),
                        i,
                        j,
                    )
                });
                for (i, j) in pairs {
                    if td_spent >= td_cap {
                        break;
                    }
                    let (mut pe2, mut pw2) = ([0u16; 4], [0u16; 4]);
                    for &(_, s, bit, is_e) in &[run_pins[i], run_pins[j]] {
                        if is_e {
                            pe2[s] |= bit;
                        } else {
                            pw2[s] |= bit;
                        }
                    }
                    let (ok2, u2) = try_multi_relax(self, &mut st, pe2, pw2);
                    if ok2 {
                        return st;
                    }
                    td_spent = td_spent.saturating_add(u2);
                }
            }
        }

        for s in 0..4 {
            let union_s = pe[s] | pw[s];
            if union_s.count_ones() < 3 || (st.floating[s] != 0 && orig_pins < 5) {
                continue;
            }
            // 1. Drop all explicit pins in suit `s`.
            let (mut pe0, mut pw0) = (pe, pw);
            pe0[s] = 0;
            pw0[s] = 0;
            if try_multi_relax(self, &mut st, pe0, pw0).0 {
                (pe, pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                continue;
            }
            // 2. Keep only the single highest pinned card in suit `s`.
            let top1 = 1u16 << (15 - union_s.leading_zeros() as u8);
            let (mut pe1, mut pw1) = (pe0, pw0);
            if (pe[s] & top1) != 0 {
                pe1[s] = top1;
            } else {
                pw1[s] = top1;
            }
            if try_multi_relax(self, &mut st, pe1, pw1).0 {
                (pe, pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                continue;
            }
            // 3. Keep only the top two pinned cards in suit `s`.
            let rem_s = union_s ^ top1;
            if rem_s.count_ones() >= 2 {
                let top2 = 1u16 << (15 - rem_s.leading_zeros() as u8);
                let (mut pe2, mut pw2) = (pe1, pw1);
                if (pe[s] & top2) != 0 {
                    pe2[s] |= top2;
                } else {
                    pw2[s] |= top2;
                }
                if try_multi_relax(self, &mut st, pe2, pw2).0 {
                    (pe, pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                    continue;
                }
            }
            // 4. If suit `s` is completely pinned (`floating[s] == 0`), drop the lowest East and
            //    lowest West pins together to break the forced-count lock.
            if st.floating[s] == 0 && pe[s] != 0 && pw[s] != 0 {
                let (mut pep, mut pwp) = (pe, pw);
                pep[s] &= pep[s].wrapping_sub(1);
                pwp[s] &= pwp[s].wrapping_sub(1);
                if try_multi_relax(self, &mut st, pep, pwp).0 {
                    (pe, pw) = explicit_pins_relative_to_root(&st, &self.root, self.ctx);
                }
            }
        }

        let mut rem_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
        for s in 0..4 {
            for is_e in [true, false] {
                let mut m = if is_e { pe[s] } else { pw[s] };
                while m != 0 {
                    let bit = 1u16 << (m.trailing_zeros() as u8);
                    m ^= bit;
                    let mut pe2 = pe;
                    let mut pw2 = pw;
                    if is_e {
                        pe2[s] &= !bit;
                    } else {
                        pw2[s] &= !bit;
                    }
                    let Some(cand) = build_state_with_explicit_pins(
                        &self.root,
                        self.ctx,
                        st.valid_shapes,
                        &pe2,
                        &pw2,
                    ) else {
                        continue;
                    };
                    if cand.floating == st.floating {
                        continue;
                    }
                    let probe = match first_lead {
                        Some(c0) => match cand.apply_move(self.ctx, c0) {
                            Some(ca) => ca,
                            None => continue,
                        },
                        None => cand,
                    };
                    // Exact DD necessary condition: `cand` contains the opposite-side slice where
                    // `bit` belongs to `!is_e`; if any concrete layout in that slice fails DD,
                    // `cand` cannot be universally SD-winnable (~0.1ms vs 300K symbolic nodes).
                    let (mut ope, mut opw) = (pe2, pw2);
                    if is_e {
                        opw[s] |= bit;
                    } else {
                        ope[s] |= bit;
                    }
                    let opp_probe = build_state_with_explicit_pins(
                        &self.root,
                        self.ctx,
                        st.valid_shapes,
                        &ope,
                        &opw,
                    )
                    .and_then(|opp_cand| match first_lead {
                        Some(c0) => opp_cand.apply_move(self.ctx, c0),
                        None => Some(opp_cand),
                    });
                    if let Some(op) = &opp_probe {
                        let shared = SharedState::from_state(op, self.ctx);
                        let mut dd_lost = false;
                        for (ew, ww) in extract_up_to_two_witnesses(op, self.ctx) {
                            self.dd_concrete.reset_search_limits(Some(60_000));
                            let (ok, _) = self
                                .dd_concrete
                                .can_make(&shared.to_dd_state(ew, ww), self.target);
                            if !self.dd_concrete.aborted() && !ok {
                                dd_lost = true;
                                break;
                            }
                        }
                        if dd_lost {
                            continue;
                        }
                    }
                    self.solver.reset_search_limits(Some(budget));
                    let (mut ok, _) = self.solver.can_make(&probe, self.ctx, self.target);
                    let mut aborted = self.solver.aborted();
                    // When generalizing a deep (`>= 3`-pin) initial bootstrap seed, if dropping a
                    // pin merely aborted at `budget` (not refuted) and the opposite slice passes
                    // the antipodal + strength-2 covering witnesses, escalate once (`3×`, `>= 1M`)
                    // so 1/2-pin cores needing 400K-1M nodes peel cleanly before spawning Line #0.
                    if aborted && allow_deep_esc && esc_left > 0 && rem_pins <= 5 {
                        let cov_ok = opp_probe.as_ref().is_some_and(|op| {
                            let shared = SharedState::from_state(op, self.ctx);
                            high_to_east_witness(op, self.ctx)
                                .into_iter()
                                .chain(self.extract_covering_witnesses(op))
                                .all(|(ew, ww)| {
                                    self.dd_concrete.reset_search_limits(Some(50_000));
                                    let (wok, _) = self
                                        .dd_concrete
                                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                                    self.dd_concrete.aborted() || wok
                                })
                        });
                        if cov_ok {
                            esc_left -= 1;
                            let esc_b = budget.saturating_mul(3).max(1_000_000);
                            self.solver.reset_search_limits(Some(esc_b));
                            ok = self.solver.can_make(&probe, self.ctx, self.target).0;
                            aborted = self.solver.aborted();
                        }
                    }
                    if !aborted && ok {
                        st = cand;
                        pe = pe2;
                        pw = pw2;
                        rem_pins = rem_pins.saturating_sub(1);
                    }
                }
            }
        }
        st
    }

    /// Pure single-queue pin-family generalization: given an explicit pin pair `(pe, pw)`,
    /// scans all remaining uncovered shapes with `(pe, pw)` via `self.solver`'s `hint_tt`,
    /// warming `hint_tt` on the easiest uncovered shape if needed, then batch-verifies winners
    /// with `can_make_union_following_hints` (binary-splitting on conflict), inserts them into
    /// `self.lines[idx].combo`, and subtracts them from `pending_*`.
    /// Deduplicated per line via `swept_pins` so each `(pe, pw)` family is swept at most once
    /// unless a new region explicitly merges with it.

    pub(super) fn can_line_existentially_win(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        root_after: &State,
        r_after: &State,
        budget: u64,
    ) -> bool {
        let c_after: Vec<State> = self.lines[idx]
            .combo
            .states
            .iter()
            .filter_map(|s| apply_root_lead(s, self.ctx, first_lead))
            .collect();
        let c_comp = compress_states_by_pins(root_after, self.ctx, &c_after);
        let (ce, ab, _) = can_ever_make_fast_with_vc(
            r_after,
            &c_comp,
            self.ctx,
            self.target,
            budget,
            &mut self.solver,
            &mut self.dd_concrete,
            &mut self.dead_tt,
            &mut self.lines[idx].vc_pruned_moves,
        );
        ab || ce
    }

    pub(super) fn do_line_residual_step(&mut self, idx: usize) {
        self.lines[idx].steps_taken = self.lines[idx].steps_taken.saturating_add(1);
        self.solver.apply_hint_overlay(&self.lines[idx].hint_overlay);
        self.solver.clear_hint_write_log();
        let first_lead = self.lines[idx].root_lead;
        let Some(root_after) = apply_root_lead(&self.root, self.ctx, first_lead) else {
            self.lines[idx].pending_live.clear();
            self.lines[idx].pending_dead.clear();
            self.lines[idx].pending_layouts = 0;
            return;
        };

        // Deficit-based dead/live interleaving: 1 dead pop/batch per 7 live steps (draining fully
        // once `pending_live` empties) so confirmed LB climbs fast while UB tightens steadily.
        let use_dead = !self.lines[idx].pending_dead.is_empty()
            && (self.lines[idx].pending_live.is_empty()
                || self.lines[idx].dead_steps.saturating_mul(7) < self.lines[idx].live_steps);
        if use_dead {
            self.lines[idx].dead_steps = self.lines[idx].dead_steps.saturating_add(1);
        } else {
            self.lines[idx].live_steps = self.lines[idx].live_steps.saturating_add(1);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if use_dead
            && self.lines[idx].pending_dead.len() >= 4
            && parallel_phase_a::is_parallel()
        {
            let mut popped = Vec::with_capacity(16);
            while popped.len() < 16 {
                let Some(it) = self.lines[idx].pending_dead.pop() else {
                    break;
                };
                self.lines[idx].pending_layouts =
                    self.lines[idx].pending_layouts.saturating_sub(it.weight);
                popped.push(it);
            }
            let mut valid = Vec::with_capacity(popped.len());
            let mut batch = Vec::with_capacity(popped.len());
            for it in popped {
                if let Some(ra) = apply_root_lead(&it.state, self.ctx, first_lead) {
                    let n_fl: u32 = ra.floating.iter().map(|m| m.count_ones()).sum();
                    let eb = if n_fl > 18 {
                        (it.budget / 4).max(20_000)
                    } else {
                        it.budget
                    };
                    batch.push((ra, eb));
                    valid.push(it);
                }
            }
            let outcomes = parallel_phase_a::run_dd_dead_batch(&batch, self.ctx, self.target);
            for (it, out) in valid.into_iter().zip(outcomes) {
                match out {
                    parallel_phase_a::DdDeadOutcome::ProvenDead => {
                        for oi in 0..self.lines.len() {
                            if oi != idx && self.lines[oi].root_lead == first_lead {
                                self.lines[oi]
                                    .subtract_from_pending(&self.root, self.ctx, &it.state);
                            }
                        }
                    }
                    parallel_phase_a::DdDeadOutcome::AllWitnessesLost => {
                        if it.weight == 1 {
                            for oi in 0..self.lines.len() {
                                if oi != idx && self.lines[oi].root_lead == first_lead {
                                    self.lines[oi].subtract_from_pending(
                                        &self.root,
                                        self.ctx,
                                        &it.state,
                                    );
                                }
                            }
                            continue;
                        }
                        if let Some((_, left, right)) =
                            split_dd_region_guided(&it.state, self.ctx, None)
                        {
                            let wl = count_layouts(&left, self.ctx);
                            let wr = count_layouts(&right, self.ctx);
                            if wl > 0 && wr > 0 && wl + wr == it.weight {
                                self.lines[idx].push_item(0, wl, it.budget, left);
                                self.lines[idx].push_item(0, wr, it.budget, right);
                                continue;
                            }
                        }
                        self.lines[idx].push_item(
                            0,
                            it.weight,
                            escalate_budget(it.budget),
                            it.state,
                        );
                    }
                    parallel_phase_a::DdDeadOutcome::HasWinOrAbort => {
                        self.lines[idx].push_item(1, it.weight, it.budget, it.state);
                    }
                }
            }
            return;
        }
        let Some(item) = (if use_dead {
            self.lines[idx].pending_dead.pop()
        } else {
            self.lines[idx].pending_live.pop()
        }) else {
            return;
        };
        self.lines[idx].pending_layouts = self.lines[idx].pending_layouts.saturating_sub(item.weight);

        let r_st = item.state;
        let w = item.weight;
        let Some(r_after) = apply_root_lead(&r_st, self.ctx, first_lead) else {
            return;
        };

        // Concrete witness check after `first_lead`: 2 fast witnesses first, and ONLY if both win
        // on a large single-shape region (`n_fl > 16`), test anti-correlated covering-array
        // witnesses to immediately expose 2-finesse disjunctions (`♦K(E) ∨ ♣Q(W)`) in ~0.6ms!
        let shared = SharedState::from_state(&r_after, self.ctx);
        let witnesses = extract_up_to_two_witnesses(&r_after, self.ctx);
        let mut win_ws: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
        let mut loss_w: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        let dd_lim = item.budget.max(100_000);
        for &(ew, ww) in &witnesses {
            self.dd_concrete.reset_search_limits(Some(dd_lim));
            let (ok, _) = self
                .dd_concrete
                .can_make(&shared.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok {
                    win_ws.push((ew, ww));
                } else if loss_w.is_none() {
                    loss_w = Some((ew, ww));
                }
            }
        }
        let n_fl_after: u32 = r_after.floating.iter().map(|m| m.count_ones()).sum();
        // If both lowest-to-East witnesses lost on a single-shape region, test the antipodal
        // highest-to-East witness (~0.2ms) before treating the shape as DD-dead: exposes winning
        // East honor holdings immediately on the heaviest shapes instead of sending mixed shapes
        // to `pending_dead` for 15+ steps!
        if win_ws.is_empty() && loss_w.is_some() && n_fl_after > 12 {
            if let Some((ew, ww)) = high_to_east_witness(&r_after, self.ctx) {
                if !witnesses.contains(&(ew, ww)) {
                    self.dd_concrete.reset_search_limits(Some(60_000));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        win_ws.push((ew, ww));
                    }
                }
            }
        }
        if loss_w.is_none() && !win_ws.is_empty() && n_fl_after > 16 {
            for &(ew, ww) in &self.extract_covering_witnesses(&r_after) {
                if witnesses.contains(&(ew, ww)) {
                    continue;
                }
                self.dd_concrete.reset_search_limits(Some(80_000));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&shared.to_dd_state(ew, ww), self.target);
                if !self.dd_concrete.aborted() {
                    if ok {
                        if win_ws.len() < 3 {
                            win_ws.push((ew, ww));
                        }
                    } else {
                        loss_w = Some((ew, ww));
                        break;
                    }
                }
            }
        }
        let win_w = win_ws.first().copied();

        // Case A: All sampled witnesses failed DD after `first_lead` -> try fast unconstrained
        // DD-dead first (full `dead_tt` + defender equivalence collapsing!). If DD-dead after
        // `first_lead`, broadcast-exclude from EVERY line sharing `first_lead`! Only invoke `V_C`
        // if unconstrained DD proved the region is actually DD-live (`!ab && ce`).
        if win_w.is_none() && loss_w.is_some() {
            if w == 1 {
                for oi in 0..self.lines.len() {
                    if oi != idx && self.lines[oi].root_lead == first_lead {
                        self.lines[oi].subtract_from_pending(&self.root, self.ctx, &r_st);
                    }
                }
                return;
            }
            let n_fl: u32 = r_after.floating.iter().map(|m| m.count_ones()).sum();
            let eff_dead_b = if n_fl > 18 {
                (item.budget / 4).max(20_000)
            } else {
                item.budget
            };
            let (ce, ab, _) = can_ever_make_fast_with_tt_nodes(
                &r_after,
                self.ctx,
                self.target,
                eff_dead_b,
                &mut self.dd_concrete,
                &mut self.dead_tt,
                None,
            );
            if !ab && !ce {
                for oi in 0..self.lines.len() {
                    if oi != idx && self.lines[oi].root_lead == first_lead {
                        self.lines[oi].subtract_from_pending(&self.root, self.ctx, &r_st);
                    }
                }
                return;
            }
            if !ab
                && ce
                && !self.can_line_existentially_win(idx, first_lead, &root_after, &r_after, eff_dead_b)
            {
                self.lines[idx].has_vc_unmergeable = true;
                if let Some((ew, ww)) = self.find_dd_winning_witness(&r_after, eff_dead_b) {
                    if let Some(conc_st) = self.concrete_root_state(&r_after, ew, ww) {
                        self.offer_incompatible_seed(
                            idx,
                            conc_st,
                            leads_for_root_lead(first_lead),
                        );
                    }
                }
                return;
            }
            if let Some((_, left, right)) = split_dd_region_guided(&r_st, self.ctx, None) {
                let wl = count_layouts(&left, self.ctx);
                let wr = count_layouts(&right, self.ctx);
                if wl > 0 && wr > 0 && wl + wr == w {
                    self.lines[idx].push_item(0, wl, item.budget, left);
                    self.lines[idx].push_item(0, wr, item.budget, right);
                    return;
                }
            }
            if ab && item.budget < u64::MAX {
                self.lines[idx].push_item(0, w, escalate_budget(item.budget), r_st);
            } else if ce {
                self.lines[idx].push_item(1, w, escalate_budget(item.budget), r_st);
            }
            return;
        }

        // Case B: All sampled witnesses won DD after `first_lead` -> try merging!
        if loss_w.is_none() && win_w.is_some() {
            // Fast hint-guided union check first (~1ms when `r_after` already follows `line`'s
            // warm `hint_tt` strategy!).
            let mut trial_after: Vec<State> = self.lines[idx]
                .combo
                .states
                .iter()
                .filter_map(|s| apply_root_lead(s, self.ctx, first_lead))
                .collect();
            trial_after.push(r_after);
            let trial_after = compress_states_by_pins(&root_after, self.ctx, &trial_after);

            let hint_tx = self.solver.begin_hint_tx();
            let fast_hint_ok = can_make_union_following_hints(
                &trial_after,
                self.ctx,
                self.target,
                &mut self.solver,
                item.budget,
            );
            self.solver.finish_hint_tx(hint_tx, fast_hint_ok);
            if fast_hint_ok {
                let gen_st = generalize_merged_state(
                    &self.root,
                    &root_after,
                    self.ctx,
                    self.target,
                    first_lead,
                    &self.lines[idx].combo,
                    r_st,
                    &mut self.solver,
                    item.budget.min(300_000),
                );
                insert_merged_state_into_combo(
                    &self.root,
                    self.ctx,
                    self.total_layouts,
                    &mut self.lines[idx].combo,
                    gen_st,
                );
                self.solver.drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
                self.lines[idx].subtract_from_pending(&self.root, self.ctx, &gen_st);
                let (pe, pw) = explicit_pins_relative_to_root(&gen_st, &self.root, self.ctx);
                let sib_b =
                    self.stepped_pin_sweep_budget(idx, pe, pw, item.budget.max(400_000), true);
                self.sweep_pin_with_hints(idx, pe, pw, sib_b, true, true, true);
                return;
            }

            // General fallback: check individual SD-winnability first.
            // Mathematical shortcut: `can_make(&r_after)` is strictly necessary for
            // `can_make_union(&[combo, r_after])`. If `r_after` alone aborts, skip all union
            // calls immediately (saves 3x wasted node budget!).
            let single_b = item.budget.max(150_000);
            let solo_tx = self.solver.begin_hint_tx();
            self.solver.reset_search_limits(Some(single_b));
            let (r_ok, _) = self.solver.can_make(&r_after, self.ctx, self.target);
            let r_aborted = self.solver.aborted();
            // Roll back single-region speculative hints; joint `can_make_union` below commits the
            // true unified hints iff `r_after` actually merges into `lines[idx]`!
            self.solver.finish_hint_tx(solo_tx, false);
            if r_aborted {
                // Counterfactual theorem: if flipping a floating card inside `r_st` produces a
                // concrete DD-losing layout (`proved_mixed == true`), `r_st` CANNOT be 100%
                // SD-winnable — split IMMEDIATELY on that causal card (zero wasted escalation!).
                // Otherwise re-queue at `tier = 1` with 2x budget so easier shapes get a fast
                // first shot before hard shapes escalate!
                let n_fl: u32 = r_st.floating.iter().map(|m| m.count_ones()).sum();
                let split_opt =
                    self.split_region_causal(&r_st, first_lead, &win_ws, loss_w);
                if !split_opt.as_ref().is_some_and(|&(_, _, pm)| pm) {
                    let sweep_b = item.budget.max(400_000);
                    if let Some((win_c, lose_c, strat_pins)) = self.split_region_strategy_causal(
                        idx, &r_st, &r_after, &win_ws, sweep_b,
                    ) {
                        let wl = count_layouts(&win_c, self.ctx);
                        let wr = count_layouts(&lose_c, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            let child_b = self.cfg.initial_leaf_budget.max(300_000);
                            self.lines[idx].push_item(2, wl, child_b, win_c);
                            self.lines[idx].push_item(1, wr, child_b, lose_c);
                            self.sweep_pin_list_with_1pin_promotion(
                                idx, first_lead, &r_st, strat_pins, sweep_b,
                            );
                            return;
                        }
                    }
                }
                if let Some((win_child, lose_child, proved_mixed)) = split_opt
                {
                    if proved_mixed
                        || r_st.valid_shapes.iter_ones().count() > 1
                        || (n_fl > 16 && item.budget >= 1_000_000)
                    {
                        let wl = count_layouts(&win_child, self.ctx);
                        let wr = count_layouts(&lose_child, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.lines[idx].push_item(
                                2,
                                wl,
                                self.cfg.initial_leaf_budget.max(300_000),
                                win_child,
                            );
                            self.lines[idx].push_item(
                                1,
                                wr,
                                self.cfg.initial_leaf_budget.max(300_000),
                                lose_child,
                            );
                            if proved_mixed {
                                self.sweep_causal_split_pins(
                                    idx,
                                    first_lead,
                                    &r_st,
                                    &win_child,
                                    &win_ws,
                                    loss_w,
                                    item.budget.max(400_000),
                                );
                            }
                            return;
                        }
                    }
                }
                if item.budget < u64::MAX {
                    self.lines[idx].push_item(1, w, escalate_budget(item.budget), r_st);
                }
                return;
            }
            let r_individually_ok = r_ok;
            if !r_ok {
                let split_opt =
                    self.split_region_causal(&r_st, first_lead, &win_ws, loss_w);
                if !split_opt.as_ref().is_some_and(|&(_, _, pm)| pm) {
                    let sweep_b = item.budget.max(400_000);
                    if let Some((win_c, lose_c, strat_pins)) = self.split_region_strategy_causal(
                        idx, &r_st, &r_after, &win_ws, sweep_b,
                    ) {
                        let wl = count_layouts(&win_c, self.ctx);
                        let wr = count_layouts(&lose_c, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            let child_b = self.cfg.initial_leaf_budget.max(300_000);
                            self.lines[idx].push_item(2, wl, child_b, win_c);
                            self.lines[idx].push_item(1, wr, child_b, lose_c);
                            self.sweep_pin_list_with_1pin_promotion(
                                idx, first_lead, &r_st, strat_pins, sweep_b,
                            );
                            return;
                        }
                    }
                }
                if let Some((win_child, lose_child, proved_mixed)) = split_opt
                {
                    let wl = count_layouts(&win_child, self.ctx);
                    let wr = count_layouts(&lose_child, self.ctx);
                    if wl > 0 && wr > 0 && wl + wr == w {
                        self.lines[idx].push_item(
                            2,
                            wl,
                            self.cfg.initial_leaf_budget.max(300_000),
                            win_child,
                        );
                        self.lines[idx].push_item(
                            1,
                            wr,
                            self.cfg.initial_leaf_budget.max(300_000),
                            lose_child,
                        );
                        if proved_mixed {
                            self.sweep_causal_split_pins(
                                idx,
                                first_lead,
                                &r_st,
                                &win_child,
                                &win_ws,
                                loss_w,
                                item.budget.max(400_000),
                            );
                        }
                        return;
                    }
                }
                // Unsplittable (`w <= 1`) and proven individually unwinnable (`!r_aborted && !r_ok`).
                for oi in 0..self.lines.len() {
                    if oi != idx && self.lines[oi].root_lead == first_lead {
                        self.lines[oi].subtract_from_pending(&self.root, self.ctx, &r_st);
                    }
                }
                return;
            }

            // Fast 2-state pre-check & strategy-upgrade warm (`s0_after ∪ {r_after}`):
            // 1. If `r_after` is already incompatible with `line`'s core `s0_after` alone, it is
            //    mathematically incompatible with the whole line (spawns a clean challenger fast).
            // 2. If `s0_after ∪ {r_after}` succeeds, it warms `hint_tt` with the upgraded joint
            //    move order (e.g. testing a long suit before cashing a side entry so a fallback
            //    finesse stays intact), enabling `can_make_union_following_hints(&trial_after)` to
            //    certify the full multi-state union in milliseconds!
            let pair_b = if item.budget >= 250_000 {
                item.budget.max(350_000)
            } else {
                item.budget
            };
            let pair_tx = self.solver.begin_hint_tx();
            let base_incompat = if self.lines[idx].combo.states.len() >= 2 {
                self.lines[idx]
                    .combo
                    .states
                    .iter()
                    .max_by_key(|s| count_layouts(s, self.ctx))
                    .and_then(|s0| apply_root_lead(s0, self.ctx, first_lead))
                    .map(|s0_after| {
                        let pair =
                            compress_states_by_pins(&root_after, self.ctx, &[s0_after, r_after]);
                        can_make_union(
                            &pair,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            pair_b,
                        ) == Some(false)
                    })
                    .unwrap_or(false)
            } else {
                false
            };

            let union_res = if base_incompat {
                Some(false)
            } else if can_make_union_following_hints(
                &trial_after,
                self.ctx,
                self.target,
                &mut self.solver,
                pair_b.max(300_000),
            ) {
                Some(true)
            } else {
                can_make_union(
                    &trial_after,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    item.budget,
                )
            };
            self.solver.finish_hint_tx(pair_tx, union_res == Some(true));

            match union_res {
                Some(true) => {
                    let gen_st = generalize_merged_state(
                        &self.root,
                        &root_after,
                        self.ctx,
                        self.target,
                        first_lead,
                        &self.lines[idx].combo,
                        r_st,
                        &mut self.solver,
                        item.budget.min(300_000),
                    );
                    insert_merged_state_into_combo(
                        &self.root,
                        self.ctx,
                        self.total_layouts,
                        &mut self.lines[idx].combo,
                        gen_st,
                    );
                    self.solver.drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
                    self.lines[idx].subtract_from_pending(&self.root, self.ctx, &gen_st);
                    let (pe, pw) = explicit_pins_relative_to_root(&gen_st, &self.root, self.ctx);
                    let sib_b =
                        self.stepped_pin_sweep_budget(idx, pe, pw, item.budget.max(400_000), true);
                    self.sweep_pin_with_hints(idx, pe, pw, sib_b, true, true, true);
                    return;
                }
                Some(false) => {
                    // Exact monotone sliver-drop upgrade: if `r_st` was rejected only because a
                    // tiny corner shape in `combo` (`dropped_w < w`) locked an inferior move order,
                    // while `r_st` joins cleanly with the core of `combo` for a strictly higher LB,
                    // upgrade `lines[idx]` in place and sweep `r_st`'s pin family immediately!
                    if r_individually_ok
                        && self.lines[idx].forbidden.is_empty()
                        && self.try_monotone_sliver_upgrade(
                            idx,
                            first_lead,
                            &root_after,
                            r_st,
                            r_after,
                            w,
                            w,
                            pair_b,
                            true,
                        )
                    {
                        return;
                    }
                    // Proven incompatible with this line! If individually SD-winnable, offer as
                    // a new challenger line (depth-independent!).
                    if r_individually_ok {
                        self.offer_incompatible_seed(
                            idx,
                            r_st,
                            leads_for_root_lead(first_lead),
                        );
                    }
                    if w == 1 {
                        self.lines[idx].has_vc_unmergeable = true;
                        return;
                    }
                    if !self.can_line_existentially_win(
                        idx,
                        first_lead,
                        &root_after,
                        &r_after,
                        item.budget,
                    ) {
                        self.lines[idx].has_vc_unmergeable = true;
                        if !r_individually_ok {
                            if let Some((ew, ww)) = win_w {
                                if let Some(conc_st) = self.concrete_root_state(&r_after, ew, ww) {
                                    self.offer_incompatible_seed(
                                        idx,
                                        conc_st,
                                        leads_for_root_lead(first_lead),
                                    );
                                }
                            }
                        }
                        return;
                    }
                    let child_tier = self.probe_witness_merge_tier(idx, first_lead, &root_after, &r_after, win_w, item.budget);
                    let sweep_b = item.budget.max(400_000);
                    if let Some((win_c, lose_c, strat_pins)) = self.split_region_strategy_causal(
                        idx, &r_st, &r_after, &win_ws, sweep_b,
                    ) {
                        let wl = count_layouts(&win_c, self.ctx);
                        let wr = count_layouts(&lose_c, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.lines[idx].push_item(2, wl, item.budget, win_c);
                            self.lines[idx].push_item(child_tier, wr, item.budget, lose_c);
                            self.sweep_pin_list_with_1pin_promotion(
                                idx, first_lead, &r_st, strat_pins, sweep_b,
                            );
                            return;
                        }
                    }
                    if let Some((left, right, _)) =
                        self.split_region_causal(&r_st, first_lead, &win_ws, loss_w)
                    {
                        let wl = count_layouts(&left, self.ctx);
                        let wr = count_layouts(&right, self.ctx);
                        if wl > 0 && wr > 0 && wl + wr == w {
                            self.lines[idx].push_item(child_tier, wl, item.budget, left);
                            self.lines[idx].push_item(child_tier, wr, item.budget, right);
                            return;
                        }
                    }
                    // Unsplittable (`w <= 1`) and proven incompatible (`Some(false)`).
                    self.lines[idx].has_vc_unmergeable = true;
                    return;
                }
                None => {
                    let same_family_as_core = r_individually_ok && {
                        let (rpe, rpw) =
                            explicit_pins_relative_to_root(&r_st, &self.root, self.ctx);
                        let rnp: u32 =
                            rpe.iter().chain(rpw.iter()).map(|m| m.count_ones()).sum();
                        rnp <= 1
                            && self.lines[idx].combo.states.iter().any(|s| {
                                (s.valid_shapes.count_ones() > 1
                                    || self.lines[idx].combo.states.len() == 1)
                                    && explicit_pins_relative_to_root(s, &self.root, self.ctx)
                                        == (rpe, rpw)
                            })
                    };
                    if r_individually_ok
                        && (same_family_as_core
                            || self.lines[idx].combo.states.len() >= 3
                            || item.budget >= 500_000)
                        && self.lines[idx].forbidden.is_empty()
                        && self.try_monotone_sliver_upgrade(
                            idx,
                            first_lead,
                            &root_after,
                            r_st,
                            r_after,
                            w,
                            w,
                            pair_b,
                            true,
                        )
                    {
                        return;
                    }
                    if !self.can_line_existentially_win(
                        idx,
                        first_lead,
                        &root_after,
                        &r_after,
                        item.budget,
                    ) {
                        if r_individually_ok {
                            self.offer_incompatible_seed(
                                idx,
                                r_st,
                                leads_for_root_lead(first_lead),
                            );
                        } else if let Some((ew, ww)) = win_w {
                            if let Some(conc_st) = self.concrete_root_state(&r_after, ew, ww) {
                                self.offer_incompatible_seed(
                                    idx,
                                    conc_st,
                                    leads_for_root_lead(first_lead),
                                );
                            }
                        }
                        self.lines[idx].has_vc_unmergeable = true;
                        return;
                    }
                    // If `r_st` (0 or 1 explicit pin) is proven individually SD-winnable after
                    // `first_lead` yet failed `line`'s `hint_tt` strategy and aborted full union,
                    // it represents a major alternative continuation (e.g. `♣T → ♣9` vs `♣T → ♣AK`,
                    // or `♥K` on `♥3-3` vs `♥4-2`). Offer it as a contending challenger line!
                    if r_individually_ok && item.budget >= 800_000 {
                        let (r_pe, r_pw) =
                            explicit_pins_relative_to_root(&r_st, &self.root, self.ctx);
                        let n_pins: u32 = r_pe
                            .iter()
                            .chain(r_pw.iter())
                            .map(|m| m.count_ones())
                            .sum();
                        let max_abort_spawn_pins =
                            1u32.saturating_add(sat_u32(item.budget / 2_000_000));
                        if n_pins <= max_abort_spawn_pins {
                            self.offer_incompatible_seed(idx, r_st, leads_for_root_lead(first_lead));
                        }
                    }
                    // Aborted: split multi-shape regions immediately, and split 1-shape regions
                    // only after escalating past `3M` nodes (~0.4s) so genuine 1-shape double-finesse
                    // regions (which prove in ~1.7M-2.7M nodes) certify whole before shattering!
                    let n_fl: u32 = r_st.floating.iter().map(|m| m.count_ones()).sum();
                    if r_st.valid_shapes.iter_ones().count() > 1
                        || (n_fl > 16 && item.budget >= 1_000_000)
                    {
                        let sweep_b = item.budget.max(400_000);
                        if let Some((win_c, lose_c, strat_pins)) = self
                            .split_region_strategy_causal(idx, &r_st, &r_after, &win_ws, sweep_b)
                        {
                            let wl = count_layouts(&win_c, self.ctx);
                            let wr = count_layouts(&lose_c, self.ctx);
                            if wl > 0 && wr > 0 && wl + wr == w {
                                self.lines[idx].push_item(2, wl, item.budget, win_c);
                                self.lines[idx].push_item(2, wr, item.budget, lose_c);
                                self.sweep_pin_list_with_1pin_promotion(
                                    idx, first_lead, &r_st, strat_pins, sweep_b,
                                );
                                return;
                            }
                        }
                        if let Some((left, right, _)) =
                            self.split_region_causal(&r_st, first_lead, &win_ws, loss_w)
                        {
                            let wl = count_layouts(&left, self.ctx);
                            let wr = count_layouts(&right, self.ctx);
                            if wl > 0 && wr > 0 && wl + wr == w {
                                self.lines[idx].push_item(2, wl, item.budget, left);
                                self.lines[idx].push_item(2, wr, item.budget, right);
                                return;
                            }
                        }
                    }
                    if item.budget < u64::MAX {
                        self.lines[idx].push_item(2, w, escalate_budget(item.budget), r_st);
                    }
                    return;
                }
            }
        }

        // Case C: Mixed witnesses -> counterfactual causal split!
        // `win_child` contains the winning witness (boost to tier 2 for depth-first drill-down).
        if let Some((win_child, lose_child, proved_mixed)) = self.split_region_causal(&r_st, first_lead, &win_ws, loss_w) {
            let wl = count_layouts(&win_child, self.ctx);
            let wr = count_layouts(&lose_child, self.ctx);
            if wl > 0 && wr > 0 && wl + wr == w {
                self.lines[idx].push_item(2, wl, item.budget, win_child);
                self.lines[idx].push_item(1, wr, item.budget, lose_child);
                if proved_mixed {
                    self.sweep_causal_split_pins(
                        idx,
                        first_lead,
                        &r_st,
                        &win_child,
                        &win_ws,
                        loss_w,
                        item.budget.max(400_000),
                    );
                }
                return;
            }
        }
        if item.budget < u64::MAX {
            self.lines[idx].push_item(1, w, escalate_budget(item.budget), r_st);
        }
    }

    /// Sweeps `win_child`'s explicit pin family plus all causally decisive `(r_n_pins + 1)`-pin
    /// extensions discovered on a proven-mixed region `r_st` (with E<->W 1-pin mirror sweeping).
    #[allow(clippy::too_many_arguments)]

    pub(super) fn probe_witness_merge_tier(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        root_after: &State,
        r_after: &State,
        win_w: Option<([SuitMask; 4], [SuitMask; 4])>,
        budget: u64,
    ) -> u8 {
        let Some((ew0, ww0)) = win_w else {
            return 0;
        };
        let orig_sh = [
            ew0[0].count_ones() as u8 + r_after.played_e[0],
            ew0[1].count_ones() as u8 + r_after.played_e[1],
            ew0[2].count_ones() as u8 + r_after.played_e[2],
            ew0[3].count_ones() as u8 + r_after.played_e[3],
        ];
        let Ok(sidx) = self.ctx.shapes.binary_search(&orig_sh) else {
            return 0;
        };
        let mut one_sh = ShapeSet::EMPTY;
        one_sh.set(sidx);
        let mut c_pe = [0u16; 4];
        let mut c_pw = [0u16; 4];
        for s in 0..4 {
            c_pe[s] = ew0[s] & root_after.floating[s];
            c_pw[s] = ww0[s] & root_after.floating[s];
        }
        let Some(conc_after) =
            build_state_with_explicit_pins(root_after, self.ctx, one_sh, &c_pe, &c_pw)
        else {
            return 0;
        };
        let mut l_conc: Vec<State> = self.lines[idx]
            .combo
            .states
            .iter()
            .filter_map(|s| apply_root_lead(s, self.ctx, first_lead))
            .collect();
        l_conc.push(conc_after);
        let l_conc_c = compress_states_by_pins(root_after, self.ctx, &l_conc);
        if can_make_union(
            &l_conc_c,
            self.ctx,
            self.target,
            &mut self.solver,
            budget,
        ) == Some(true)
        {
            2
        } else {
            0
        }
    }

    /// Strict-dominance-only root pruning (Principle 8):
    /// Discards root line `B` ONLY if some other root line `A` has `LB(A) > LB(B)` AND
    /// every layout in `Covered(B) ∪ Pending(B)` is already covered by `Covered(A)`.
    pub(super) fn run_root_strict_dominance_pass(&mut self) {
        if self.lines.len() <= 1 {
            return;
        }
        let n = self.lines.len();
        let mut dominated = vec![false; n];
        for b in 0..n {
            let lb_b = self.lines[b].lb();
            for a in 0..n {
                if a == b || dominated[a] {
                    continue;
                }
                let same_lead = self.lines[b].root_lead == self.lines[a].root_lead;
                if self.lines[b].ub() > self.lines[a].lb() {
                    // Quick necessary condition: if `B` could still exceed `A`'s proven count,
                    // `Covered(B) ∪ Pending(B)` cannot be a subset of `Covered(A)`.
                    continue;
                }
                // Exact branch-and-bound pruning for same-lead `(C, D, U)` conflict branches:
                // if `B` is a conflict-excluded branch (`!B.forbidden.is_empty()`) sharing `A`'s
                // opening lead and `UB(B) <= LB(A)`, `B` can never beat `A` on that opening lead
                // (on exact `LB(A) == LB(B) == UB(B)` ties, keep the unforbidden or earlier line).
                if same_lead
                    && !self.lines[b].forbidden.is_empty()
                    && (self.lines[a].lb() > lb_b
                        || self.lines[a].forbidden.is_empty()
                        || self.lines[a].id < self.lines[b].id)
                {
                    let has_coarse_forb = self.lines[b]
                        .forbidden
                        .iter()
                        .enumerate()
                        .any(|(fi, f)| {
                            !self.lines[b].forb_refined.get(fi).copied().unwrap_or(false)
                                && count_layouts(f, self.ctx) > 1
                        });
                    if has_coarse_forb {
                        let a_lb = self.lines[a].lb();
                        let rb = self.cfg.initial_leaf_budget.max(300_000);
                        self.refine_overbroad_forbidden(b, a_lb, rb, true);
                        if self.lines[b].ub() > a_lb {
                            continue;
                        }
                    }
                    dominated[b] = true;
                    self.strictly_pruned_count += 1;
                    break;
                }
                let same_lead_tie_clone = same_lead
                    && self.lines[a].lb() == lb_b
                    && (self.lines[a].forbidden.len() < self.lines[b].forbidden.len()
                        || (self.lines[a].forbidden.len() == self.lines[b].forbidden.len()
                            && self.lines[a].id < self.lines[b].id));
                if self.lines[a].lb() < lb_b
                    || (self.lines[a].lb() == lb_b && !same_lead_tie_clone)
                {
                    continue;
                }
                // Cross-lead strict dominance (`DD_live(lead_B) ⊆ Covered(A)`) requires that every
                // layout excluded from `Covered(B) ∪ Pending(B)` is unconditionally DD-dead after
                // `lead_B` (no `forbidden` branch exclusions and no `C_B`-conditional `V_C` drops).
                if !same_lead
                    && (!self.lines[b].forbidden.is_empty() || self.lines[b].has_vc_unmergeable)
                {
                    continue;
                }
                let combo_a = &self.lines[a].combo;
                let all_covered_sub = self.lines[b]
                    .combo
                    .states
                    .iter()
                    .all(|st| uncovered_weight_vs_combo(&self.root, self.ctx, st, combo_a) == 0);
                if !all_covered_sub {
                    continue;
                }
                let all_live_sub = self.lines[b]
                    .pending_live
                    .iter()
                    .all(|it| uncovered_weight_vs_combo(&self.root, self.ctx, &it.state, combo_a) == 0);
                if !all_live_sub {
                    continue;
                }
                let all_dead_sub = self.lines[b]
                    .pending_dead
                    .iter()
                    .all(|it| uncovered_weight_vs_combo(&self.root, self.ctx, &it.state, combo_a) == 0);
                if all_dead_sub {
                    dominated[b] = true;
                    self.strictly_pruned_count += 1;
                    break;
                }
            }
        }
        if dominated.iter().any(|&d| d) {
            let mut dom_unforbidden_leads: Vec<Card> = Vec::new();
            for b in 0..n {
                if dominated[b]
                    && self.lines[b].forbidden.is_empty()
                    && !self.lines[b].has_vc_unmergeable
                {
                    if let Some(c) = self.lines[b].root_lead {
                        if !dom_unforbidden_leads.contains(&c) {
                            dom_unforbidden_leads.push(c);
                        }
                    }
                }
            }
            let mut idx = 0usize;
            self.lines.retain(|_| {
                let keep = !dominated[idx];
                idx += 1;
                keep
            });
            for c in dom_unforbidden_leads {
                if !self.lines.iter().any(|l| l.root_lead == Some(c)) {
                    self.retired_root_leads.insert(c);
                }
            }
        }
    }
}
