//! Pin-family generalization (`sweep_pin_with_hints`), active-pin re-sweep, and 1-pin promotion.

use super::*;

/// Blame-free suit-length failure recording (including isolated 1-of-4 deviation counting) once at
/// least one shape has already won in the current Phase A or warm-harvest scan.
#[inline]
pub(super) fn record_suit_len_fail(
    sh: [u8; 4],
    wins: &[[u16; 14]; 4],
    fails: &mut [[u16; 14]; 4],
    iso_fails: &mut [[u16; 14]; 4],
    zero_win_cap: u16,
    iso_fail_cap: u16,
) {
    let mut non_hot_cnt = 0u8;
    let mut last_non_hot = 0usize;
    for s in 0..4 {
        if wins[s][sh[s] as usize] == 0 {
            non_hot_cnt += 1;
            last_non_hot = s;
        }
    }
    if non_hot_cnt == 1 {
        let li = sh[last_non_hot] as usize;
        iso_fails[last_non_hot][li] = iso_fails[last_non_hot][li].saturating_add(1);
    }
    let mut cold_s = [false; 4];
    for s in 0..4 {
        let l = sh[s] as usize;
        cold_s[s] =
            wins[s][l] == 0 && (fails[s][l] >= zero_win_cap || iso_fails[s][l] >= iso_fail_cap);
    }
    for s in 0..4 {
        if !(0..4).any(|s2| s2 != s && cold_s[s2]) {
            let l = sh[s] as usize;
            fails[s][l] = fails[s][l].saturating_add(1);
        }
    }
}

impl<'a> WorklistSymbolicSuitPlay<'a> {
    /// Bitmask of suits carrying a substantial (`>= lb / 64`) proven 1-pin state on `lines[li]`.
    pub(super) fn pinned_1pin_suit_mask(&self, li: usize) -> u8 {
        let llb = self.lines[li].lb();
        let mut mask = 0u8;
        for st in &self.lines[li].combo.states {
            let (spe, spw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
            if count_pins(&spe, &spw) == 1 && count_layouts(st, self.ctx).saturating_mul(64) >= llb
            {
                mask |= pin_suit_mask(&spe, &spw);
            }
        }
        mask
    }

    /// Multiplier (`64` when opening an unpinned suit, `16` within an already-pinned suit) used to
    /// distinguish core peer 1-pin transfers from tail sliver transfers.
    #[inline]
    fn peer_1pin_core_mult(suit_mask: u8, pe: &[u16; 4], pw: &[u16; 4]) -> u128 {
        if (pin_suit_mask(pe, pw) & !suit_mask) != 0 {
            64
        } else {
            16
        }
    }

    /// True if `lines[li]` has at least one unswept core 1-pin proven on a peer line (or, when
    /// `include_queued` is true, queued from `li`'s own unpinned causal split).
    pub(super) fn has_unswept_core_1pin(&self, li: usize, include_queued: bool) -> bool {
        let target = &self.lines[li];
        let llb = target.lb();
        let sm = self.pinned_1pin_suit_mask(li);
        for (oi, other) in self.lines.iter().enumerate() {
            if oi == li {
                continue;
            }
            for st in &other.combo.states {
                let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                if count_pins(&pe, &pw) != 1 || target.swept_pins.contains_key(&(pe, pw)) {
                    continue;
                }
                let sw = count_layouts(st, self.ctx);
                let mult = Self::peer_1pin_core_mult(sm, &pe, &pw);
                if sw > 1
                    && sw.saturating_mul(mult) >= llb
                    && uncovered_weight_vs_combo(&self.root, self.ctx, st, &target.combo)
                        .saturating_mul(mult)
                        >= llb
                {
                    return true;
                }
            }
        }
        include_queued
            && target.queued_2pins.iter().any(|(&(qpe, qpw), &qw)| {
                qw.saturating_mul(16) >= llb
                    && !target.swept_pins.contains_key(&(qpe, qpw))
                    && count_pins(&qpe, &qpw) == 1
            })
    }

    /// Anytime Active-Pin Re-Sweep: periodically re-sweeps one of `bi`'s active pin
    /// families `(pe, pw)` at an escalating `2×` budget if uncovered shapes remain for `(pe, pw)`,
    /// harvesting residual shapes cleanly instead of leaving them buried behind heavy dead shapes.
    pub(super) fn try_resweep_line_active_pin(&mut self, bi: usize, conj_only: bool) {
        if !self.lines[bi].has_work() {
            return;
        }
        let base_floor = self.base_leaf_budget();
        let bucket_unit = ((base_floor / 8).saturating_mul(7)).max(1);
        // Pick the pin family for `lines[bi]` with the lowest `(tier, prev_b)` (breaking ties by
        // weight descending), excluding `u64::MAX` (100%-covered families):
        //   tier 0: active compact families (`n_pins <= 2`) in `combo.states`, unpinned `([0;4],[0;4])`,
        //           and unswept 1-pin families proven on peer lines (`prev_b == 0`).
        //   tier 1: previously swept compact families (`n_pins <= 2`) in `swept_pins` that had not
        //           yet merged at a lower budget (e.g. squeezes/2-pin chances needing 2× budget).
        //   tier 2: deep split states (`n_pins > 2`) for full anytime convergence.
        let mut best_fam: Option<(u8, u64, u128, [u16; 4], [u16; 4])> = None;
        let mut consider = |tier: u8, prev_b: u64, w: u128, pe: [u16; 4], pw: [u16; 4]| {
            if prev_b == u64::MAX {
                return;
            }
            // Active proven families (`tier == 0`) get a 2× priority lead over previously-empty
            // `swept_pins` (`tier == 1`), so a partially merged active family (e.g. at 800K) gets
            // promoted before empty 400K pins, while empty 400K pins still escalate smoothly once
            // active families reach 1.6M! Deep (`tier == 2`) stays behind compact (`tier <= 1`).
            // Bucket nearby initial budgets (e.g. 300K 2-pin vs 400K 1-pin) so heavy active
            // families (`w = 185K` at 400K) re-sweep ahead of tiny 300K families before both
            // advance to their 2× tier (800K -> 1.6M -> 3.2M).
            let eff_key = |t: u8, pb: u64| -> (bool, u64, u8) {
                let eff_b = if t == 1 { pb.saturating_mul(2) } else { pb };
                let bucket = if eff_b <= 3 {
                    eff_b
                } else {
                    2 + (64 - (eff_b / bucket_unit).max(1).leading_zeros()) as u64
                };
                (t >= 2, bucket, t)
            };
            if best_fam.as_ref().map_or(true, |bf| {
                let sk = eff_key(tier, prev_b);
                let bk = eff_key(bf.0, bf.1);
                sk < bk || (sk == bk && (w, pe, pw) > (bf.2, bf.3, bf.4))
            }) {
                best_fam = Some((tier, prev_b, w, pe, pw));
            }
        };
        let mut active_set: FastHashSet<([u16; 4], [u16; 4])> = FastHashSet::default();
        if !conj_only {
        for st in &self.lines[bi].combo.states {
            let n_fl: u32 = st.floating.iter().map(|m| m.count_ones()).sum();
            if n_fl == 0 {
                continue;
            }
            let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
            active_set.insert((pe, pw));
            let prev_b = self.lines[bi]
                .swept_pins
                .get(&(pe, pw))
                .copied()
                .unwrap_or(0);
            let n_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
            let tier = if n_pins <= 2 { 0 } else { 2 };
            let w = count_layouts(st, self.ctx);
            // If `bi`'s primary `1..=2`-pin core was only swept once at initial low budget and
            // still leaves > 3× its covered weight uncovered (e.g. a deep 1-pin/2-pin whose initial
            // sweep truncated on most shapes), deepen it once ahead of speculative queued 2-pins.
            let mut active_boosted = false;
            if tier == 0
                && n_pins >= 1
                && n_pins <= 2
                && prev_b > 0
                && prev_b <= base_floor
                && w.saturating_mul(2) >= self.lines[bi].lb()
            {
                let live_sh = self.root.valid_shapes.and_not(self.dead_shapes);
                let uncov = build_state_with_explicit_pins(&self.root, self.ctx, live_sh, &pe, &pw)
                    .map_or(0, |full| {
                        uncovered_weight_vs_combo(&self.root, self.ctx, &full, &self.lines[bi].combo)
                    });
                if uncov > w.saturating_mul(3) {
                    consider(0, 1, uncov, pe, pw);
                    active_boosted = true;
                }
            }
            if !active_boosted {
                consider(tier, prev_b, w, pe, pw);
            }
            // Defender E<->W mirror: if a proven compact `1..=2`-pin family's exact mirror
            // `(pw, pe)` has never been swept on `bi`, queue it immediately (e.g. `♥J9(W) -> ♥J9(E)`
            // or singleton `♣J(E) -> ♣J(W)` across symmetric two-way breaks).
            if n_pins >= 1
                && n_pins <= 2
                && (pe != pw)
                && !self.lines[bi].swept_pins.contains_key(&(pw, pe))
            {
                let first_lead = self.lines[bi].root_lead;
                let mir_dead = n_pins == 2 && {
                    let live_sh = self.root.valid_shapes.and_not(self.dead_shapes);
                    self.heaviest_uncovered_pin_shape(bi, live_sh, &pw, &pe)
                        .is_some_and(|(_, mst)| {
                            let si = mst.valid_shapes.iter_ones().next().unwrap_or(0);
                            apply_root_lead(&mst, self.ctx, first_lead)
                                .is_some_and(|ma| self.has_cached_dd_loss(first_lead, si, &ma))
                        })
                };
                consider(0, if mir_dead { 3 } else { 1 }, w, pw, pe);
            }
        }
        // Unpinned family `([0; 4], [0; 4])` is always an anytime re-sweep candidate: tier 0 when
        // unswept or already active in `combo`, tier 1 once swept empty (same 2× pacing as other
        // empty families so pure 1/2-pin contracts don't starve real pins behind empty 0-pin scans).
        let unpinned_prev_b = self.lines[bi]
            .swept_pins
            .get(&([0; 4], [0; 4]))
            .copied()
            .unwrap_or(0);
        let unpin_tier =
            if unpinned_prev_b == 0 || active_set.contains(&([0; 4], [0; 4])) {
                0
            } else {
                1
            };
        consider(unpin_tier, unpinned_prev_b, 0, [0; 4], [0; 4]);
        // Deterministic re-sweep of previously discovered compact (`1..=2` pin) families that
        // aborted at lower budgets (sorted deterministically so HashMap order never affects choice).
        let mut swept_compact: Vec<(([u16; 4], [u16; 4]), u64)> = self.lines[bi]
            .swept_pins
            .iter()
            .filter_map(|(&(pe, pw), &pb)| {
                if pb == u64::MAX || active_set.contains(&(pe, pw)) || (pe == [0; 4] && pw == [0; 4])
                {
                    return None;
                }
                let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                if np <= 2 { Some(((pe, pw), pb)) } else { None }
            })
            .collect();
        swept_compact.sort_unstable_by_key(|&((pe, pw), pb)| (pb, pe, pw));
        let bi_lead = self.lines[bi].root_lead;
        let bi_lb_now = self.lines[bi].lb();
        let bi_unforb = self.lines[bi].forbidden.is_empty();
        for ((pe, pw), pb) in swept_compact {
            let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
            // When an unforbidden dominant-1-pin line only probed its symmetric mirror `(pe, pw)`
            // once during initial spawn (`pb < base_floor`, with `allow_spawn = false`) and no
            // same-lead line yet covers `(pe, pw)`, schedule one spawn-enabled mirror sweep right
            // after initial 1/2-pin families (`tier = 0, prev_b = 2`) so two-way finesses/guesses
            // promptly materialize both symmetric branches instead of hiding behind 2-pin queues.
            if np == 1
                && bi_unforb
                && pe != pw
                && pb < base_floor
                && self.lines[bi].combo.states.iter().any(|s| {
                    count_layouts(s, self.ctx).saturating_mul(2) > bi_lb_now
                        && explicit_pins_relative_to_root(s, &self.root, self.ctx) == (pw, pe)
                })
                && !self.lines.iter().any(|ol| {
                    ol.root_lead == bi_lead
                        && ol.combo.states.iter().any(|os| {
                            explicit_pins_relative_to_root(os, &self.root, self.ctx) == (pe, pw)
                        })
                })
            {
                consider(0, 2, bi_lb_now, pe, pw);
                continue;
            }
            // Deterministic tie-break favoring 1-pin before 2-pin at equal `prev_b`.
            let w_tie = if np == 1 { 2 } else { 1 };
            consider(1, pb, w_tie, pe, pw);
        }
        // Also consider any 1-pin honor family (tier 0) — and, once `bi` already has multiple
        // states, any 2-pin honor family (tier 1, strictly after `bi`'s own 1-pin sweeps) —
        // already proven on any peer line that `bi` has not yet swept.
        let allow_peer_2pin = self.lines[bi].combo.states.len() >= 3;
        let bi_lb = self.lines[bi].lb();
        let bi_pinned_suits = self.pinned_1pin_suit_mask(bi);
        for (oi, other) in self.lines.iter().enumerate() {
            if oi == bi {
                continue;
            }
            for st in &other.combo.states {
                let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                let n_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                if n_pins == 0 || n_pins > 2 {
                    continue;
                }
                if self.lines[bi].swept_pins.contains_key(&(pe, pw)) {
                    continue;
                }
                let uncov =
                    uncovered_weight_vs_combo(&self.root, self.ctx, st, &self.lines[bi].combo);
                if uncov == 0
                    || (n_pins == 2 && !allow_peer_2pin && uncov.saturating_mul(8) < bi_lb.max(1))
                {
                    continue;
                }
                if n_pins == 1 {
                    // Substantial peer 1-pins (`>= 1/16` of `bi`'s LB, or `>= 1/64` when opening
                    // an entirely unpinned new suit on `bi` such as a 3rd-suit fallback finesse)
                    // sweep immediately at bucket 0; tiny sliver 1-pins run after `bi`'s primary
                    // `<= 800K` family completes its first escalation.
                    let mult = Self::peer_1pin_core_mult(bi_pinned_suits, &pe, &pw);
                    let p1_pb = if uncov.saturating_mul(mult) >= self.lines[bi].lb() {
                        0
                    } else {
                        3
                    };
                    consider(0, p1_pb, uncov, pe, pw);
                } else {
                    // Rank proven peer 2-pins right after `bi`'s initial 1-pin and mirror sweeps
                    // and ahead of empty `swept_pins` retries (`eff_key(1, 1) = (false, 2, 1)`).
                    consider(1, 1, uncov, pe, pw);
                }
            }
        }
        }
        // Also consider cross-suit conjunctions `A ∧ B` of two proven active families in `bi`
        // over disjoint suits (e.g. a 1-pin in suit s1 combined with a 1- or 2-pin in suit s2,
        // `|A| + |B| <= 3`) that have not yet been swept: harvests shapes where both independent
        // suit conditions are simultaneously required, using already-warm hints from `A` and `B`!
        let max_conj_pins = 3u32.saturating_add(sat_u32(self.step_count / 256));
        let max_part_pins = max_conj_pins.saturating_sub(1);
        let line_lb = self.lines[bi].lb();
        let mut active_small: Vec<(u128, u32, u8, u64, [u16; 4], [u16; 4])> = self.lines[bi]
            .combo
            .states
            .iter()
            .filter_map(|st| {
                let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                if np == 0 || np > max_part_pins {
                    return None;
                }
                let w = count_layouts(st, self.ctx);
                let min_div = if conj_only { 128u128 } else { 256u128 };
                if w <= 1 || w.saturating_mul(min_div) < line_lb {
                    return None;
                }
                let parent_b = self.lines[bi]
                    .swept_pins
                    .get(&(pe, pw))
                    .copied()
                    .unwrap_or(0);
                let mut smask = 0u8;
                for s in 0..4 {
                    if (pe[s] | pw[s]) != 0 {
                        smask |= 1u8 << s;
                    }
                }
                Some((w, np, smask, parent_b, pe, pw))
            })
            .collect();
        let own_small_len = active_small.len();
        // On conflict-constrained branches (`!forbidden.is_empty()`), a cross-suit 1-pin `B`
        // proven on a peer line (e.g. `♦K(E)` on the parent) may have no standalone shapes outside
        // `forbidden` yet still combine productively as `A ∧ B` with `bi`'s own active pins `A`!
        if !self.lines[bi].forbidden.is_empty() && own_small_len > 0 {
            for (oi, other) in self.lines.iter().enumerate() {
                if oi == bi {
                    continue;
                }
                for st in &other.combo.states {
                    let (pe, pw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
                    let np: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
                    if np != 1 {
                        continue;
                    }
                    let w = count_layouts(st, self.ctx);
                    if w <= 1 || w.saturating_mul(128) < line_lb {
                        continue;
                    }
                    if active_small.iter().any(|x| x.4 == pe && x.5 == pw) {
                        continue;
                    }
                    let parent_b = other.swept_pins.get(&(pe, pw)).copied().unwrap_or(0);
                    let mut smask = 0u8;
                    for s in 0..4 {
                        if (pe[s] | pw[s]) != 0 {
                            smask |= 1u8 << s;
                        }
                    }
                    active_small.push((w, 1, smask, parent_b, pe, pw));
                }
            }
        }
        for i in 0..own_small_len {
            for j in (i + 1)..active_small.len() {
                let (wi, npi, smi, pbi, pei, pwi) = active_small[i];
                let (wj, npj, smj, pbj, pej, pwj) = active_small[j];
                if npi + npj > max_conj_pins || (smi & smj) != 0 {
                    continue;
                }
                let cpe = [
                    pei[0] | pej[0],
                    pei[1] | pej[1],
                    pei[2] | pej[2],
                    pei[3] | pej[3],
                ];
                let cpw = [
                    pwi[0] | pwj[0],
                    pwi[1] | pwj[1],
                    pwi[2] | pwj[2],
                    pwi[3] | pwj[3],
                ];
                let score_w = wi.min(wj);
                if let Some(&prev_cb) = self.lines[bi].swept_pins.get(&(cpe, cpw)) {
                    // If either parent family `A` or `B` has since been expanded at a higher
                    // budget (e.g. a secondary suit-break finesse unlocked `B`'s hints), re-sweep
                    // `A ∧ B` promptly at escalating `2 * prev_cb`!
                    let max_pb = pbi.max(pbj);
                    if prev_cb != u64::MAX
                        && npi + npj <= 3
                        && max_pb > prev_cb
                        && max_pb != u64::MAX
                    {
                        consider(0, prev_cb, score_w, cpe, cpw);
                    }
                } else {
                    let conj_tier = if npi + npj <= 3 { 0 } else { 1 };
                    let conj_pb = if npi + npj <= 2 { 1 } else { 2 };
                    consider(conj_tier, conj_pb, score_w, cpe, cpw);
                }
                // Exact Boolean fallback conjunctions `¬A ∧ B` and `A ∧ ¬B` for distinct-suit
                // 1-pins (`A ∨ B = A ⊔ (¬A ∧ B)`): when a major primary 1-pin `A` fails (`¬A`
                // swaps East <-> West), conditioning `B` on `¬A` eliminates `A`'s floating honor
                // and harvests disjoint second-chance shapes at half the search depth.
                let min_neg_div = 32u128.saturating_add((self.step_count / 128) as u128);
                if npi == 1 && npj == 1 && j < own_small_len {
                    if wi.saturating_mul(12) >= line_lb
                        && wi.saturating_mul(min_neg_div) >= self.total_layouts
                    {
                        let npe = [
                            pwi[0] | pej[0],
                            pwi[1] | pej[1],
                            pwi[2] | pej[2],
                            pwi[3] | pej[3],
                        ];
                        let npw = [
                            pei[0] | pwj[0],
                            pei[1] | pwj[1],
                            pei[2] | pwj[2],
                            pei[3] | pwj[3],
                        ];
                        if !self.lines[bi].swept_pins.contains_key(&(npe, npw)) {
                            consider(0, 2, score_w, npe, npw);
                        }
                    }
                    if wj.saturating_mul(12) >= line_lb
                        && wj.saturating_mul(min_neg_div) >= self.total_layouts
                    {
                        let npe = [
                            pei[0] | pwj[0],
                            pei[1] | pwj[1],
                            pei[2] | pwj[2],
                            pei[3] | pwj[3],
                        ];
                        let npw = [
                            pwi[0] | pej[0],
                            pwi[1] | pej[1],
                            pwi[2] | pej[2],
                            pwi[3] | pej[3],
                        ];
                        if !self.lines[bi].swept_pins.contains_key(&(npe, npw)) {
                            consider(0, 2, score_w, npe, npw);
                        }
                    }
                }
            }
        }
        // Promote queued causal/Boolean 2-pin refinements (strictly after `prev_b == 0` unswept
        // peer 1-pins, competing purely by uncovered weight against `prev_b == 1` conjunctions).
        let queued: Vec<(([u16; 4], [u16; 4]), u128)> = self.lines[bi]
            .queued_2pins
            .iter()
            .filter_map(|(&p, &w2)| {
                if !self.lines[bi].swept_pins.contains_key(&p) && w2 > 0 {
                    Some((p, w2))
                } else {
                    None
                }
            })
            .collect();
        for ((pe2, pw2), w2) in queued {
            let q_np: u32 = pe2.iter().chain(pw2.iter()).map(|m| m.count_ones()).sum();
            // Queued causal 1-pins (discovered from mixed non-winning breaks of an unpinned sweep,
            // e.g. a fallback side-suit finesse or doubleton honor drop on `4-2`) promote at top
            // `prev_b == 0` when substantial (`>= 1/16` of `line_lb`), or `prev_b == 3` when tiny;
            // 2-pins promote at `prev_b == 1` (`prev_b == 3` when tiny).
            let q_pb = if w2.saturating_mul(16) < line_lb {
                3
            } else if q_np <= 1 {
                0
            } else if q_np == 2 {
                1
            } else {
                2
            };
            consider(0, q_pb, w2, pe2, pw2);
        }
        if let Some((_, prev_b, cand_w, pe, pw)) = best_fam {
            let was_queued_2pin = self.lines[bi].queued_2pins.remove(&(pe, pw)).is_some();
            let purely_unpinned = self.lines[bi].combo.states.len() == 1
                && explicit_pins_relative_to_root(
                    &self.lines[bi].combo.states[0],
                    &self.root,
                    self.ctx,
                ) == ([0; 4], [0; 4]);
            let min_unpin_steps = if purely_unpinned {
                if !self.lines[bi].forbidden.is_empty() || Some(bi) != self.best_line_idx() {
                    0
                } else {
                    2
                }
            } else {
                16
            };
            if self.lines[bi].combo.states.len() <= 1
                && pe == [0; 4]
                && pw == [0; 4]
                && prev_b > 0
                && self.lines[bi].steps_taken < min_unpin_steps
            {
                return;
            }
            let is_challenger = Some(bi) != self.best_line_idx();
            let step_prog = if is_challenger {
                // Distinct-lead challengers expand via challenger resweep ticks without consuming
                // incumbent residual steps (`steps_taken == 0`), so advance their escalation cap
                // smoothly with `challenger_resweep_ticks` to prevent a fixed `2 * base_floor` stall.
                (self.lines[bi].steps_taken / 8).max(self.sched.challenger_resweep_ticks / 6)
            } else {
                self.lines[bi].steps_taken / 8
            };
            let pace_mult = (2u64).saturating_add(step_prog);
            if prev_b > base_floor.saturating_mul(pace_mult) {
                return;
            }
            let real_prev = self.lines[bi].swept_pins.get(&(pe, pw)).copied().unwrap_or(0);
            let eff_prev = if prev_b <= 3 && real_prev > 0 {
                real_prev
            } else {
                prev_b
            };
            let next_b = if eff_prev <= 3 {
                // Fresh unswept family (peer 1-pin, mirror, cross-suit conjunction, or queued
                // 2-pin): harvest quickly at `base_floor` first, doubling smoothly (`800K -> 1.6M
                // -> 3.2M -> ...`) on subsequent anytime re-sweeps.
                base_floor
            } else {
                eff_prev
                    .max(base_floor)
                    .saturating_mul(2)
                    .min(u64::MAX / 2)
            };
            let is_dom_mirror_1pin = count_pins(&pe, &pw) == 1
                && pe != pw
                && self.lines[bi].combo.states.iter().any(|s| {
                    count_layouts(s, self.ctx).saturating_mul(2) > self.lines[bi].lb()
                        && explicit_pins_relative_to_root(s, &self.root, self.ctx) == (pw, pe)
                });
            let allow_resweep_spawn = (was_queued_2pin
                && cand_w.saturating_mul(4) >= self.lines[bi].lb().max(1))
                || (count_pins(&pe, &pw) == 1
                    && self.lines[bi].forbidden.is_empty()
                    && (is_dom_mirror_1pin
                        || (self.lines[bi].combo.states.len() == 1
                            && cand_w.saturating_mul(4) >= self.lines[bi].lb().max(1))))
                || {
                    // When an unforbidden low-coverage line (`< 1/16`) already set
                    // `has_vc_unmergeable` on a `>= 3`-pin bootstrap sliver, in-place supersede is
                    // disallowed (to keep `UB` strictly monotonic); allow forking a clean `<= 2`-pin
                    // core branch instead so primary 1/2-pin families are never trapped behind it.
                    let n_pe = count_pins(&pe, &pw);
                    let cur_lb = self.lines[bi].lb();
                    n_pe == 2
                        && self.lines[bi].has_vc_unmergeable
                        && self.lines[bi].forbidden.is_empty()
                        && cur_lb.saturating_mul(16) < self.total_layouts
                        && cand_w > cur_lb.saturating_mul(2)
                        && self.lines[bi].combo.states.iter().any(|s| {
                            let (se, sw) = explicit_pins_relative_to_root(s, &self.root, self.ctx);
                            count_pins(&se, &sw) > n_pe.max(1)
                        })
                };
            self.sweep_pin_with_hints(bi, pe, pw, next_b, false, allow_resweep_spawn, true);
        }
    }


    pub(super) fn sweep_pin_with_hints(
        &mut self,
        idx: usize,
        pe: [u16; 4],
        pw: [u16; 4],
        budget: u64,
        force: bool,
        allow_spawn: bool,
        warm_if_miss: bool,
    ) {
        if !force
            && self.lines[idx]
                .swept_pins
                .get(&(pe, pw))
                .is_some_and(|&prev_b| prev_b >= budget)
        {
            return;
        }
        if warm_if_miss {
            self.lines[idx]
                .swept_pins
                .entry((pe, pw))
                .and_modify(|b| *b = (*b).max(budget))
                .or_insert(budget);
        }
        self.solver.apply_hint_overlay(&self.lines[idx].hint_overlay);
        self.solver.clear_hint_write_log();
        let first_lead = self.lines[idx].root_lead;
        let root_eff = match first_lead {
            Some(c0) => match self.root.apply_move(self.ctx, c0) {
                Some(ra) => ra,
                None => return,
            },
            None => self.root,
        };

        // Collect all uncovered shapes for `(pe, pw)` strictly outside `forbidden` (`D`).
        let mut cands: Vec<(u32, u128, State, State)> = Vec::new();
        for sidx in self.root.valid_shapes.iter_ones() {
            if self.dead_shapes.contains(sidx) {
                continue;
            }
            let mut one_sh = ShapeSet::EMPTY;
            one_sh.set(sidx);
            let Some(sh_st) =
                build_state_with_explicit_pins(&self.root, self.ctx, one_sh, &pe, &pw)
            else {
                continue;
            };
            for piece_st in self.subtract_forbidden(&sh_st, &self.lines[idx].forbidden) {
                let uncov = uncovered_weight_vs_combo(
                    &self.root,
                    self.ctx,
                    &piece_st,
                    &self.lines[idx].combo,
                );
                if uncov == 0 {
                    continue;
                }
                let probe = match first_lead {
                    Some(c0) => match piece_st.apply_move(self.ctx, c0) {
                        Some(sa) => sa,
                        None => continue,
                    },
                    None => piece_st,
                };
                let n_fl: u32 = probe.floating.iter().map(|m| m.count_ones()).sum();
                cands.push((n_fl, uncov, piece_st, probe));
            }
        }
        if cands.is_empty() {
            self.lines[idx].swept_pins.insert((pe, pw), u64::MAX);
            return;
        }

        let swept_n_pins: u32 = pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum();
        let max_spawn_pins = 2u32.saturating_add(sat_u32(budget / 1_000_000));
        let allow_spawn = allow_spawn && swept_n_pins <= max_spawn_pins;

        // Phase A: fast concrete DD pre-filter (with O(1) cached loss lookup across all pin
        // families!) BEFORE running 1-shape `can_make_following_hints`. Any shape with a proven
        // concrete DD-losing layout can NEVER be 100% SD-winnable, saving millions of wasted
        // symbolic nodes on dead/mixed shapes!
        // Smoothly escalating per-shape Phase A hint-verification budget: shapes already matching
        // `hint_tt` verify in a few hundred to ~20K nodes (branching factor 1), while unhinted
        // shapes fail fast to the single joint warm probe instead of repeating multi-hundred-K
        // unguided searches across 200 shapes (critical for single-core mobile speed).
        // Smoothly escalating per-shape Phase A hint-verification budget (`budget / 8`, zero step
        // cliffs): shapes matching `hint_tt` verify fast (branching factor 1), unhinted shapes fail
        // fast to the joint warm probe on mobile, and `800K -> 1.6M -> 3.2M` anytime re-sweeps
        // automatically widen to `100K -> 200K -> 400K` to sweep every remaining corner shape.
        let guided_a_b = if budget >= 800_000 {
            budget / 4
        } else {
            (budget / 8).max(60_000)
        };
        // Anytime sequential Phase A budgets:
        // - `phase_a_fail_cap` charges only failed/aborted searches (`3 * budget -> ∞`), so a
        //   winning streak across compatible shapes runs unimpeded while dead sweeps fail fast.
        // - `zero_win_cap` (`2 + budget / 1.2M -> ∞`) provides blame-free suit-length failure
        //   dampening: once a suit length `(s, len)` has failed `zero_win_cap` times with zero
        //   wins, redundant shapes carrying `(s, len)` (and no untested `(s2, len2)`) skip full
        //   search (still running the O(1) strict-hint pass) and defer to re-sweeps/warm.
        // Anytime Phase A failed-search budgets (all scale linearly to ∞ with `budget`; winning
        // searches and O(1) strict-hint hits charge zero):
        // - `phase_a_cold_cap` bounds mismatched hint scanning before any shape matches `hint_tt`
        //   (handing off rapidly to joint warming or terminating dead hint-only probes).
        // - `phase_a_fail_cap` opens wider once `any_pa_win` confirms `hint_tt` fits this family.
        // - `zero_win_cap` / `iso_fail_cap` provide blame-free suit-length failure dampening.
        let phase_a_fail_cap = if warm_if_miss {
            budget.saturating_mul(3)
        } else {
            budget.saturating_mul(3) / 2
        };
        let phase_a_cold_cap = if warm_if_miss {
            budget.saturating_mul(2)
        } else {
            (budget.saturating_mul(3)) / 4
        };
        let zero_win_cap = 3u16.saturating_add((budget / 800_000).min(1_000) as u16);
        let iso_fail_cap = 1u16.saturating_add((budget / 1_200_000).min(1_000) as u16);
        let phase_a_b = if warm_if_miss && self.lines[idx].hint_overlay.is_empty() {
            // Brand-new line with an empty hint table: skip repeated unguided single-shape searches
            // in Phase A (still running the fast DD pre-filter!), warm once on the heaviest shape,
            // and harvest all remaining shapes in a single guided pass.
            0
        } else {
            guided_a_b
        };
        let mut winners: Vec<State> = Vec::new();
        let mut non_winners: Vec<(u32, u128, State, State)> = Vec::new();
        let mut mixed_1pin_for_2pin: Vec<(u128, State, State)> = Vec::new();
        let mut win_weight = 0u128;
        let mut total_cand_weight = 0u128;
        let mut to_check: Vec<(u32, u128, State, State)> = Vec::with_capacity(cands.len());
        for &(n_fl, uncov, sh_st, probe) in &cands {
            total_cand_weight = total_cand_weight.saturating_add(uncov);
            let sidx = sh_st.valid_shapes.iter_ones().next().unwrap_or(0);
            // 1. O(1) cached concrete DD-loss check: does any previously discovered DD-losing
            //    layout for `(first_lead, sidx)` satisfy `probe`'s pins?
            if self.has_cached_dd_loss(first_lead, sidx, &probe) {
                if swept_n_pins <= 1 {
                    mixed_1pin_for_2pin.push((uncov, sh_st, probe));
                }
                continue;
            }
            to_check.push((n_fl, uncov, sh_st, probe));
        }
        // Order deterministically by descending layout weight (`cands` is ordered by `sidx`).
        to_check.sort_by_key(|item| std::cmp::Reverse(item.1));

        #[cfg(not(target_arch = "wasm32"))]
        let mut ran_parallel = false;
        #[cfg(not(target_arch = "wasm32"))]
        if to_check.len() >= 4 && parallel_phase_a::is_parallel() {
            ran_parallel = true;
            // Deterministic wave-batched parallel Phase A:
            //   1. Main-thread O(1) read-only strict-hint sweep certifies all already-hinted
            //      shapes before and after every hint-extending wave (~0.01ms/shape).
            //   2. Fixed `WAVE_SIZE` batches (thread-count-independent = 100% deterministic) run
            //      DD pre-filter + hint-guided search in parallel, applying the exact same anytime
            //      `phase_a_fail_cap` and blame-free cold-suit-length dampening as sequential mode
            //      while propagating wave-1 hint discoveries into wave 2+ with zero clobbering.
            let dd_abort_cap = 4u32.saturating_add(sat_u32(budget / 1_600_000));
            let mut pa_fail_nodes = 0u64;
            let mut dd_aborts = 0u32;
            let mut dd_kills = 0u32;
            let mut any_pa_win = false;
            let mut sl_wins = [[0u16; 14]; 4];
            let mut sl_fails = [[0u16; 14]; 4];
            let mut sl_iso_fails = [[0u16; 14]; 4];
            for cst in &self.lines[idx].combo.states {
                let (cpe, cpw) = explicit_pins_relative_to_root(cst, &self.root, self.ctx);
                if cpe == pe && cpw == pw {
                    any_pa_win = true;
                    for csi in cst.valid_shapes.iter_ones() {
                        let csh = self.ctx.shapes[csi];
                        for s in 0..4 {
                            sl_wins[s][csh[s] as usize] =
                                sl_wins[s][csh[s] as usize].saturating_add(1);
                        }
                    }
                }
            }
            let has_hints = !self.solver.hint_tt_is_empty();
            let mut hints_dirty = true;
            let mut strict_dirty = true;
            let mut strict_base = 0usize;
            let mut strict_cache: Vec<bool> = Vec::new();
            let mut active_hints: Vec<(u64, Card)> = Vec::new();
            let mut hint_epoch = 0u64;
            let mut wave: Vec<(u32, u128, State, State)> =
                Vec::with_capacity(parallel_phase_a::WAVE_SIZE);
            let mut cursor = 0usize;
            while cursor < to_check.len() {
                if strict_dirty && phase_a_b > 0 && has_hints {
                    strict_dirty = false;
                    strict_base = cursor;
                    strict_cache = if to_check.len() - cursor >= 16 {
                        parallel_phase_a::run_strict_hints_batch(
                            &to_check[cursor..],
                            self.ctx,
                            self.target,
                            &self.solver,
                            4_096,
                        )
                    } else {
                        Vec::new()
                    };
                }
                wave.clear();
                while cursor < to_check.len() && wave.len() < parallel_phase_a::WAVE_SIZE {
                    let pos = cursor;
                    let item @ (n_fl, uncov, sh_st, probe) = to_check[pos];
                    cursor += 1;
                    let sidx = sh_st.valid_shapes.iter_ones().next().unwrap_or(0);
                    let sh = self.ctx.shapes[sidx];
                    let strict_ok = if phase_a_b == 0 || !has_hints {
                        false
                    } else if !strict_cache.is_empty() {
                        strict_cache[pos - strict_base]
                    } else {
                        crate::exact_sd::can_make_union_strict_hints_with_hull(
                            std::slice::from_ref(&probe),
                            probe.valid_shapes,
                            self.ctx,
                            self.target,
                            &self.solver,
                            4_096,
                        )
                        .0
                    };
                    if strict_ok {
                        any_pa_win = true;
                        for s in 0..4 {
                            sl_wins[s][sh[s] as usize] =
                                sl_wins[s][sh[s] as usize].saturating_add(1);
                        }
                        winners.push(sh_st);
                        win_weight = win_weight.saturating_add(uncov);
                        continue;
                    }
                    let eff_pa_cap = if any_pa_win || phase_a_b == 0 {
                        phase_a_fail_cap
                    } else {
                        phase_a_cold_cap
                    };
                    if pa_fail_nodes >= eff_pa_cap {
                        non_winners.push((n_fl, uncov, sh_st, probe));
                        continue;
                    }
                    let has_cold_len = (0..4).any(|s| {
                        let l = sh[s] as usize;
                        sl_wins[s][l] == 0
                            && (sl_fails[s][l] >= zero_win_cap
                                || sl_iso_fails[s][l] >= iso_fail_cap)
                    });
                    let has_untested_len = !any_pa_win
                        && (0..4).any(|s| {
                            let l = sh[s] as usize;
                            sl_wins[s][l] == 0 && sl_fails[s][l] == 0
                        });
                    if phase_a_b > 0 && has_cold_len && !has_untested_len {
                        non_winners.push((n_fl, uncov, sh_st, probe));
                        continue;
                    }
                    wave.push(item);
                }
                if wave.is_empty() {
                    break;
                }
                if phase_a_b > 0 && hints_dirty {
                    active_hints = self.solver.active_hint_entries();
                    hint_epoch = parallel_phase_a::next_hint_epoch();
                    hints_dirty = false;
                }
                let run_dd = dd_kills > 0 || dd_aborts < dd_abort_cap;
                if phase_a_b == 0 && !run_dd {
                    for &item in &wave {
                        non_winners.push(item);
                    }
                    continue;
                }
                let outcomes = parallel_phase_a::run_phase_a(
                    &wave,
                    self.ctx,
                    self.target,
                    phase_a_b,
                    swept_n_pins <= 1,
                    run_dd,
                    &active_hints,
                    hint_epoch,
                );
                for (&(n_fl, uncov, sh_st, probe), outcome) in wave.iter().zip(outcomes) {
                    let sidx = sh_st.valid_shapes.iter_ones().next().unwrap_or(0);
                    let sh = self.ctx.shapes[sidx];
                    match outcome {
                        parallel_phase_a::PhaseAOutcome::DdLoss(lw, dd_n) => {
                            dd_kills += 1;
                            pa_fail_nodes = pa_fail_nodes.saturating_add(dd_n / 4);
                            self.record_dd_loss_witness(first_lead, sidx, lw);
                            if swept_n_pins <= 1 {
                                mixed_1pin_for_2pin.push((uncov, sh_st, probe));
                            }
                        }
                        parallel_phase_a::PhaseAOutcome::Win => {
                            any_pa_win = true;
                            for s in 0..4 {
                                sl_wins[s][sh[s] as usize] =
                                    sl_wins[s][sh[s] as usize].saturating_add(1);
                            }
                            winners.push(sh_st);
                            win_weight = win_weight.saturating_add(uncov);
                        }
                        parallel_phase_a::PhaseAOutcome::NonWin(used, dd_ab_n) => {
                            if dd_ab_n > 0 {
                                dd_aborts += 1;
                                pa_fail_nodes = pa_fail_nodes.saturating_add(dd_ab_n / 2);
                            }
                            pa_fail_nodes = pa_fail_nodes.saturating_add(used);
                            if phase_a_b > 0 {
                                let mut non_hot_cnt = 0u8;
                                let mut last_non_hot = 0usize;
                                for s in 0..4 {
                                    if sl_wins[s][sh[s] as usize] == 0 {
                                        non_hot_cnt += 1;
                                        last_non_hot = s;
                                    }
                                }
                                if any_pa_win && non_hot_cnt == 1 {
                                    let li = sh[last_non_hot] as usize;
                                    sl_iso_fails[last_non_hot][li] =
                                        sl_iso_fails[last_non_hot][li].saturating_add(1);
                                }
                                let mut cold_s = [false; 4];
                                for s in 0..4 {
                                    let l = sh[s] as usize;
                                    cold_s[s] = sl_wins[s][l] == 0
                                        && (sl_fails[s][l] >= zero_win_cap
                                            || sl_iso_fails[s][l] >= iso_fail_cap);
                                }
                                for s in 0..4 {
                                    if !(0..4).any(|s2| s2 != s && cold_s[s2]) {
                                        let l = sh[s] as usize;
                                        sl_fails[s][l] = sl_fails[s][l].saturating_add(1);
                                    }
                                }
                            }
                            non_winners.push((n_fl, uncov, sh_st, probe));
                        }
                    }
                }
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        let run_seq = !ran_parallel;
        #[cfg(target_arch = "wasm32")]
        let run_seq = true;

        if run_seq {
            let mut has_hints = !self.solver.hint_tt_is_empty();
            let mut pa_fail_nodes = 0u64;
            let mut dd_aborts = 0u32;
            let mut dd_kills = 0u32;
            let mut any_pa_win = false;
            let mut sl_wins = [[0u16; 14]; 4];
            let mut sl_fails = [[0u16; 14]; 4];
            let mut sl_iso_fails = [[0u16; 14]; 4];
            // Seed baseline hot lengths from the line's existing unpinned/same-pin seed shape (if any)
            // so isolated single-suit deviations (e.g. changing only 1 of 4 suit lengths from a known
            // winner and failing) fail fast in `iso_fail_cap` probes instead of scanning all 200 shapes.
            for cst in &self.lines[idx].combo.states {
                let (cpe, cpw) = explicit_pins_relative_to_root(cst, &self.root, self.ctx);
                if cpe == pe && cpw == pw {
                    any_pa_win = true;
                    for csi in cst.valid_shapes.iter_ones() {
                        let csh = self.ctx.shapes[csi];
                        for s in 0..4 {
                            sl_wins[s][csh[s] as usize] =
                                sl_wins[s][csh[s] as usize].saturating_add(1);
                        }
                    }
                }
            }
            for &(n_fl, uncov, sh_st, probe) in &to_check {
                let sidx = sh_st.valid_shapes.iter_ones().next().unwrap_or(0);
                let sh = self.ctx.shapes[sidx];
                // Fast read-only strict-hint check (~0.01ms): runs on ALL shapes (even past
                // `phase_a_fail_cap`), certifying every already-hinted shape with zero DD cost.
                if phase_a_b > 0
                    && has_hints
                    && crate::exact_sd::can_make_union_strict_hints_with_hull(
                        std::slice::from_ref(&probe),
                        probe.valid_shapes,
                        self.ctx,
                        self.target,
                        &self.solver,
                        4_096,
                    )
                    .0
                {
                    any_pa_win = true;
                    for s in 0..4 {
                        sl_wins[s][sh[s] as usize] = sl_wins[s][sh[s] as usize].saturating_add(1);
                    }
                    winners.push(sh_st);
                    win_weight = win_weight.saturating_add(uncov);
                    continue;
                }
                let eff_pa_cap = if any_pa_win || phase_a_b == 0 {
                    phase_a_fail_cap
                } else {
                    phase_a_cold_cap
                };
                if pa_fail_nodes >= eff_pa_cap {
                    non_winners.push((n_fl, uncov, sh_st, probe));
                    continue;
                }
                let has_cold_len = (0..4).any(|s| {
                    let l = sh[s] as usize;
                    sl_wins[s][l] == 0
                        && (sl_fails[s][l] >= zero_win_cap || sl_iso_fails[s][l] >= iso_fail_cap)
                });
                let has_untested_len = !any_pa_win
                    && (0..4).any(|s| {
                        let l = sh[s] as usize;
                        sl_wins[s][l] == 0 && sl_fails[s][l] == 0
                    });
                if phase_a_b > 0 && has_cold_len && !has_untested_len {
                    non_winners.push((n_fl, uncov, sh_st, probe));
                    continue;
                }
                // Adaptive DD filter: bail out for the rest of this sweep once `dd_abort_cap`
                // consecutive probes aborted with zero losses, escalating smoothly with `budget`.
                let dd_abort_cap = 4u32.saturating_add(sat_u32(budget / 1_600_000));
                if dd_kills > 0 || dd_aborts < dd_abort_cap {
                    let (dd_loss, dd_nodes, dd_ab) = phase_a_dd_loss(
                        &mut self.dd_concrete,
                        &probe,
                        self.ctx,
                        self.target,
                        n_fl,
                        phase_a_b,
                        swept_n_pins <= 1,
                    );
                    if let Some(lw) = dd_loss {
                        dd_kills += 1;
                        pa_fail_nodes = pa_fail_nodes.saturating_add(dd_nodes / 4);
                        self.record_dd_loss_witness(first_lead, sidx, lw);
                        if swept_n_pins <= 1 {
                            mixed_1pin_for_2pin.push((uncov, sh_st, probe));
                        }
                        continue;
                    }
                    if dd_ab {
                        dd_aborts += 1;
                        pa_fail_nodes = pa_fail_nodes.saturating_add(dd_nodes / 2);
                    }
                }
                if phase_a_b == 0 || pa_fail_nodes >= eff_pa_cap {
                    non_winners.push((n_fl, uncov, sh_st, probe));
                    continue;
                }
                // Give 2× guided budget when all 4 suit lengths of `sh` have already won in this
                // sweep (very high win rate; harvests the remaining 2-4 shapes of a winning suit
                // break on the first pass without paying extra on speculative shapes).
                let all_hot = any_pa_win && (0..4).all(|s| sl_wins[s][sh[s] as usize] > 0);
                let eff_pa_b = if all_hot {
                    phase_a_b.saturating_mul(2)
                } else {
                    phase_a_b
                };
                let pa_tx = self.solver.begin_hint_tx();
                self.solver.reset_search_limits(Some(eff_pa_b));
                let pa_ok = self
                    .solver
                    .can_make_following_hints(&probe, self.ctx, self.target);
                let used = self.solver.nodes();
                self.solver.finish_hint_tx(pa_tx, pa_ok);
                if pa_ok {
                    has_hints = true;
                    any_pa_win = true;
                    for s in 0..4 {
                        sl_wins[s][sh[s] as usize] = sl_wins[s][sh[s] as usize].saturating_add(1);
                    }
                    winners.push(sh_st);
                    win_weight = win_weight.saturating_add(uncov);
                } else {
                    pa_fail_nodes = pa_fail_nodes.saturating_add(used);
                    if any_pa_win {
                        record_suit_len_fail(
                            sh,
                            &sl_wins,
                            &mut sl_fails,
                            &mut sl_iso_fails,
                            zero_win_cap,
                            iso_fail_cap,
                        );
                    } else {
                        let mut cold_s = [false; 4];
                        for s in 0..4 {
                            let l = sh[s] as usize;
                            cold_s[s] = sl_wins[s][l] == 0 && sl_fails[s][l] >= zero_win_cap;
                        }
                        for s in 0..4 {
                            if !(0..4).any(|s2| s2 != s && cold_s[s2]) {
                                let l = sh[s] as usize;
                                sl_fails[s][l] = sl_fails[s][l].saturating_add(1);
                            }
                        }
                    }
                    non_winners.push((n_fl, uncov, sh_st, probe));
                }
            }
        }

        // Prepare `base_eff` for joint union verification.
        let mut base_eff: Vec<State> = self.lines[idx]
            .combo
            .states
            .iter()
            .filter_map(|s| match first_lead {
                Some(c0) => s.apply_move(self.ctx, c0),
                None => Some(*s),
            })
            .collect();

        // If `hint_tt` missed most of the uncovered weight for `(pe, pw)` (e.g. Phase A only
        // caught a tiny freak void shape), warm `hint_tt` JOINTLY using a compact Core Representative
        // (1 heaviest shape per existing pin family in `combo.states`, up to 3 families, + `probe`),
        // which solves in ~20-100ms while preserving ALL existing families in `hint_tt`!
        let mut incompat_seed: Option<State> = None;
        let mut incompat_seed_w: u128 = 0;
        let mut core0_upgrade_seed: Option<State> = None;
        let mut core0_upgrade_w: u128 = 0;
        let warmed_joint = win_weight.saturating_mul(4) >= total_cand_weight;
        let mut found_new_warm = false;
        let mut discovered_2pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
        let mut non_winners_copy_for_2pin: Vec<(u128, State, State)> = if swept_n_pins <= 1 {
            let mut v: Vec<(u128, State, State)> = non_winners
                .iter()
                .map(|&(_, u, s, p)| (u, s, p))
                .collect();
            v.extend(mixed_1pin_for_2pin);
            v
        } else {
            Vec::new()
        };
        // Fast initial harvest: when a first-pass sequential sweep (`budget <= 600K`) already
        // picked up a meaningful family directly from `hint_tt` (`>= 1/32` of candidate weight;
        // `>= 1/2` when sweeping a major 1-pin onto a `<= 1`-state base, so e.g. a primary finesse
        // alongside an unpinned 3-3 break runs its joint MRV warm instead of stopping at minor
        // overlap shapes), merge immediately and let anytime re-sweeps warm the tail.
        let skip_warm_mult: u128 = if base_eff.len() <= 1
            && swept_n_pins == 1
            && total_cand_weight.saturating_mul(8) >= self.total_layouts
        {
            2
        } else {
            32
        };
        let skip_initial_warm = budget <= 600_000
            && !winners.is_empty()
            && win_weight.saturating_mul(skip_warm_mult) >= total_cand_weight;
        if warm_if_miss && !warmed_joint && !skip_initial_warm && !non_winners.is_empty() {
            // Pick 1 heaviest shape from the top-k heaviest existing pin families in `combo.states`,
            // where `k` scales anytime with `budget`.
            let max_core_fams = 3usize.saturating_add(sat_usize(budget / 1_000_000));
            let mut ranked_fams: Vec<(u128, usize)> = self.lines[idx]
                .combo
                .states
                .iter()
                .enumerate()
                .filter_map(|(fi, s)| {
                    let w = count_layouts(s, self.ctx);
                    if w > 1 { Some((w, fi)) } else { None }
                })
                .collect();
            ranked_fams.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut core_reps: Vec<State> = Vec::new();
            for &(_, fi) in ranked_fams.iter().take(max_core_fams) {
                let s_fam = &self.lines[idx].combo.states[fi];
                let (f_pe, f_pw) = explicit_pins_relative_to_root(s_fam, &self.root, self.ctx);
                if let Some((_, rep_after)) = s_fam
                    .valid_shapes
                    .iter_ones()
                    .filter_map(|si| {
                        let mut one_sh = ShapeSet::EMPTY;
                        one_sh.set(si);
                        let one_st = build_state_with_explicit_pins(
                            &self.root, self.ctx, one_sh, &f_pe, &f_pw,
                        )?;
                        let w = count_layouts(&one_st, self.ctx);
                        let after = match first_lead {
                            Some(c0) => one_st.apply_move(self.ctx, c0)?,
                            None => one_st,
                        };
                        Some((w, after))
                    })
                    .max_by_key(|&(w, _)| w)
                {
                    core_reps.push(rep_after);
                }
            }
            let per_probe_b = budget.max(300_000);
            let mut spent = 0u64;
            // When Phase A already harvested a substantial compatible family directly from
            // `hint_tt`, keep initial sweeps (`<= 800K`) crisp (1× probe budget to check any
            // missed secondary regime) and open full `2..3×` probing on escalated re-sweeps and
            // cold families.
            let warm_mult = if (!winners.is_empty()
                && budget <= 800_000
                && win_weight.saturating_mul(skip_warm_mult) >= total_cand_weight)
                || (swept_n_pins >= 2
                    && budget <= 600_000
                    && self.lines[idx].lb().saturating_mul(8) >= self.total_layouts)
            {
                1
            } else if swept_n_pins >= 2 || (winners.is_empty() && budget <= 600_000) {
                2
            } else {
                3
            };
            let total_warm_b = per_probe_b.saturating_mul(warm_mult);
            let mut failed_len_mask = [0u16; 4];
            let mut total_fails = 0usize;
            let diversify_after = if swept_n_pins >= 1 { 1 } else { 2 };
            let mut remaining = non_winners;
            while !remaining.is_empty()
                && spent < total_warm_b
                && win_weight.saturating_mul(4) < total_cand_weight
            {
                // Sort strictly by uncovered layout weight descending so distinct high-weight
                // suit-break regimes (e.g. a symmetric `2-0` vs `0-2` break) are warmed immediately
                // instead of trying tiny corner shapes adjacent to already-harvested winners!
                remaining.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut warmed_this_pass = false;
                let mut next_remaining: Vec<(u32, u128, State, State)> = Vec::new();
                while !remaining.is_empty() {
                    if spent >= total_warm_b {
                        next_remaining.append(&mut remaining);
                        break;
                    }
                    // Persistent suit-length covering diversification (prioritizing unprobed
                    // lengths in explicitly pinned suits first): reaches every winning suit-break
                    // regime in 1-2 probes instead of re-testing failing breaks.
                    let pick_i = if total_fails < diversify_after {
                        0
                    } else {
                        remaining
                            .iter()
                            .enumerate()
                            .max_by_key(|&(_, &(_, uncov_c, ref st_c, _))| {
                                let (pin_novel, other_novel) = st_c
                                    .valid_shapes
                                    .iter_ones()
                                    .next()
                                    .map(|si| {
                                        let sh = self.ctx.shapes[si];
                                        let (mut pn, mut on) = (0u32, 0u32);
                                        for s in 0..4 {
                                            if (failed_len_mask[s] & (1u16 << sh[s])) == 0 {
                                                if (pe[s] | pw[s]) != 0 {
                                                    pn += 1;
                                                } else {
                                                    on += 1;
                                                }
                                            }
                                        }
                                        (pn, on.min(3))
                                    })
                                    .unwrap_or((0, 0));
                                let shift = (4 * pin_novel + 2 * other_novel).min(12);
                                let score = uncov_c << shift;
                                (score, uncov_c)
                            })
                            .map(|(i, _)| i)
                            .unwrap_or(0)
                    };
                    let item_r = remaining.remove(pick_i);
                    let (_, uncov_r, sh_st, probe) = item_r;
                    // Note: every entry in `remaining` already passed Phase A's 2-witness and
                    // covering-array concrete DD pre-filter (and mixed shapes were routed directly
                    // to `non_winners_copy_for_2pin`), so go straight to joint core-rep warming.
                    let mut trial = if core_reps.is_empty() {
                        base_eff.clone()
                    } else {
                        core_reps.clone()
                    };
                    trial.push(probe);
                    let trial_c = compress_states_by_pins(&root_eff, self.ctx, &trial);
                    // Pairwise Core-Rep Hint Warming: when `core_reps` has 2+ symbolic pin
                    // families, `trial_c` has 3+ states. Each 2-state `[core_reps[k], probe]`
                    // solves natively in `Solver::can_make` (full 16MB `PartitionTT` + defender
                    // equivalence collapsing):
                    // - Any `Some(false)` is a 100%-sound proof that `trial_c` is impossible.
                    // - Checking every `core_reps[k]` (hint-fast-path first for `k >= 1`) warms
                    //   `hint_tt` across all existing families so `can_make_union_following_hints`
                    //   certifies the full multi-state `trial_c` in milliseconds!
                    let warm_tx = self.solver.begin_hint_tx();
                    let mut compat_with_core0 = false;
                    let mut warm_nodes = 0u64;
                    let warm_res = if core_reps.len() >= 2 {
                        let max_core_reps = 3usize.saturating_add(sat_usize(budget / 1_600_000));
                        let mut pair_outcome: Option<bool> = Some(true);
                        for (ki, &crep) in core_reps.iter().take(max_core_reps).enumerate() {
                            let pair2 = compress_states_by_pins(
                                &root_eff,
                                self.ctx,
                                &[crep, probe],
                            );
                            if ki >= 1
                                && can_make_union_following_hints(
                                    &pair2,
                                    self.ctx,
                                    self.target,
                                    &mut self.solver,
                                    (per_probe_b / 2).max(150_000),
                                )
                            {
                                warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                                continue;
                            }
                            let pr = can_make_union(
                                &pair2,
                                self.ctx,
                                self.target,
                                &mut self.solver,
                                per_probe_b,
                            );
                            warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                            match pr {
                                Some(true) => {
                                    if ki == 0 {
                                        compat_with_core0 = true;
                                    }
                                }
                                Some(false) => {
                                    pair_outcome = Some(false);
                                    break;
                                }
                                None => {
                                    if ki == 0 {
                                        pair_outcome = None;
                                    }
                                    break;
                                }
                            }
                        }
                        match pair_outcome {
                            Some(true) => {
                                if can_make_union_following_hints(
                                    &trial_c,
                                    self.ctx,
                                    self.target,
                                    &mut self.solver,
                                    per_probe_b,
                                ) {
                                    warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                                    Some(true)
                                } else {
                                    warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                                    let tr = can_make_union(
                                        &trial_c,
                                        self.ctx,
                                        self.target,
                                        &mut self.solver,
                                        per_probe_b,
                                    );
                                    warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                                    tr
                                }
                            }
                            other => other,
                        }
                    } else {
                        let tr = can_make_union(
                            &trial_c,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            per_probe_b,
                        );
                        warm_nodes = warm_nodes.saturating_add(self.solver.nodes());
                        tr
                    };
                    self.solver.finish_hint_tx(warm_tx, warm_res == Some(true));
                    match warm_res {
                        Some(true) => {
                            found_new_warm = true;
                            warmed_this_pass = true;
                            let warm_charge =
                                warm_nodes.clamp((per_probe_b / 8).max(20_000), per_probe_b / 2);
                            winners.push(sh_st);
                            win_weight = win_weight.saturating_add(uncov_r);
                            // Immediately harvest ALL remaining shapes that now pass `hint_tt`!
                            // `h_fail_nodes` uses the same anytime cold/hot cap and isolated
                            // suit-length dampening as Phase A (O(1) strict-hint hits still run
                            // unconditionally on every remaining shape) and feeds back into `spent`
                            // so repeated single-shape micro-warms cannot blow `total_warm_b`.
                            let harvest_b = guided_a_b;
                            let h_cold_cap = budget.saturating_mul(3) / 2;
                            let h_hot_cap = budget.saturating_mul(3);
                            let mut h_fail_total = 0u64;
                            let tail = &remaining[..];
                            #[cfg(not(target_arch = "wasm32"))]
                            let harvest_par =
                                tail.len() >= 4 && parallel_phase_a::is_parallel();
                            #[cfg(target_arch = "wasm32")]
                            let harvest_par = false;
                            #[cfg(not(target_arch = "wasm32"))]
                            if harvest_par {
                                let mut h_fail_nodes = 0u64;
                                let mut h_any_sib_win = false;
                                let mut hl_wins = [[0u16; 14]; 4];
                                let mut hl_fails = [[0u16; 14]; 4];
                                let mut hl_iso_fails = [[0u16; 14]; 4];
                                if let Some(wsi) = sh_st.valid_shapes.iter_ones().next() {
                                    let wsh = self.ctx.shapes[wsi];
                                    for s in 0..4 {
                                        hl_wins[s][wsh[s] as usize] = 1;
                                    }
                                }
                                let mut h_dirty = true;
                                let mut h_strict_dirty = true;
                                let mut h_strict_base = 0usize;
                                let mut h_strict_cache: Vec<bool> = Vec::new();
                                let mut active_hints: Vec<(u64, Card)> = Vec::new();
                                let mut h_hint_epoch = 0u64;
                                let mut h_wave: Vec<(u32, u128, State, State)> =
                                    Vec::with_capacity(parallel_phase_a::WAVE_SIZE);
                                let mut hc = 0usize;
                                while hc < tail.len() {
                                    if h_strict_dirty {
                                        h_strict_dirty = false;
                                        h_strict_base = hc;
                                        h_strict_cache = if tail.len() - hc >= 16 {
                                            parallel_phase_a::run_strict_hints_batch(
                                                &tail[hc..],
                                                self.ctx,
                                                self.target,
                                                &self.solver,
                                                4_096,
                                            )
                                        } else {
                                            Vec::new()
                                        };
                                    }
                                    h_wave.clear();
                                    while hc < tail.len()
                                        && h_wave.len() < parallel_phase_a::WAVE_SIZE
                                    {
                                        let hpos = hc;
                                        let rem_item = tail[hpos];
                                        hc += 1;
                                        let rsi =
                                            rem_item.2.valid_shapes.iter_ones().next().unwrap_or(0);
                                        let rsh = self.ctx.shapes[rsi];
                                        let h_strict_ok = if !h_strict_cache.is_empty() {
                                            h_strict_cache[hpos - h_strict_base]
                                        } else {
                                            crate::exact_sd::can_make_union_strict_hints_with_hull(
                                                std::slice::from_ref(&rem_item.3),
                                                rem_item.3.valid_shapes,
                                                self.ctx,
                                                self.target,
                                                &self.solver,
                                                4_096,
                                            )
                                            .0
                                        };
                                        if h_strict_ok {
                                            h_any_sib_win = true;
                                            for s in 0..4 {
                                                hl_wins[s][rsh[s] as usize] =
                                                    hl_wins[s][rsh[s] as usize].saturating_add(1);
                                            }
                                            winners.push(rem_item.2);
                                            win_weight = win_weight.saturating_add(rem_item.1);
                                            continue;
                                        }
                                        let h_untested = !h_any_sib_win
                                            && (0..4).any(|s| {
                                                let l = rsh[s] as usize;
                                                hl_wins[s][l] == 0 && hl_fails[s][l] == 0
                                            });
                                        let h_cold = (0..4).any(|s| {
                                            let l = rsh[s] as usize;
                                            hl_wins[s][l] == 0
                                                && (hl_fails[s][l] >= zero_win_cap
                                                    || hl_iso_fails[s][l] >= iso_fail_cap)
                                        });
                                        let h_cap = if h_any_sib_win { h_hot_cap } else { h_cold_cap };
                                        if h_fail_nodes >= h_cap || (h_cold && !h_untested) {
                                            next_remaining.push(rem_item);
                                            continue;
                                        }
                                        h_wave.push(rem_item);
                                    }
                                    if h_wave.is_empty() {
                                        break;
                                    }
                                    if h_dirty {
                                        active_hints = self.solver.active_hint_entries();
                                        h_hint_epoch = parallel_phase_a::next_hint_epoch();
                                        h_dirty = false;
                                    }
                                    let h_res = parallel_phase_a::run_hint_harvest(
                                        &h_wave,
                                        self.ctx,
                                        self.target,
                                        harvest_b,
                                        &active_hints,
                                        h_hint_epoch,
                                    );
                                    for (&rem_item, res_i) in h_wave.iter().zip(h_res) {
                                        let rsi =
                                            rem_item.2.valid_shapes.iter_ones().next().unwrap_or(0);
                                        let rsh = self.ctx.shapes[rsi];
                                        match res_i {
                                            Ok(()) => {
                                                h_any_sib_win = true;
                                                for s in 0..4 {
                                                    hl_wins[s][rsh[s] as usize] =
                                                        hl_wins[s][rsh[s] as usize]
                                                            .saturating_add(1);
                                                }
                                                winners.push(rem_item.2);
                                                win_weight = win_weight.saturating_add(rem_item.1);
                                            }
                                            Err(h_used) => {
                                                h_fail_nodes = h_fail_nodes.saturating_add(h_used);
                                                record_suit_len_fail(
                                                    rsh,
                                                    &hl_wins,
                                                    &mut hl_fails,
                                                    &mut hl_iso_fails,
                                                    zero_win_cap,
                                                    iso_fail_cap,
                                                );
                                                next_remaining.push(rem_item);
                                            }
                                        }
                                    }
                                }
                                h_fail_total = h_fail_nodes;
                            }
                            if !harvest_par {
                                let mut h_fail_nodes = 0u64;
                                let mut h_any_sib_win = false;
                                let mut hl_wins = [[0u16; 14]; 4];
                                let mut hl_fails = [[0u16; 14]; 4];
                                let mut hl_iso_fails = [[0u16; 14]; 4];
                                if let Some(wsi) = sh_st.valid_shapes.iter_ones().next() {
                                    let wsh = self.ctx.shapes[wsi];
                                    for s in 0..4 {
                                        hl_wins[s][wsh[s] as usize] = 1;
                                    }
                                }
                                for &rem_item in tail {
                                    let rsi = rem_item.2.valid_shapes.iter_ones().next().unwrap_or(0);
                                    let rsh = self.ctx.shapes[rsi];
                                    if crate::exact_sd::can_make_union_strict_hints_with_hull(
                                        std::slice::from_ref(&rem_item.3),
                                        rem_item.3.valid_shapes,
                                        self.ctx,
                                        self.target,
                                        &self.solver,
                                        4_096,
                                    )
                                    .0
                                    {
                                        h_any_sib_win = true;
                                        for s in 0..4 {
                                            hl_wins[s][rsh[s] as usize] =
                                                hl_wins[s][rsh[s] as usize].saturating_add(1);
                                        }
                                        winners.push(rem_item.2);
                                        win_weight = win_weight.saturating_add(rem_item.1);
                                        continue;
                                    }
                                    let h_untested = !h_any_sib_win
                                        && (0..4).any(|s| {
                                            let l = rsh[s] as usize;
                                            hl_wins[s][l] == 0 && hl_fails[s][l] == 0
                                        });
                                    let h_cold = (0..4).any(|s| {
                                        let l = rsh[s] as usize;
                                        hl_wins[s][l] == 0
                                            && (hl_fails[s][l] >= zero_win_cap
                                                || hl_iso_fails[s][l] >= iso_fail_cap)
                                    });
                                    let h_cap = if h_any_sib_win { h_hot_cap } else { h_cold_cap };
                                    if h_fail_nodes >= h_cap || (h_cold && !h_untested) {
                                        next_remaining.push(rem_item);
                                        continue;
                                    }
                                    let h_tx = self.solver.begin_hint_tx();
                                    self.solver.reset_search_limits(Some(harvest_b));
                                    let h_ok = self.solver.can_make_following_hints(
                                        &rem_item.3,
                                        self.ctx,
                                        self.target,
                                    );
                                    let h_used = self.solver.nodes();
                                    self.solver.finish_hint_tx(h_tx, h_ok);
                                    if h_ok {
                                        h_any_sib_win = true;
                                        for s in 0..4 {
                                            hl_wins[s][rsh[s] as usize] =
                                                hl_wins[s][rsh[s] as usize].saturating_add(1);
                                        }
                                        winners.push(rem_item.2);
                                        win_weight = win_weight.saturating_add(rem_item.1);
                                    } else {
                                        h_fail_nodes = h_fail_nodes.saturating_add(h_used);
                                        record_suit_len_fail(
                                            rsh,
                                            &hl_wins,
                                            &mut hl_fails,
                                            &mut hl_iso_fails,
                                            zero_win_cap,
                                            iso_fail_cap,
                                        );
                                        next_remaining.push(rem_item);
                                    }
                                }
                                h_fail_total = h_fail_nodes;
                            }
                            spent = spent.saturating_add(
                                warm_charge.saturating_add(h_fail_total / 4),
                            );
                            break;
                        }
                        Some(false) => {
                            total_fails += 1;
                            if let Some(si) = sh_st.valid_shapes.iter_ones().next() {
                                let sh = self.ctx.shapes[si];
                                for s in 0..4 {
                                    failed_len_mask[s] |= 1u16 << sh[s];
                                }
                            }
                            // Charge actual search work (floored at `1/4` for >=2-pin, `1/8` for
                            // <=1-pin): instant refutations still allow exploring every break, while
                            // expensive multi-hundred-K rejections respect `total_warm_b` on mobile.
                            let rej_div = if swept_n_pins >= 2 { 4 } else { 8 };
                            let min_charge = (per_probe_b / rej_div).max(20_000);
                            let charge = warm_nodes.clamp(min_charge, per_probe_b);
                            spent = spent.saturating_add(charge);
                            if !self.lines[idx].has_vc_unmergeable
                                && (swept_n_pins <= 1
                                    || (swept_n_pins == 2
                                        && total_fails <= 2
                                        && self.lines[idx].forbidden.is_empty()
                                        && (self.lines[idx].lb().saturating_mul(32)
                                            < self.total_layouts
                                            || (self.lines[idx].steps_taken >= 4
                                                && self.lines[idx].lb().saturating_mul(12)
                                                    < self.total_layouts))))
                            {
                                let mut sup_nodes = 0u64;
                                if self.try_supersede_tiny_combo(
                                    idx,
                                    first_lead,
                                    pe,
                                    pw,
                                    sh_st,
                                    per_probe_b,
                                    &mut sup_nodes,
                                ) {
                                    return;
                                }
                                spent = spent.saturating_add(sup_nodes / 2);
                            }
                            if compat_with_core0 && uncov_r > core0_upgrade_w {
                                core0_upgrade_seed = Some(sh_st);
                                core0_upgrade_w = uncov_r;
                            }
                            if allow_spawn && compat_with_core0 && uncov_r > incompat_seed_w {
                                incompat_seed = Some(sh_st);
                                incompat_seed_w = uncov_r;
                            } else if allow_spawn
                                && incompat_seed.is_none()
                                && uncov_r > win_weight
                            {
                                let seed_tx = self.solver.begin_hint_tx();
                                self.solver.reset_search_limits(Some(per_probe_b));
                                let (ok, _) = self.solver.can_make(&probe, self.ctx, self.target);
                                spent = spent.saturating_add(self.solver.nodes() / 2);
                                let solo_ok = !self.solver.aborted() && ok;
                                // Never leak an incompatible seed's strategy into `lines[idx]`!
                                self.solver.finish_hint_tx(seed_tx, false);
                                if solo_ok {
                                    incompat_seed = Some(sh_st);
                                    incompat_seed_w = uncov_r;
                                }
                            }
                        }
                        None => {
                            total_fails += 1;
                            if let Some(si) = sh_st.valid_shapes.iter_ones().next() {
                                let sh = self.ctx.shapes[si];
                                for s in 0..4 {
                                    failed_len_mask[s] |= 1u16 << sh[s];
                                }
                            }
                            if !self.lines[idx].has_vc_unmergeable
                                && (swept_n_pins <= 1
                                    || (swept_n_pins == 2
                                        && total_fails == 1
                                        && self.lines[idx].forbidden.is_empty()
                                        && (self.lines[idx].lb().saturating_mul(32)
                                            < self.total_layouts
                                            || (self.lines[idx].steps_taken >= 4
                                                && self.lines[idx].lb().saturating_mul(12)
                                                    < self.total_layouts))))
                            {
                                let mut sup_nodes = 0u64;
                                if self.try_supersede_tiny_combo(
                                    idx,
                                    first_lead,
                                    pe,
                                    pw,
                                    sh_st,
                                    per_probe_b,
                                    &mut sup_nodes,
                                ) {
                                    return;
                                }
                                spent = spent.saturating_add(sup_nodes / 2);
                            }
                            if allow_spawn
                                && incompat_seed.is_none()
                                && total_fails == 1
                                && self.lines[idx].forbidden.is_empty()
                                && ((swept_n_pins == 1
                                    && pe != pw
                                    && uncov_r > win_weight
                                    && self.lines[idx].combo.states.iter().any(|s| {
                                        count_layouts(s, self.ctx).saturating_mul(2)
                                            > self.lines[idx].lb()
                                            && explicit_pins_relative_to_root(
                                                s, &self.root, self.ctx,
                                            ) == (pw, pe)
                                    }))
                                    || (swept_n_pins == 2
                                        && self.lines[idx].has_vc_unmergeable
                                        && self.lines[idx].lb().saturating_mul(16)
                                            < self.total_layouts))
                                && !self.lines.iter().any(|ol| {
                                    ol.root_lead == first_lead
                                        && ol.combo.states.iter().any(|ost| {
                                            explicit_pins_relative_to_root(
                                                ost, &self.root, self.ctx,
                                            ) == (pe, pw)
                                        })
                                })
                            {
                                let seed_tx = self.solver.begin_hint_tx();
                                self.solver.reset_search_limits(Some(per_probe_b));
                                let (ok, _) = self.solver.can_make(&probe, self.ctx, self.target);
                                spent = spent.saturating_add(self.solver.nodes() / 2);
                                let solo_ok = !self.solver.aborted() && ok;
                                self.solver.finish_hint_tx(seed_tx, false);
                                if solo_ok {
                                    incompat_seed = Some(sh_st);
                                    incompat_seed_w = uncov_r;
                                }
                            }
                            if compat_with_core0
                                && swept_n_pins <= 1
                                && budget >= 600_000
                                && uncov_r > core0_upgrade_w
                            {
                                core0_upgrade_seed = Some(sh_st);
                                core0_upgrade_w = uncov_r;
                            }
                            spent = spent.saturating_add(per_probe_b);
                        }
                    }
                }
                if !warmed_this_pass {
                    break;
                }
                remaining = next_remaining;
            }
        }
        // Record `budget` (not `u64::MAX`) so higher anytime budgets can still re-sweep `(pe, pw)`
        // if uncovered shapes remain!
        if warm_if_miss || warmed_joint {
            self.lines[idx]
                .swept_pins
                .entry((pe, pw))
                .and_modify(|b| *b = (*b).max(budget))
                .or_insert(budget);
        }
        if winners.is_empty() {
            if warm_if_miss
                && swept_n_pins == 2
                && self.lines[idx].steps_taken == 0
                && self.lines[idx].combo.states.len() == 1
                && self.lines[idx].lb() > 1
            {
                self.enqueue_2pin_completion_and_pivots(idx, first_lead, pe, pw, budget, true);
            }
            if self.try_sweep_sliver_upgrade(
                idx,
                pe,
                pw,
                swept_n_pins,
                first_lead,
                &root_eff,
                core0_upgrade_seed,
                0,
                core0_upgrade_w,
                budget,
            ) {
                return;
            }
            if let Some(seed_st) = incompat_seed {
                self.offer_incompatible_seed(idx, seed_st, leads_for_root_lead(first_lead));
            }
            return;
        }

        // Phase B: exact joint verification with `combo`, binary-splitting on conflict,
        // bounded by an anytime exact-node budget `12 * budget`.
        // Decomposable O(|chunk|) fast path + persistent cross-call `UnionCache` + batched
        // disjoint combo insertion.
        let mut newly_merged: Vec<State> = Vec::new();
        let mut rejected_winners: Vec<State> = Vec::new();
        let phase_b_total = if warm_if_miss {
            budget.saturating_mul(8)
        } else {
            budget.saturating_mul(2)
        };
        let mut phase_b_spent = 0u64;
        // Exact monotonic shape hull `all_hull = shapes(base_eff) ∪ shapes(winners)`: strictly
        // contains `base_eff ∪ chunk` for every chunk in Phase B while excluding irrelevant
        // show-out shapes absent from both `base_eff` and `winners`!
        let mut all_hull = ShapeSet::EMPTY;
        for s in &base_eff {
            all_hull = all_hull.or(s.valid_shapes);
        }
        for s in &winners {
            all_hull = all_hull.or(s.valid_shapes);
        }
        // Order `winners` heaviest-first so monotone hint extensions lock mainstream shapes'
        // continuations before tiny void slivers, and high-weight shapes verify first under budget.
        if winners.len() > 1 {
            winners.sort_by_cached_key(|s| std::cmp::Reverse(count_layouts(s, self.ctx)));
        }
        let mut base_locked = LockedHintSet::new();
        let mut base_strict_ok = false;
        let mut base_strict_failed = false;
        let mut base_strict_dirty = !base_eff.is_empty();
        let mut used_prewarm_overlay = false;
        let mut saved_warm_writes: Vec<crate::solver::HintWrite> = Vec::new();
        let mut post_warm_tx: Option<((usize, usize), usize)> = None;
        let fill_cap = (budget / 3).max(120_000);
        let all_winners = winners.clone();
        let mut base_c_cached = compress_states_by_pins(&root_eff, self.ctx, &base_eff);
        compress_union_states(&mut base_c_cached);
        let mut base_c_dirty = false;
        let mut tried_lead_rewrite = false;
        let mut rewrites_left = 4usize.saturating_add(sat_usize(budget / 500_000));
        let pb_sl_fail_cap = 2u16.saturating_add((budget / 800_000).min(1_000) as u16);
        let mut pb_sl_wins = [[0u16; 14]; 4];
        let mut pb_sl_fails = [[0u16; 14]; 4];
        let mut pb_any_merge = false;
        let mut last_merged_hint_nodes = 0u64;
        // Fast whole-batch joint hint check (~1-15ms): when every candidate in `winners` already
        // shares a single hint-guided strategy with `base_c_cached`, certify the entire union in
        // one shot without locking/repairing all defender falsecard permutations of `base_c_cached`.
        let mut stack: Vec<Vec<State>> = Vec::new();
        {
            let all_eff: Vec<State> = winners
                .iter()
                .filter_map(|s| match first_lead {
                    Some(c0) => s.apply_move(self.ctx, c0),
                    None => Some(*s),
                })
                .collect();
            let mut whole_ok = false;
            if all_eff.len() == winners.len() {
                let mut all_c = compress_states_by_pins(&root_eff, self.ctx, &all_eff);
                let mut trial_all = Vec::with_capacity(base_c_cached.len() + all_c.len());
                trial_all.extend_from_slice(&base_c_cached);
                trial_all.append(&mut all_c);
                compress_union_states(&mut trial_all);
                // Native 1-state and multi-pin conditional unions execute in a single PartitionTT
                // hint-following pass (branching factor 1, cost linear in `|shapes|`), so scaling
                // `whole_b` with `winners.len()` certifies large compatible harvests in one ~20ms
                // pass instead of starving and burning `phase_b_total` on binary splits.
                let is_native_cond = base_c_cached.len() == 1
                    && trial_all.len() == 2
                    && winners.len() >= 6
                    && crate::union_solver::try_build_native_cond_union(&trial_all, self.ctx)
                        .is_some();
                let whole_b = if is_native_cond {
                    let scale = ((winners.len() as u64) / 4).clamp(2, 4);
                    budget
                        .saturating_mul(scale)
                        .min(phase_b_total / 2)
                        .max(250_000)
                } else if trial_all.len() <= 2 {
                    budget.max(250_000)
                } else {
                    (budget / 2).max(150_000)
                };
                let (s_ok, s_nodes) = crate::exact_sd::can_make_union_strict_hints_with_hull(
                    &trial_all,
                    all_hull,
                    self.ctx,
                    self.target,
                    &self.solver,
                    whole_b,
                );
                if s_ok {
                    phase_b_spent = phase_b_spent.saturating_add(s_nodes.max(1));
                    whole_ok = true;
                } else {
                    let tx = self.solver.begin_hint_tx();
                    let (h_ok, h_nodes) = can_make_union_following_hints_no_strict(
                        &trial_all,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        whole_b,
                    );
                    self.solver.finish_hint_tx(tx, h_ok);
                    phase_b_spent = phase_b_spent.saturating_add(h_nodes.max(1));
                    whole_ok = h_ok;
                }
            }
            if whole_ok {
                for st in winners {
                    let mut pieces = subtract_combo_from_state(
                        &self.root,
                        self.ctx,
                        &st,
                        &self.lines[idx].combo,
                    );
                    for prev in &newly_merged {
                        let mut next = Vec::new();
                        for p in pieces {
                            next.extend(subtract_state_from_region(
                                &self.root, self.ctx, &p, prev,
                            ));
                        }
                        pieces = next;
                        if pieces.is_empty() {
                            break;
                        }
                    }
                    for piece in pieces {
                        if count_layouts(&piece, self.ctx) > 0 {
                            newly_merged.push(piece);
                        }
                    }
                }
            } else {
                // Note: `stack` pops from the back, so push `[mid..]` first and `[..mid]` last so
                // the heaviest half is ALWAYS verified and merged first!
                stack.push(winners);
            }
        }
        while let Some(chunk) = stack.pop() {
            if phase_b_spent >= phase_b_total {
                break;
            }
            if base_c_dirty && (!base_strict_ok || base_strict_dirty) {
                base_c_dirty = false;
                base_c_cached = compress_states_by_pins(&root_eff, self.ctx, &base_eff);
                compress_union_states(&mut base_c_cached);
            }
            if base_strict_dirty {
                base_strict_dirty = false;
                base_locked = LockedHintSet::new();
                // Cap `base_b` to `budget` on sequential runs (`<= 800K`) so falsecard fanout on
                // multi-state bases falls back quickly to `can_make_union_following_hints_no_strict`
                // instead of burning 2× budget before binary splitting.
                let base_mult = if budget <= 800_000 { 1 } else { 2 };
                let base_b = budget
                    .saturating_mul(base_mult)
                    .min(phase_b_total.saturating_sub(phase_b_spent))
                    .max(120_000);
                let init_repairs = if found_new_warm && newly_merged.is_empty() { 2 } else { 4 };
                let (mut b_ok, b_nodes) = extend_strict_hints_with_hull(
                    &base_c_cached,
                    all_hull,
                    &mut base_locked,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    base_b,
                    fill_cap,
                    init_repairs,
                );
                phase_b_spent = phase_b_spent.saturating_add(b_nodes.max(1));
                // If a 3-rep Phase A warm probe (or unverified single-shape Phase A write)
                // overwrote an endgame move needed by another state in `base_c`, reload
                // `lines[idx]`'s pre-warm certified overlay, lock `base_c` in O(|base_c|), and
                // replay all newly warmed post-show-out hints strictly into unlocked empty slots!
                // Skip the duplicate prewarm reload if `b_nodes >= base_b` (falsecard budget
                // exhaustion rather than a stale hint collision — fall back directly to whole-union
                // `can_make_union_following_hints_no_strict`).
                if !b_ok
                    && b_nodes < base_b
                    && !self.lines[idx].hint_overlay.is_empty()
                    && newly_merged.is_empty()
                    && phase_b_spent < phase_b_total
                {
                    let warm_writes = self.solver.drain_hint_writes();
                    self.solver.apply_hint_overlay(&self.lines[idx].hint_overlay);
                    base_locked = LockedHintSet::new();
                    let base_b2 = budget
                        .saturating_mul(2)
                        .min(phase_b_total.saturating_sub(phase_b_spent))
                        .max(120_000);
                    let (b_ok2, b_nodes2) = extend_strict_hints_with_hull(
                        &base_c_cached,
                        all_hull,
                        &mut base_locked,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        base_b2,
                        fill_cap,
                        2,
                    );
                    phase_b_spent = phase_b_spent.saturating_add(b_nodes2.max(1));
                    if b_ok2 {
                        self.solver
                            .replay_unlocked_empty_hints(&warm_writes, base_locked.keys());
                        saved_warm_writes = warm_writes;
                        used_prewarm_overlay = true;
                        b_ok = true;
                    } else {
                        self.solver.replay_hint_overwrites(&warm_writes);
                    }
                }
                base_strict_ok = b_ok;
                if !b_ok {
                    // Once locking `base_c_cached` fails without a strategy rewrite, every
                    // superset after merging additional chunks will fail too; don't re-burn
                    // `base_b` on every merged chunk (reset only after a `can_make_union` rewrite).
                    base_strict_failed = true;
                }
            }
            let chunk_eff: Vec<State> = chunk
                .iter()
                .filter_map(|s| match first_lead {
                    Some(c0) => s.apply_move(self.ctx, c0),
                    None => Some(*s),
                })
                .collect();
            if chunk_eff.len() != chunk.len() {
                if chunk.len() > 1 {
                    let mid = chunk.len() / 2;
                    stack.push(chunk[mid..].to_vec());
                    stack.push(chunk[..mid].to_vec());
                }
                continue;
            }
            let call_b = budget
                .min(phase_b_total.saturating_sub(phase_b_spent))
                .max(1);
            let mut ok = false;
            if base_strict_ok {
                let mut chunk_c = compress_states_by_pins(&root_eff, self.ctx, &chunk_eff);
                compress_union_states(&mut chunk_c);
                // First try zero-fill O(|chunk|) check (~1ms) on the whole chunk; enable monotone
                // unlocked-slot hint filling only on singleton leaves (heaviest-first!) so a single
                // unhinted or conflicting shape never triggers repeated multi-shape fill searches!
                let singleton_sh = if chunk.len() == 1 {
                    chunk[0]
                        .valid_shapes
                        .iter_ones()
                        .next()
                        .map(|si| self.ctx.shapes[si])
                } else {
                    None
                };
                let pb_cold = singleton_sh.is_some_and(|sh| {
                    let any_cold = (0..4).any(|s| {
                        let l = sh[s] as usize;
                        pb_sl_wins[s][l] == 0 && pb_sl_fails[s][l] >= pb_sl_fail_cap
                    });
                    let any_new = !pb_any_merge
                        && (0..4).any(|s| {
                            let l = sh[s] as usize;
                            pb_sl_wins[s][l] == 0 && pb_sl_fails[s][l] == 0
                        });
                    any_cold && !any_new
                });
                let allow_fill = chunk.len() == 1 && !pb_cold;
                let chunk_fill = if allow_fill { fill_cap } else { 0 };
                let chunk_repairs = if allow_fill { 2 } else { 0 };
                let (c_ok, c_nodes) = extend_strict_hints_with_hull(
                    &chunk_c,
                    all_hull,
                    &mut base_locked,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    call_b,
                    chunk_fill,
                    chunk_repairs,
                );
                phase_b_spent = phase_b_spent.saturating_add(c_nodes.max(1));
                if c_ok {
                    ok = true;
                    pb_any_merge = true;
                    for cst in &chunk {
                        for csi in cst.valid_shapes.iter_ones() {
                            let csh = self.ctx.shapes[csi];
                            for s in 0..4 {
                                pb_sl_wins[s][csh[s] as usize] =
                                    pb_sl_wins[s][csh[s] as usize].saturating_add(1);
                            }
                        }
                    }
                } else if let (true, Some(sh)) = (allow_fill, singleton_sh) {
                    let mut cs = [false; 4];
                    for s in 0..4 {
                        let l = sh[s] as usize;
                        cs[s] = pb_sl_wins[s][l] == 0 && pb_sl_fails[s][l] >= pb_sl_fail_cap;
                    }
                    for s in 0..4 {
                        if !(0..4).any(|s2| s2 != s && cs[s2]) {
                            let l = sh[s] as usize;
                            pb_sl_fails[s][l] = pb_sl_fails[s][l].saturating_add(1);
                        }
                    }
                }
            }
            // When `base_strict_ok` holds:
            // - For multi-shape chunks (`len > 1`), binary-split directly in O(|chunk|).
            // - For singleton leaves (`len == 1`), `extend_strict_hints_with_hull` ALREADY proved
            //   no unlocked-slot extension of `base`'s hints succeeds, so `following_hints` on the
            //   full `|base ∪ {s}|` union is 100% redundant! Only run full strategy-rewriting
            //   `can_make_union` on singletons when `warm_if_miss` and either `base` is still small
            //   or the singleton itself carries major weight (`>= 1/64` of the deal, escalating
            //   smoothly with `budget` so tiny corners still merge at high anytime budgets).
        // When `base_strict_ok` holds and `chunk.len() > 2`, sweep all strictly-compatible shapes
        // in one O(|chunk|) zero-fill linear pass (~1ms total) instead of O(k log n) binary-split
        // re-traversals, pushing only the non-trivial minority back as singletons!
            if !ok && base_strict_ok && chunk.len() > 2 && phase_b_spent < phase_b_total {
                let mut strict_pass: Vec<(State, State)> = Vec::new();
                let mut strict_miss: Vec<State> = Vec::new();
                #[cfg(not(target_arch = "wasm32"))]
                let use_pb_par = chunk.len() >= 8
                    && parallel_phase_a::is_parallel()
                    && phase_b_total.saturating_sub(phase_b_spent) >= budget;
                #[cfg(not(target_arch = "wasm32"))]
                if use_pb_par {
                    let results = parallel_phase_a::run_phase_b_strict_batch(
                        &chunk_eff,
                        all_hull,
                        self.ctx,
                        self.target,
                        &self.solver,
                        budget.max(1),
                    );
                    for ((&st, &st_eff), (s_ok, s_nodes, locks)) in
                        chunk.iter().zip(chunk_eff.iter()).zip(results)
                    {
                        if s_ok && phase_b_spent < phase_b_total {
                            phase_b_spent = phase_b_spent.saturating_add(s_nodes.max(1));
                            for k in locks {
                                base_locked.insert(k);
                            }
                            strict_pass.push((st, st_eff));
                        } else {
                            if phase_b_spent < phase_b_total {
                                phase_b_spent = phase_b_spent.saturating_add(s_nodes.max(1));
                            }
                            strict_miss.push(st);
                        }
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                let run_pb_serial = !use_pb_par;
                #[cfg(target_arch = "wasm32")]
                let run_pb_serial = true;
                if run_pb_serial {
                    for (&st, &st_eff) in chunk.iter().zip(chunk_eff.iter()) {
                        let rem_sb = budget
                            .min(phase_b_total.saturating_sub(phase_b_spent))
                            .max(1);
                        let (s_ok, s_nodes) = extend_strict_hints_with_hull(
                            std::slice::from_ref(&st_eff),
                            all_hull,
                            &mut base_locked,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            rem_sb,
                            0,
                            0,
                        );
                        phase_b_spent = phase_b_spent.saturating_add(s_nodes.max(1));
                        if s_ok {
                            strict_pass.push((st, st_eff));
                        } else {
                            strict_miss.push(st);
                        }
                    }
                }
                for (st, st_eff) in strict_pass {
                    pb_any_merge = true;
                    if let Some(csi) = st.valid_shapes.iter_ones().next() {
                        let csh = self.ctx.shapes[csi];
                        for s in 0..4 {
                            pb_sl_wins[s][csh[s] as usize] =
                                pb_sl_wins[s][csh[s] as usize].saturating_add(1);
                        }
                    }
                    base_eff.push(st_eff);
                    base_c_dirty = true;
                    let mut pieces = subtract_combo_from_state(
                        &self.root,
                        self.ctx,
                        &st,
                        &self.lines[idx].combo,
                    );
                    for prev in &newly_merged {
                        let mut next = Vec::new();
                        for p in pieces {
                            next.extend(subtract_state_from_region(&self.root, self.ctx, &p, prev));
                        }
                        pieces = next;
                        if pieces.is_empty() {
                            break;
                        }
                    }
                    for piece in pieces {
                        if count_layouts(&piece, self.ctx) > 0 {
                            newly_merged.push(piece);
                        }
                    }
                }
                // Push misses in reverse so heaviest singleton pops first!
                for st in strict_miss.into_iter().rev() {
                    stack.push(vec![st]);
                }
                continue;
            }
            if !ok && !base_strict_ok && phase_b_spent < phase_b_total {
                let mut chunk_c = compress_states_by_pins(&root_eff, self.ctx, &chunk_eff);
                let mut trial_c = Vec::with_capacity(base_c_cached.len() + chunk_c.len());
                trial_c.extend_from_slice(&base_c_cached);
                trial_c.append(&mut chunk_c);
                compress_union_states(&mut trial_c);
                let is_native_batch = base_c_cached.len() == 1
                    && trial_c.len() == 2
                    && chunk.len() >= 6
                    && crate::union_solver::try_build_native_cond_union(&trial_c, self.ctx)
                        .is_some();
                let raw_b2 = if is_native_batch {
                    let base_floor_b = last_merged_hint_nodes.saturating_add(budget / 2);
                    let scale = ((chunk.len() as u64) / 4).clamp(2, 4);
                    budget
                        .saturating_mul(scale)
                        .max(base_floor_b)
                        .min(phase_b_total / 2)
                } else {
                    (budget / 2).max(150_000)
                };
                let call_b2 = raw_b2
                    .min(phase_b_total.saturating_sub(phase_b_spent))
                    .max(1);
                let (mut hint_ok, mut hint_nodes) = can_make_union_following_hints_no_strict(
                    &trial_c,
                    self.ctx,
                    self.target,
                    &mut self.solver,
                    call_b2,
                );
                phase_b_spent = phase_b_spent.saturating_add(hint_nodes.max(1));
                // If an un-warmed multi-shape native conditional batch failed (not aborted) due to
                // unverified tail-outlier Phase A hint writes poisoning a shared slot, retry once
                // against `lines[idx]`'s clean pre-sweep overlay and restore writes if that also
                // fails — preserving Phase A fills whenever they help.
                if !hint_ok
                    && is_native_batch
                    && chunk.len() >= 10
                    && !found_new_warm
                    && newly_merged.is_empty()
                    && !used_prewarm_overlay
                    && !self.lines[idx].hint_overlay.is_empty()
                    && phase_b_spent < phase_b_total
                {
                    let pa_writes = self.solver.drain_hint_writes();
                    self.solver.apply_hint_overlay(&self.lines[idx].hint_overlay);
                    self.solver.clear_hint_write_log();
                    let retry_b = raw_b2
                        .min(phase_b_total.saturating_sub(phase_b_spent))
                        .max(1);
                    let r_tx = self.solver.begin_hint_tx();
                    let (r_ok, r_nodes) = can_make_union_following_hints_no_strict(
                        &trial_c,
                        self.ctx,
                        self.target,
                        &mut self.solver,
                        retry_b,
                    );
                    self.solver.finish_hint_tx(r_tx, r_ok);
                    phase_b_spent = phase_b_spent.saturating_add(r_nodes.max(1));
                    if r_ok {
                        hint_ok = true;
                        hint_nodes = r_nodes;
                        used_prewarm_overlay = true;
                    } else {
                        self.solver.replay_hint_overwrites(&pa_writes);
                    }
                }
                if hint_ok {
                    ok = true;
                    if is_native_batch {
                        last_merged_hint_nodes = hint_nodes;
                    }
                    base_strict_dirty = !base_strict_failed && !stack.is_empty();
                    base_strict_ok = false;
                }
            }
            if !ok
                && warm_if_miss
                && chunk.len() == 1
                && phase_b_spent < phase_b_total
            {
                let leaf_scale = 64u128.saturating_mul((budget / 400_000).max(1) as u128);
                let chunk_heavy = count_layouts(&chunk[0], self.ctx).saturating_mul(leaf_scale)
                    >= self.total_layouts;
                let worth_rewrite = rewrites_left > 0
                    && ((newly_merged.is_empty() && base_c_cached.len() <= 3)
                        || (!base_strict_ok && newly_merged.is_empty() && !tried_lead_rewrite)
                        || (chunk_heavy && (newly_merged.is_empty() || budget >= 800_000)));
                if worth_rewrite {
                    if base_c_dirty {
                        base_c_dirty = false;
                        base_c_cached = compress_states_by_pins(&root_eff, self.ctx, &base_eff);
                        compress_union_states(&mut base_c_cached);
                    }
                    rewrites_left -= 1;
                    tried_lead_rewrite = true;
                    let rem_b = (budget / 2)
                        .min(phase_b_total.saturating_sub(phase_b_spent))
                        .max(1);
                    // Fast 2-state native incompatibility pre-check when `base` has 3+ families:
                    // avoids a full multi-state union search when `chunk_eff[0]` already conflicts
                    // with `base`'s primary state alone!
                    let pair_incompat = base_c_cached.len() >= 3 && {
                        let pair_tx = self.solver.begin_hint_tx();
                        let pair2 = compress_states_by_pins(
                            &root_eff,
                            self.ctx,
                            &[base_c_cached[0], chunk_eff[0]],
                        );
                        let pres = can_make_union(
                            &pair2,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            rem_b,
                        );
                        self.solver.finish_hint_tx(pair_tx, false);
                        pres == Some(false)
                    };
                    if pair_incompat {
                        phase_b_spent = phase_b_spent.saturating_add(10_000);
                    } else {
                        let mut chunk_c = compress_states_by_pins(&root_eff, self.ctx, &chunk_eff);
                        let mut trial_c = Vec::with_capacity(base_c_cached.len() + chunk_c.len());
                        trial_c.extend_from_slice(&base_c_cached);
                        trial_c.append(&mut chunk_c);
                        compress_union_states(&mut trial_c);
                        let was_strict_corrupt = base_strict_failed;
                        let rw_tx = self.solver.begin_hint_tx();
                        let res = can_make_union(
                            &trial_c,
                            self.ctx,
                            self.target,
                            &mut self.solver,
                            rem_b,
                        );
                        // When `base_c_cached`'s overlay already failed strict locking and this
                        // full-combo rewrite replaced conflicting moves, purge stale pre-rewrite
                        // entries so the newly synthesized strategy locks and verifies cleanly.
                        if res == Some(true)
                            && was_strict_corrupt
                            && self.solver.overwrote_hint_since(rw_tx)
                        {
                            self.solver.retain_only_hint_writes_since(rw_tx);
                        }
                        self.solver.finish_hint_tx(rw_tx, res == Some(true));
                        phase_b_spent = phase_b_spent.saturating_add(if res == Some(true) {
                            (rem_b / 4).max(10_000)
                        } else if res == Some(false) {
                            (rem_b / 6).max(10_000)
                        } else {
                            rem_b
                        });
                        if res == Some(true) {
                            ok = true;
                            base_strict_failed = false;
                            base_strict_dirty = !stack.is_empty();
                            base_strict_ok = false;
                        }
                    }
                }
            }
            if ok {
                base_eff.extend_from_slice(&chunk_eff);
                base_c_dirty = true;
                for st in chunk {
                    let mut pieces =
                        subtract_combo_from_state(&self.root, self.ctx, &st, &self.lines[idx].combo);
                    for prev in &newly_merged {
                        let mut next = Vec::new();
                        for p in pieces {
                            next.extend(subtract_state_from_region(&self.root, self.ctx, &p, prev));
                        }
                        pieces = next;
                        if pieces.is_empty() {
                            break;
                        }
                    }
                    for piece in pieces {
                        if count_layouts(&piece, self.ctx) > 0 {
                            newly_merged.push(piece);
                        }
                    }
                }
            } else if chunk.len() > 1 {
                let mid = chunk.len() / 2;
                stack.push(chunk[mid..].to_vec());
                stack.push(chunk[..mid].to_vec());
            } else if allow_spawn || swept_n_pins <= 2 {
                rejected_winners.extend(chunk);
            }
            // If pre-warm locked hints couldn't absorb the new pin family because merging it
            // genuinely upgrades an early shared declarer move (rather than just extending
            // unlocked post-show-out branches), restore the warmed strategy overwrites and run a
            // strategy-upgrading joint `can_make_union_following_hints` pass!
            if stack.is_empty()
                && used_prewarm_overlay
                && !saved_warm_writes.is_empty()
                && phase_b_spent < phase_b_total
            {
                let cur_mrg_w: u128 = newly_merged.iter().map(|s| count_layouts(s, self.ctx)).sum();
                if cur_mrg_w.saturating_mul(4) < win_weight.saturating_mul(3) {
                    used_prewarm_overlay = false;
                    base_strict_ok = false;
                    base_strict_dirty = false;
                    let pw_tx = self.solver.begin_hint_tx();
                    post_warm_tx = Some((pw_tx, newly_merged.len()));
                    self.solver
                        .replay_hint_overwrites(&std::mem::take(&mut saved_warm_writes));
                    let rem_winners: Vec<State> = all_winners
                        .iter()
                        .copied()
                        .filter(|ws| {
                            !newly_merged
                                .iter()
                                .any(|ms| ms.valid_shapes == ws.valid_shapes)
                        })
                        .collect();
                    if !rem_winners.is_empty() {
                        rejected_winners.clear();
                        stack.push(rem_winners);
                    }
                }
            }
        }
        if let Some((pw_tx, mrg_before)) = post_warm_tx {
            self.solver
                .finish_hint_tx(pw_tx, newly_merged.len() > mrg_before);
        }
        if !newly_merged.is_empty() {
            insert_merged_states_into_combo(
                &self.root,
                self.ctx,
                self.total_layouts,
                &mut self.lines[idx].combo,
                &newly_merged,
            );
            self.solver
                .drain_hint_writes_into(&mut self.lines[idx].hint_overlay);
        }
        let mut merged_w = 0u128;
        let mut max_merged_shape_w = 0u128;
        for s in &newly_merged {
            let sw = count_layouts(s, self.ctx);
            merged_w = merged_w.saturating_add(sw);
            if sw > max_merged_shape_w {
                max_merged_shape_w = sw;
            }
        }
        let rejected_w: u128 = rejected_winners.iter().map(|s| count_layouts(s, self.ctx)).sum();
        let eff_rejected_w = if allow_spawn {
            rejected_w
        } else {
            win_weight.saturating_sub(merged_w).max(rejected_w)
        };
        if !newly_merged.is_empty() {
            let sub_compressed = compress_states_by_pins(&self.root, self.ctx, &newly_merged);
            for st in &sub_compressed {
                self.lines[idx].subtract_from_pending(&self.root, self.ctx, st);
            }
        }
        let rej_substantial =
            allow_spawn || eff_rejected_w.saturating_mul(8) >= self.lines[idx].lb();
        let upgrade_cand = if newly_merged.is_empty() {
            core0_upgrade_seed.or_else(|| {
                if found_new_warm && rej_substantial {
                    rejected_winners
                        .iter()
                        .copied()
                        .max_by_key(|s| count_layouts(s, self.ctx))
                } else {
                    None
                }
            })
        } else if swept_n_pins <= 1
            && (budget >= 800_000
                || (found_new_warm
                    && rej_substantial
                    && eff_rejected_w > merged_w.saturating_mul(4)))
        {
            core0_upgrade_seed.or_else(|| {
                if found_new_warm
                    && rej_substantial
                    && eff_rejected_w > merged_w.saturating_mul(8)
                {
                    rejected_winners
                        .iter()
                        .copied()
                        .max_by_key(|s| count_layouts(s, self.ctx))
                } else {
                    None
                }
            })
        } else {
            None
        };
        if self.try_sweep_sliver_upgrade(
            idx,
            pe,
            pw,
            swept_n_pins,
            first_lead,
            &root_eff,
            upgrade_cand,
            merged_w,
            eff_rejected_w,
            budget,
        ) {
            return;
        }
        let spawn_seed = if !allow_spawn {
            None
        } else if newly_merged.is_empty() {
            incompat_seed.or_else(|| {
                if found_new_warm {
                    rejected_winners
                        .into_iter()
                        .max_by_key(|s| count_layouts(s, self.ctx))
                } else {
                    None
                }
            })
        } else if incompat_seed.is_some()
            && (incompat_seed_w > merged_w.saturating_mul(2)
                || (incompat_seed_w > max_merged_shape_w.saturating_mul(2)
                    && incompat_seed_w.saturating_mul(2) >= merged_w)
                || ((swept_n_pins <= 1
                    || (swept_n_pins == 2
                        && self.lines[idx].has_vc_unmergeable
                        && self.lines[idx].lb().saturating_mul(16) < self.total_layouts))
                    && incompat_seed_w > max_merged_shape_w
                    && merged_w.saturating_mul(8) < total_cand_weight))
        {
            // Even when minor/secondary shapes of this pin family merged, a single incompatible
            // shape `incompat_seed` is strictly > 2× heavier than every individual merged shape
            // (and >= half of all merged shapes combined) — branch cleanly onto the higher-weight
            // strategy (e.g. a double finesse vs dropping split doubleton honors)!
            incompat_seed
        } else if found_new_warm && rejected_w > merged_w {
            // Even if a minor shape merged, a larger proven-winnable shape in this pin family
            // was rejected by Phase B (incompatible with `base_eff`) — spawn a challenger!
            rejected_winners
                .into_iter()
                .max_by_key(|s| count_layouts(s, self.ctx))
        } else {
            None
        };
        if let Some(seed_st) = spawn_seed {
            self.offer_incompatible_seed(idx, seed_st, leads_for_root_lead(first_lead));
        }
        // Skip causal refinement discovery on opportunistic hint-only (`!warm_if_miss`) calls and
        // on deep (`>= 3`-pin) conflict spawns; `0/1/2`-pin spawns still enqueue their lightweight
        // ~2ms DD refinements/pivots into `queued_2pins` with zero synchronous sub-sweeps.
        let in_fresh_deep_conflict_spawn = !allow_spawn
            && swept_n_pins >= 3
            && self.lines[idx].steps_taken == 0
            && !self.lines[idx].forbidden.is_empty();
        if !warm_if_miss || in_fresh_deep_conflict_spawn {
            return;
        }
        // On a fresh root 1-pin line (before any 2-pins enter `combo`), check the symmetric E<->W
        // 1-pin mirror `(pw, pe)`: warm synchronously on low-coverage two-way guesses (`< 1/6` of
        // layouts), and do a zero-cost hint-only harvest on high-coverage one-way finesses (where
        // `try_resweep_line_active_pin` warms `(pw, pe)` anytime after primary fallback 1-pins).
        if swept_n_pins == 1
            && merged_w > 0
            && self.lines[idx].steps_taken == 0
            && self.lines[idx].forbidden.is_empty()
            && self.lines[idx].combo.states.len() == 1
            && merged_w.saturating_mul(32) >= self.lines[idx].lb().max(1)
            && !self.lines[idx].swept_pins.contains_key(&(pw, pe))
        {
            let warm_mir = self.lines[idx].lb().saturating_mul(6) < self.total_layouts;
            self.sweep_pin_with_hints(idx, pw, pe, budget, false, false, warm_mir);
        }
        // If this 1-pin sweep had uncovered `non_winners` (even when Phase A was already warm!),
        // check diverse heaviest mixed shapes (anytime count scaling with `budget`, diversifying
        // across the pinned suit's length so e.g. both 4-2 and 3-3 breaks expose their 2-pin
        // refinements like `♣Q(W) ∧ ♣J(W)`!) using ALL winning witnesses.
        // Boolean 2-variable partition completion: whenever a 2-pin cell `(pe, pw)` meaningfully
        // expands `lines[idx]` (`>= pre_lb / 32`), enqueue its remaining 3 truth-table cells over
        // the same 2 cards (E<->W mirror plus same-side/split assignments) for priority promotion.
        let pre_merge_lb = self.lines[idx].lb().saturating_sub(merged_w);
        let is_fresh_2pin_spawn = swept_n_pins == 2
            && self.lines[idx].steps_taken == 0
            && self.lines[idx].lb() > 1
            && self.lines[idx].combo.states.iter().all(|s| {
                let (spe, spw) = explicit_pins_relative_to_root(s, &self.root, self.ctx);
                (0..4).all(|k| (spe[k] & pe[k]) == pe[k] && (spw[k] & pw[k]) == pw[k])
            });
        if swept_n_pins == 2
            && (is_fresh_2pin_spawn
                || (merged_w > 0 && merged_w.saturating_mul(32) >= pre_merge_lb.max(1)))
        {
            let run_pivots =
                is_fresh_2pin_spawn || merged_w.saturating_mul(4) >= pre_merge_lb.max(1);
            self.enqueue_2pin_completion_and_pivots(idx, first_lead, pe, pw, budget, run_pivots);
        } else if swept_n_pins >= 3
            && self.lines[idx].steps_taken == 0
            && self.lines[idx].forbidden.is_empty()
            && self.lines[idx].combo.states.iter().all(|s| {
                let (spe, spw) = explicit_pins_relative_to_root(s, &self.root, self.ctx);
                (0..4).all(|k| (spe[k] & pe[k]) == pe[k] && (spw[k] & pw[k]) == pw[k])
            })
        {
            self.enqueue_1pin_factor_relaxations_and_pivots(idx, first_lead, pe, pw, budget);
        }
        // Shannon decision-list cofactor fallback (`A ∪ B = A ⊔ (B ∧ ¬(A \ B))`): whenever a
        // `1..=2`-pin sweep `B = (pe, pw)` proved substantial Phase A winners (`> 2 * merged_w`)
        // that failed to merge over a shape-overlapping active `1..=2`-pin `A` (differing in a
        // single unpinned card `x ∈ A \ B`), enqueue the strictly disjoint `2..=3`-pin cofactor
        // `B ∧ ¬x` (e.g. `W:♥Q ⊔ (E:♥Q ∧ E:♠Q) ⊔ (E:♥Q ∧ W:♠Q ∧ E:♦A)`): pinning `¬x` halves
        // search depth and splits public histories immediately when `¬x` shows up.
        if (swept_n_pins == 1 || swept_n_pins == 2)
            && win_weight > merged_w.saturating_mul(2)
            && win_weight.saturating_sub(merged_w).saturating_mul(32) >= pre_merge_lb.max(1)
        {
            self.enqueue_shannon_fallback_cofactors(idx, pe, pw, pre_merge_lb);
        }
        // Whenever a 1-pin `x` merges substantial new weight (`>= pre_lb / 64`), bump its recorded
        // `swept_pins` version slightly above any stale cross-suit conjunction `A ∧ B`, and probe
        // its complement `¬x` on one top uncovered shape (~0.5ms concrete DD) to queue disjunctive
        // fallback 1-pins `y` (e.g. a second-level double-finesse card or secondary suit finesse)
        // and conditional 2-pins `¬x ∧ y` immediately.
        if swept_n_pins == 1 && merged_w > 0 && merged_w.saturating_mul(64) >= pre_merge_lb.max(1) {
            self.bump_parent_1pin_for_conjunctions(idx, pe, pw, budget);
            if merged_w.saturating_mul(32) >= self.total_layouts {
                self.enqueue_1pin_complement_fallbacks(idx, first_lead, pe, pw, budget);
            }
        }
        // Same-suit adjacent-tenace promotion (strictly order-preserving rank-relabeling invariant):
        // 1. Upward promotion: when a `1..=2`-pin `(pe, pw)` only merged on a tiny fraction of its
        //    shapes (`merged_w * 8 < total_cand_weight`, e.g. pinning a lower card behind an N/S
        //    tenace succeeded only when a higher opponent card dropped singleton), substitute each
        //    pinned card with the next higher floating opponent class separated by an N/S card;
        //    when DD-clean on the heaviest unmerged shape, sweep immediately on low-coverage lines
        //    (`< 1/16`) or enqueue for priority promotion.
        // 2. Downward disjunctive sibling: when a `2`-pin `x ∧ y` merges substantially, also check
        //    replacing `x` or `y` by the next lower opponent class separated by an N/S card (with
        //    `¬x`, exposing `(x ∨ x_dn) ∧ y` split-tenace lines).
        if (swept_n_pins == 1 || swept_n_pins == 2) && merged_w > 0 {
            self.promote_adjacent_tenace_pins(
                idx,
                first_lead,
                pe,
                pw,
                swept_n_pins,
                merged_w,
                total_cand_weight,
                pre_merge_lb,
                budget,
                true,
            );
        }
        let is_root_1pin_spawn = self.lines[idx].steps_taken == 0
            && self.lines[idx].forbidden.is_empty()
            && !self.lines[idx].swept_pins.contains_key(&([0; 4], [0; 4]));
        // Only run 2-pin causal refinement discovery when the parent 1-pin merged meaningfully;
        // on initial (`<= 600K`) non-root sweeps, defer 2-pin DD probing to escalated re-sweeps so
        // primary 1-pins complete swiftly across all opening leads.
        let is_unpinned_initial_sweep =
            swept_n_pins == 0 && self.lines[idx].combo.states.len() == 1;
        let is_dominant_1pin_merge =
            swept_n_pins == 1 && merged_w.saturating_mul(2) >= self.lines[idx].lb().max(1);
        let max_2pins = 4usize.saturating_add(sat_usize(budget / 500_000));
        let run_2pin_dd = is_root_1pin_spawn
            || is_unpinned_initial_sweep
            || is_dominant_1pin_merge
            || budget > 600_000;
        let mut discovered_pin_suit: Option<usize> = None;
        let mut xor_discovered: Vec<([u16; 4], [u16; 4])> = Vec::new();
        if swept_n_pins <= 1
            && run_2pin_dd
            && merged_w > 0
            && merged_w.saturating_mul(32) >= self.lines[idx].lb().max(1)
            && discovered_2pins.len() < max_2pins
            && !non_winners_copy_for_2pin.is_empty()
        {
            let pin_suit = if swept_n_pins == 1 {
                (0..4).find(|&s| (pe[s] | pw[s]) != 0).unwrap_or(0)
            } else {
                let mut win_lmask = [0u16; 4];
                for mst in &newly_merged {
                    for msi in mst.valid_shapes.iter_ones() {
                        let msh = self.ctx.shapes[msi];
                        for s in 0..4 {
                            win_lmask[s] |= 1u16 << msh[s];
                        }
                    }
                }
                (0..4)
                    .filter(|&s| self.ctx.opp_counts[s] >= 2)
                    .min_by_key(|&s| {
                        (
                            win_lmask[s].count_ones(),
                            std::cmp::Reverse(self.ctx.opp_counts[s]),
                        )
                    })
                    .unwrap_or(0)
            };
            discovered_pin_suit = Some(pin_suit);
            self.collect_mixed_shape_causal_refinements(
                idx,
                first_lead,
                pe,
                pw,
                pin_suit,
                &mut non_winners_copy_for_2pin,
                &mut discovered_2pins,
                &mut xor_discovered,
                max_2pins,
                budget,
            );
        }
        // Enqueue discovered 1-pin/2-pin causal refinements (plus same-suit Boolean completions
        // and symmetric 1-pin mirrors) into `lines[idx].queued_2pins` so individual steps stay
        // sub-second and all primary 1-pins promote in descending uncovered weight order.
        if swept_n_pins <= 1
            && (!discovered_2pins.is_empty() || !xor_discovered.is_empty())
            && !newly_merged.is_empty()
        {
            if !discovered_2pins.is_empty() {
                self.enqueue_discovered_causal_refinements(
                    idx,
                    pe,
                    pw,
                    swept_n_pins,
                    discovered_pin_suit,
                    discovered_2pins,
                );
            }
            if !xor_discovered.is_empty() {
                // Do not auto-enqueue the opposite side `(dpw, dpe)` for strategy-XOR 1-pins:
                // `(dpw, dpe)` already failed across all confirming shapes, and if `(dpe, dpw)`
                // merges, `try_resweep_line_active_pin` schedules its mirror anytime at `prev_b=1`.
                self.enqueue_discovered_causal_refinements(
                    idx,
                    pe,
                    pw,
                    swept_n_pins,
                    None,
                    xor_discovered,
                );
            }
            if swept_n_pins == 1 && is_root_1pin_spawn && self.lines[idx].combo.states.len() <= 2 {
                let pin_suit = (0..4).find(|&s| (pe[s] | pw[s]) != 0).unwrap_or(0);
                for _ in 0..4 {
                    // Sweep same-suit 2-pin completions (e.g. `♥J9(W)` + `♥J9(E)` under `♥J`)
                    // immediately while the root suit's strategy hints are hot; cross-suit 2-pins
                    // remain in `queued_2pins` for crisp promotion after primary 1-pins.
                    let top2 = self.lines[idx]
                        .queued_2pins
                        .iter()
                        .filter(|&(&(qpe, qpw), &w2)| {
                            !self.lines[idx].swept_pins.contains_key(&(qpe, qpw))
                                && w2 > 0
                                && count_pins(&qpe, &qpw) == 2
                                && (qpe[pin_suit] | qpw[pin_suit]).count_ones() == 2
                        })
                        .max_by_key(|&(_, &w2)| w2)
                        .map(|(&p, _)| p);
                    let Some((pe2, pw2)) = top2 else {
                        break;
                    };
                    self.lines[idx].queued_2pins.remove(&(pe2, pw2));
                    let pre2 = self.lines[idx].lb();
                    self.sweep_pin_with_hints(
                        idx,
                        pe2,
                        pw2,
                        budget.max(750_000),
                        false,
                        false,
                        true,
                    );
                    if self.lines[idx].lb() == pre2 {
                        break;
                    }
                }
            }
        }
    }

    /// Existential (any-strategy) unmergeability oracle via Lazy Viable-Move Pruning (`V_C`):
    /// returns `false` ONLY when mathematically proven that NO strategy winning `lines[idx].combo`
    /// can win ANY concrete layout in `r_after`. Zero fixed depth or budget caps!

    pub(super) fn sweep_causal_split_pins(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        r_st: &State,
        win_child: &State,
        win_ws: &[([SuitMask; 4], [SuitMask; 4])],
        loss_w: Option<([SuitMask; 4], [SuitMask; 4])>,
        sweep_b: u64,
    ) {
        let max_pin_sweep = 2u32.saturating_add(sat_u32(sweep_b / 1_000_000));
        let (r_pe, r_pw) = explicit_pins_relative_to_root(r_st, &self.root, self.ctx);
        let r_npins: u32 = r_pe.iter().chain(r_pw.iter()).map(|m| m.count_ones()).sum();
        let (c_pe, c_pw) = explicit_pins_relative_to_root(win_child, &self.root, self.ctx);
        let c_npins: u32 = c_pe.iter().chain(c_pw.iter()).map(|m| m.count_ones()).sum();
        let mut pins: Vec<([u16; 4], [u16; 4])> = Vec::new();
        if c_npins <= max_pin_sweep || c_npins == r_npins.saturating_add(1) {
            pins.push((c_pe, c_pw));
        }
        if r_npins <= max_pin_sweep {
            let solo_1pin_only = r_npins >= max_pin_sweep;
            for p in self.discover_causal_pins(
                idx,
                r_st,
                first_lead,
                win_ws,
                loss_w,
                r_pe,
                r_pw,
                sweep_b,
                solo_1pin_only,
            ) {
                if !pins.contains(&p) {
                    pins.push(p);
                }
            }
        }
        self.sweep_pin_list_with_1pin_promotion(idx, first_lead, r_st, pins, sweep_b);
    }

    /// Smoothly escalates per-pin sweep budgets (`init_pin_b -> 2× -> 4× -> ... -> target_b`)
    /// so a single deeply re-queued residual (`item.budget` in the multi-millions) never jumps a
    /// brand-new pin family directly to a multi-million-node multi-shape scan in one step, while
    /// keeping `init_pin_b` strictly unbounded with `steps_taken` for full anytime convergence.
    pub(super) fn stepped_pin_sweep_budget(
        &self,
        idx: usize,
        pe: [u16; 4],
        pw: [u16; 4],
        target_b: u64,
        direct_merge: bool,
    ) -> u64 {
        let base = if direct_merge { 800_000 } else { 400_000 };
        let init_pin_b = self
            .cfg
            .initial_leaf_budget
            .max(base)
            .saturating_mul(1u64.saturating_add(self.lines[idx].steps_taken / 16));
        let prev_b = self.lines[idx]
            .swept_pins
            .get(&(pe, pw))
            .copied()
            .unwrap_or(0);
        if prev_b == u64::MAX {
            return target_b;
        }
        prev_b.saturating_mul(2).max(init_pin_b).min(target_b)
    }

    pub(super) fn sweep_pin_list_with_1pin_promotion(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        r_st: &State,
        mut pins: Vec<([u16; 4], [u16; 4])>,
        sweep_b: u64,
    ) {
        let eff_cap_b = self
            .cfg
            .initial_leaf_budget
            .max(400_000)
            .saturating_mul(1u64.saturating_add(self.lines[idx].steps_taken / 16))
            .min(sweep_b);
        let max_pin_sweep = 2u32.saturating_add(sat_u32(eff_cap_b / 1_000_000));
        if pins.is_empty() {
            return;
        }
        let pre_spawn_lines = self.lines.len();
        let (r_pe, r_pw) = explicit_pins_relative_to_root(r_st, &self.root, self.ctx);
        let r_npins: u32 = r_pe.iter().chain(r_pw.iter()).map(|m| m.count_ones()).sum();
        // Disjunctive standalone 1-pin promotion (BEFORE `max_pin_sweep` filtering so 3rd/4th
        // disjunctive chances like `E:♦K` or `E:♣A` promote cleanly out of `>=2`-pin residuals):
        // when splitting a residual `r_st` that already carries context pins `(r_pe, r_pw)` (from
        // subtracting prior clauses like `[E:Q]`), test whether each newly discovered single-card
        // delta `(add_pe, add_pw)` is DD-sufficient on `r_st.valid_shapes` WITHOUT `(r_pe, r_pw)`.
        // If all OA(8,4,2,3) covering witnesses of `solo_st` win DD, sweep the standalone 1-pin
        // first so it harvests every compatible shape across the whole deal instead of `¬A ∧ B`.
        if r_npins >= 1 && r_st.valid_shapes.iter_ones().count() == 1 {
            let mut promoted: Vec<([u16; 4], [u16; 4])> = Vec::new();
            for &(p_pe, p_pw) in &pins {
                let add_pe = [
                    p_pe[0] & !r_pe[0],
                    p_pe[1] & !r_pe[1],
                    p_pe[2] & !r_pe[2],
                    p_pe[3] & !r_pe[3],
                ];
                let add_pw = [
                    p_pw[0] & !r_pw[0],
                    p_pw[1] & !r_pw[1],
                    p_pw[2] & !r_pw[2],
                    p_pw[3] & !r_pw[3],
                ];
                let add_n: u32 = add_pe.iter().chain(add_pw.iter()).map(|m| m.count_ones()).sum();
                if add_n != 1
                    || promoted.contains(&(add_pe, add_pw))
                    || pins.contains(&(add_pe, add_pw))
                    || self.lines[idx]
                        .swept_pins
                        .get(&(add_pe, add_pw))
                        .is_some_and(|&prev_b| prev_b >= sweep_b)
                {
                    continue;
                }
                let Some(solo_st) = build_state_with_explicit_pins(
                    &self.root,
                    self.ctx,
                    r_st.valid_shapes,
                    &add_pe,
                    &add_pw,
                ) else {
                    continue;
                };
                let Some(solo_after) = apply_root_lead(&solo_st, self.ctx, first_lead) else {
                    continue;
                };
                let sh = SharedState::from_state(&solo_after, self.ctx);
                let cov = self.extract_covering_witnesses(&solo_after);
                let all_win = !cov.is_empty()
                    && cov.iter().all(|&(ew, ww)| {
                        self.dd_concrete.reset_search_limits(Some(60_000));
                        let (ok, _) = self
                            .dd_concrete
                            .can_make(&sh.to_dd_state(ew, ww), self.target);
                        !self.dd_concrete.aborted() && ok
                    });
                if all_win {
                    promoted.push((add_pe, add_pw));
                }
            }
            if !promoted.is_empty() {
                promoted.extend(pins);
                pins = promoted;
            }
        }
        pins.retain(|&(pe, pw)| {
            pe.iter().chain(pw.iter()).map(|m| m.count_ones()).sum::<u32>() <= max_pin_sweep
        });
        if pins.is_empty() {
            return;
        }
        let mut promoted_merged: Vec<([u16; 4], [u16; 4])> = Vec::new();
        let max_sync_sweeps = 2usize.saturating_add(sat_usize(eff_cap_b / 800_000));
        let mut sync_sweeps = 0usize;
        for (p_pe, p_pw) in pins {
            let p_npins: u32 = p_pe.iter().chain(p_pw.iter()).map(|m| m.count_ones()).sum();
            // Skip redundant `r ∧ add` once its standalone 1-pin superset `add` already merged.
            if p_npins > 1
                && promoted_merged.iter().any(|&(ae, aw)| {
                    (0..4).all(|s| (p_pe[s] & ae[s]) == ae[s] && (p_pw[s] & aw[s]) == aw[s])
                })
            {
                continue;
            }
            if self.lines[idx]
                .swept_pins
                .get(&(p_pe, p_pw))
                .is_some_and(|&prev_b| prev_b >= sweep_b)
            {
                continue;
            }
            // Keep per-step latency crisp when a split yields many candidate pins: defer overflow
            // 1/2-pins into `queued_2pins` for immediate priority promotion (1-pins at `prev_b = 0`,
            // 2-pins at `prev_b = 1`) on subsequent expansion ticks; `max_sync_sweeps` scales -> ∞.
            if sync_sweeps >= max_sync_sweeps {
                if p_npins <= 2 && !self.lines[idx].swept_pins.contains_key(&(p_pe, p_pw)) {
                    let live = self.root.valid_shapes.and_not(self.dead_shapes);
                    let w2 = build_state_with_explicit_pins(&self.root, self.ctx, live, &p_pe, &p_pw)
                        .map_or(0, |s2| {
                            uncovered_weight_vs_combo(&self.root, self.ctx, &s2, &self.lines[idx].combo)
                        });
                    if w2 > 0 {
                        let e = self.lines[idx].queued_2pins.entry((p_pe, p_pw)).or_insert(0);
                        *e = (*e).max(w2);
                    }
                }
                continue;
            }
            sync_sweeps += 1;
            let pin_b = self.stepped_pin_sweep_budget(idx, p_pe, p_pw, sweep_b, false);
            let can_spawn = self.lines.len() == pre_spawn_lines;
            let pre_lb = self.lines[idx].lb();
            self.sweep_pin_with_hints(idx, p_pe, p_pw, pin_b, false, can_spawn, true);
            let p_gain = self.lines[idx].lb().saturating_sub(pre_lb);
            if p_npins == 1 && p_gain > 0 {
                if r_npins >= 1 {
                    promoted_merged.push((p_pe, p_pw));
                }
                if p_gain.saturating_mul(32) >= pre_lb.max(1)
                    && !self.lines[idx].swept_pins.contains_key(&(p_pw, p_pe))
                {
                    let warm_mir = sync_sweeps < max_sync_sweeps
                        && self.lines[idx].lb().saturating_mul(6) < self.total_layouts;
                    if warm_mir {
                        sync_sweeps += 1;
                    }
                    let mir_b = self.stepped_pin_sweep_budget(idx, p_pw, p_pe, sweep_b, false);
                    self.sweep_pin_with_hints(idx, p_pw, p_pe, mir_b, false, false, warm_mir);
                }
            }
        }
    }

    /// Enqueues the remaining 3 Boolean truth-table cells over the 2 cards of `(pe, pw)` and, when
    /// `run_pivots` is `true`, pivots through each 1-pin factor `x` and `y` on its heaviest
    /// uncovered shape (~2ms concrete DD) to discover and enqueue sibling 2-pin conjunctions
    /// `(x ∧ z)` and `(y ∧ w)` (e.g. "any 2 of N" finesses/stoppers on partscores and games).
    pub(super) fn enqueue_2pin_completion_and_pivots(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        pe: [u16; 4],
        pw: [u16; 4],
        budget: u64,
        run_pivots: bool,
    ) {
        let mut bits: [(usize, u16); 2] = [(0, 0); 2];
        let mut bi = 0usize;
        for s in 0..4 {
            let mut m = pe[s] | pw[s];
            while m != 0 && bi < 2 {
                let b = 1u16 << (m.trailing_zeros() as u8);
                m ^= b;
                bits[bi] = (s, b);
                bi += 1;
            }
        }
        if bi != 2 {
            return;
        }
        let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
        // Pick the heaviest live shape to DD-screen the 3 sibling truth-table cells (~0.3ms total)
        // so DD-dead anti-cells `¬x ∧ ¬y` do not queue ahead of live cells like `x ∧ ¬y`.
        let cell_dd_b = (budget / 12).max(60_000);
        for mask in 0..4u8 {
            let mut ce = [0u16; 4];
            let mut cw = [0u16; 4];
            for (k, &(sk, bk)) in bits.iter().enumerate() {
                if (mask & (1 << k)) != 0 {
                    ce[sk] |= bk;
                } else {
                    cw[sk] |= bk;
                }
            }
            if (ce, cw) == (pe, pw) || self.lines[idx].swept_pins.contains_key(&(ce, cw)) {
                continue;
            }
            let top_cell = live_shapes
                .iter_ones()
                .filter_map(|si| {
                    let mut one = ShapeSet::EMPTY;
                    one.set(si);
                    let cst = build_state_with_explicit_pins(&self.root, self.ctx, one, &ce, &cw)?;
                    Some((count_layouts(&cst, self.ctx), cst))
                })
                .max_by_key(|&(w, _)| w);
            if let Some((_, cst)) = top_cell {
                if let Some(ca) = apply_root_lead(&cst, self.ctx, first_lead) {
                    let sh = SharedState::from_state(&ca, self.ctx);
                    let mut saw_loss = false;
                    for (ew, ww) in self.extract_covering_witnesses(&ca) {
                        self.dd_concrete.reset_search_limits(Some(cell_dd_b));
                        let (ok, _) = self
                            .dd_concrete
                            .can_make(&sh.to_dd_state(ew, ww), self.target);
                        if !self.dd_concrete.aborted() && !ok {
                            if let Some(si) = cst.valid_shapes.iter_ones().next() {
                                self.record_dd_loss_witness(first_lead, si, (ew, ww));
                            }
                            saw_loss = true;
                            break;
                        }
                    }
                    if saw_loss {
                        continue;
                    }
                }
            }
            if (ce, cw) != (pe, pw) && !self.lines[idx].swept_pins.contains_key(&(ce, cw)) {
                let w2 = build_state_with_explicit_pins(&self.root, self.ctx, live_shapes, &ce, &cw)
                    .map_or(0, |st2| {
                        uncovered_weight_vs_combo(&self.root, self.ctx, &st2, &self.lines[idx].combo)
                    });
                if w2 > 0 {
                    let e = self.lines[idx].queued_2pins.entry((ce, cw)).or_insert(0);
                    *e = (*e).max(w2);
                }
            }
        }
        if run_pivots {
            self.enqueue_1pin_factor_relaxations_and_pivots(idx, first_lead, pe, pw, budget);
        }
    }

    /// Strictly order-preserving rank-relabeling-invariant same-suit adjacent-tenace promotion
    /// Purely order-preserving (rank-relabeling-invariant) adjacent-pin substitution for
    /// `1..=2`-pin families:
    /// - Upward (when `(pe, pw)` merged `< 1/8` of candidate weight): lowest floating opponent card
    ///   `r_up > r` separated by at least one N/S card (e.g. short-drop pin -> primary higher pin).
    /// - Downward (when a `1..=2`-pin merged substantially): highest floating opponent card
    ///   `r_dn < r` with at least one N/S card below `r`, verified DD-clean on the disjoint cell
    ///   `¬r ∧ r_dn` (exposing both touching-equal split-pin disjunctions `(x_1 ∨ x_2) ∧ y` and
    ///   tenace-separated double-finesse disjunctions with zero rank constants).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn promote_adjacent_tenace_pins(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        pe: [u16; 4],
        pw: [u16; 4],
        swept_n_pins: u32,
        merged_w: u128,
        total_cand_weight: u128,
        pre_merge_lb: u128,
        budget: u64,
        allow_eager: bool,
    ) {
        let try_up = merged_w.saturating_mul(8) < total_cand_weight;
        let try_dn = (swept_n_pins == 1 || swept_n_pins == 2)
            && merged_w.saturating_mul(4) >= pre_merge_lb.max(1);
        if !try_up && !try_dn {
            return;
        }
        let ns_union = [
            self.root.ns_cards[0][0] | self.root.ns_cards[1][0],
            self.root.ns_cards[0][1] | self.root.ns_cards[1][1],
            self.root.ns_cards[0][2] | self.root.ns_cards[1][2],
            self.root.ns_cards[0][3] | self.root.ns_cards[1][3],
        ];
        let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
        let dd_b = (budget / 12).max(60_000);
        let mut eager_up: Option<([u16; 4], [u16; 4])> = None;
        let mut eager_up_w = 0u128;

        for s in 0..4 {
            let fl_s = self.root.floating[s] & !(pe[s] | pw[s]);
            if fl_s == 0 || ns_union[s] == 0 {
                continue;
            }
            for is_e in [false, true] {
                let mut m = if is_e { pe[s] } else { pw[s] };
                while m != 0 {
                    let r = 15 - m.leading_zeros() as u8;
                    let b = 1u16 << r;
                    m ^= b;

                    // 1. Upward: lowest floating opponent card `r_up > r` across >= 1 N/S card.
                    if try_up {
                        let mut above = fl_s & !(((1u16 << r) << 1) - 1);
                        let mut sub_b = 0u16;
                        while above != 0 {
                            let r_up = above.trailing_zeros() as u8;
                            let bu = 1u16 << r_up;
                            above ^= bu;
                            let between = (bu - 1) & !((b << 1) - 1);
                            if (ns_union[s] & between) != 0 {
                                sub_b = bu;
                                break;
                            }
                        }
                        if sub_b != 0 {
                            let (mut upe, mut upw) = (pe, pw);
                            if is_e {
                                upe[s] = (upe[s] & !b) | sub_b;
                            } else {
                                upw[s] = (upw[s] & !b) | sub_b;
                            }
                            if !self.lines[idx].swept_pins.contains_key(&(upe, upw)) {
                                if let Some((uw, one_st)) =
                                    self.heaviest_uncovered_pin_shape(idx, live_shapes, &upe, &upw)
                                {
                                    if self.pin_shape_all_dd_win(first_lead, &one_st, dd_b) {
                                        let total_uw = build_state_with_explicit_pins(
                                            &self.root,
                                            self.ctx,
                                            live_shapes,
                                            &upe,
                                            &upw,
                                        )
                                        .map_or(uw, |st2| {
                                            uncovered_weight_vs_combo(
                                                &self.root,
                                                self.ctx,
                                                &st2,
                                                &self.lines[idx].combo,
                                            )
                                        });
                                        if total_uw > 0 {
                                            let e = self.lines[idx]
                                                .queued_2pins
                                                .entry((upe, upw))
                                                .or_insert(0);
                                            *e = (*e).max(total_uw);
                                            if total_uw > eager_up_w {
                                                eager_up_w = total_uw;
                                                eager_up = Some((upe, upw));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // 2. Downward: highest floating opponent card `r_dn < r` above or straddling at
                    //    least one N/S card (`(ns_union[s] & (b - 1)) != 0`), covering both touching
                    //    split-pin equals and tenace-separated siblings; verified DD-clean on the
                    //    strictly disjoint cell `¬b ∧ dn_b` before queueing.
                    if try_dn && r > 0 && (ns_union[s] & (b - 1)) != 0 {
                        let below = fl_s & (b - 1);
                        let dn_b = if below != 0 {
                            1u16 << (15 - below.leading_zeros() as u8)
                        } else {
                            0
                        };
                        if dn_b != 0 {
                            let (mut dpe, mut dpw) = (pe, pw);
                            let (mut tpe, mut tpw) = (pe, pw);
                            if is_e {
                                dpe[s] = (dpe[s] & !b) | dn_b;
                                tpe[s] = (tpe[s] & !b) | dn_b;
                                tpw[s] |= b;
                            } else {
                                dpw[s] = (dpw[s] & !b) | dn_b;
                                tpw[s] = (tpw[s] & !b) | dn_b;
                                tpe[s] |= b;
                            }
                            if !self.lines[idx].swept_pins.contains_key(&(dpe, dpw)) {
                                if let Some((_, test_st)) =
                                    self.heaviest_uncovered_pin_shape(idx, live_shapes, &tpe, &tpw)
                                {
                                    if self.pin_shape_all_dd_win(first_lead, &test_st, dd_b) {
                                        let total_uw = build_state_with_explicit_pins(
                                            &self.root,
                                            self.ctx,
                                            live_shapes,
                                            &dpe,
                                            &dpw,
                                        )
                                        .map_or(0, |st2| {
                                            uncovered_weight_vs_combo(
                                                &self.root,
                                                self.ctx,
                                                &st2,
                                                &self.lines[idx].combo,
                                            )
                                        });
                                        if total_uw > 0 {
                                            let e = self.lines[idx]
                                                .queued_2pins
                                                .entry((dpe, dpw))
                                                .or_insert(0);
                                            *e = (*e).max(total_uw);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // When a fresh low-coverage line (`< 1/16`, `forbidden`-clean) bootstrapped on a short-drop
        // pin (like `W:♠K ∧ W:♦J` on stiff `E:♦K`) and its direct upward promotion (`W:♠K ∧ W:♦K`)
        // is 100% DD-clean on the heaviest shape, sweep it immediately so the primary core replaces
        // or expands the sliver before the line loses priority!
        if allow_eager && swept_n_pins == 2 {
            if let Some((upe, upw)) = eager_up {
                let cur_lb = self.lines[idx].lb();
                if self.lines[idx].forbidden.is_empty()
                    && cur_lb.saturating_mul(16) < self.total_layouts
                    && eager_up_w > cur_lb.saturating_mul(4)
                    && !self.lines[idx].swept_pins.contains_key(&(upe, upw))
                {
                    self.lines[idx].queued_2pins.remove(&(upe, upw));
                    let next_b = budget
                        .saturating_mul(2)
                        .max(self.cfg.initial_leaf_budget.saturating_mul(2).max(800_000));
                    self.sweep_pin_with_hints(idx, upe, upw, next_b, false, true, true);
                }
            }
        }
    }

    fn heaviest_uncovered_pin_shape(
        &self,
        idx: usize,
        live_shapes: ShapeSet,
        pe: &[u16; 4],
        pw: &[u16; 4],
    ) -> Option<(u128, State)> {
        live_shapes
            .iter_ones()
            .filter_map(|si| {
                let mut one = ShapeSet::EMPTY;
                one.set(si);
                let st = build_state_with_explicit_pins(&self.root, self.ctx, one, pe, pw)?;
                let uw = uncovered_weight_vs_combo(&self.root, self.ctx, &st, &self.lines[idx].combo);
                (uw > 0).then_some((uw, st))
            })
            .max_by_key(|&(uw, _)| uw)
    }

    fn pin_shape_all_dd_win(&mut self, first_lead: Option<Card>, st: &State, dd_b: u64) -> bool {
        let Some(after) = apply_root_lead(st, self.ctx, first_lead) else {
            return false;
        };
        let sh = SharedState::from_state(&after, self.ctx);
        let ws = extract_up_to_two_witnesses(&after, self.ctx);
        !ws.is_empty()
            && ws.iter().all(|&(ew, ww)| {
                self.dd_concrete.reset_search_limits(Some(dd_b));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&sh.to_dd_state(ew, ww), self.target);
                !self.dd_concrete.aborted() && ok
            })
    }

    /// For each contiguous-run-top explicit 1-pin factor `x` of a `>= 2`-pin state `(pe, pw)`,
    /// tests `x` on its heaviest uncovered shape (~0.5ms concrete DD):
    /// - If every extreme and strength-2 covering witness wins DD, enqueues standalone 1-pin `x`
    ///   for top-priority promotion (e.g. `W:♣Q` on `3-3` after spawning on `W:♣QJ` `4-2`).
    /// - If mixed, enqueues every causal 2-pin refinement `x ∧ z` (both 2-pin subset relaxations
    ///   of `>= 3`-pin bootstrap seeds and sibling "any 2 of N" conjunctions).
    fn enqueue_1pin_factor_relaxations_and_pivots(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        pe: [u16; 4],
        pw: [u16; 4],
        budget: u64,
    ) {
        let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
        let enqueue = |this: &mut Self, ce: [u16; 4], cw: [u16; 4]| {
            if (ce, cw) == (pe, pw) || this.lines[idx].swept_pins.contains_key(&(ce, cw)) {
                return;
            }
            let w2 = build_state_with_explicit_pins(&this.root, self.ctx, live_shapes, &ce, &cw)
                .map_or(0, |st2| {
                    uncovered_weight_vs_combo(&this.root, self.ctx, &st2, &this.lines[idx].combo)
                });
            if w2 > 0 {
                let e = this.lines[idx].queued_2pins.entry((ce, cw)).or_insert(0);
                *e = (*e).max(w2);
            }
        };
        let mut factors: Vec<(u8, usize, u16, bool)> = Vec::new();
        for s in 0..4 {
            for (is_e, mask) in [(true, pe[s]), (false, pw[s])] {
                let mut m = self.root.run_top_mask(s, mask);
                while m != 0 {
                    let r = 15 - m.leading_zeros() as u8;
                    let b = 1u16 << r;
                    m ^= b;
                    factors.push((self.root.higher_live_count(s, r), s, b, is_e));
                }
            }
        }
        factors.sort_unstable_by_key(|&(hl, s, _, is_e)| (hl, s, !is_e));
        let pivot_dd_b = (budget / 12).max(60_000);
        for &(_, sk, bk, is_e) in &factors {
            let (mut fpe, mut fpw) = ([0u16; 4], [0u16; 4]);
            if is_e {
                fpe[sk] = bk;
            } else {
                fpw[sk] = bk;
            }
            let best_f = live_shapes
                .iter_ones()
                .filter_map(|si| {
                    let mut one = ShapeSet::EMPTY;
                    one.set(si);
                    let fst =
                        build_state_with_explicit_pins(&self.root, self.ctx, one, &fpe, &fpw)?;
                    let uw = uncovered_weight_vs_combo(
                        &self.root,
                        self.ctx,
                        &fst,
                        &self.lines[idx].combo,
                    );
                    (uw > 0).then_some((uw, fst))
                })
                .max_by_key(|&(uw, _)| uw);
            let Some((_, fst)) = best_f else {
                continue;
            };
            let Some(f_after) = apply_root_lead(&fst, self.ctx, first_lead) else {
                continue;
            };
            let f_shared = SharedState::from_state(&f_after, self.ctx);
            let f_ws = extract_up_to_two_witnesses(&f_after, self.ctx);
            let mut f_wins: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
            let mut f_loss: Option<([SuitMask; 4], [SuitMask; 4])> = None;
            for &(ew, ww) in &f_ws {
                self.dd_concrete.reset_search_limits(Some(pivot_dd_b));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&f_shared.to_dd_state(ew, ww), self.target);
                if !self.dd_concrete.aborted() {
                    if ok {
                        f_wins.push((ew, ww));
                    } else if f_loss.is_none() {
                        f_loss = Some((ew, ww));
                    }
                }
            }
            if f_wins.is_empty() && f_loss.is_some() {
                if let Some((ew, ww)) = high_to_east_witness(&f_after, self.ctx) {
                    if !f_ws.contains(&(ew, ww)) {
                        self.dd_concrete.reset_search_limits(Some(pivot_dd_b));
                        let (ok, _) = self
                            .dd_concrete
                            .can_make(&f_shared.to_dd_state(ew, ww), self.target);
                        if !self.dd_concrete.aborted() && ok {
                            f_wins.push((ew, ww));
                        }
                    }
                }
            }
            if f_loss.is_none() && !f_wins.is_empty() {
                for &(ew, ww) in &self.extract_covering_witnesses(&f_after) {
                    if f_ws.contains(&(ew, ww)) {
                        continue;
                    }
                    self.dd_concrete.reset_search_limits(Some(pivot_dd_b));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&f_shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() && !ok {
                        f_loss = Some((ew, ww));
                        break;
                    }
                }
            }
            if let Some(lw) = f_loss {
                let one_sh = fst.valid_shapes;
                for (p2e, p2w) in self.discover_causal_pins(
                    idx,
                    &fst,
                    first_lead,
                    &f_wins,
                    Some(lw),
                    fpe,
                    fpw,
                    budget,
                    false,
                ) {
                    if !self.try_promote_deconditioned_pin(
                        idx,
                        first_lead,
                        one_sh,
                        fpe,
                        fpw,
                        p2e,
                        p2w,
                        1,
                        pivot_dd_b,
                    ) {
                        if (p2e, p2w) != (pe, pw)
                            && !self.lines[idx].swept_pins.contains_key(&(p2e, p2w))
                        {
                            let mut w2 = build_state_with_explicit_pins(
                                &self.root,
                                self.ctx,
                                live_shapes,
                                &p2e,
                                &p2w,
                            )
                            .map_or(0, |st2| {
                                uncovered_weight_vs_combo(
                                    &self.root,
                                    self.ctx,
                                    &st2,
                                    &self.lines[idx].combo,
                                )
                            });
                            // Down-weight partial pivots that still fail concrete DD on `one_sh`
                            // so 100% DD-clean 2-pins (like split-pin siblings) always sweep first.
                            if w2 > 0
                                && build_state_with_explicit_pins(
                                    &self.root, self.ctx, one_sh, &p2e, &p2w,
                                )
                                .is_some_and(|p2s| {
                                    !self.pin_shape_all_dd_win(first_lead, &p2s, pivot_dd_b)
                                })
                            {
                                w2 = (w2 / 4).max(1);
                            }
                            if w2 > 0 {
                                let e = self.lines[idx]
                                    .queued_2pins
                                    .entry((p2e, p2w))
                                    .or_insert(0);
                                *e = (*e).max(w2);
                            }
                        }
                    }
                }
            } else if !f_wins.is_empty() {
                enqueue(self, fpe, fpw);
            }
        }
    }

    /// Given a causal pin `(p2e, p2w)` discovered under conditioning `(cond_pe, cond_pw)` on
    /// single shape `one_sh`, extracts the new pin `y = p2 \ cond`: if `y` is an unswept `<= max_np`
    /// pin that passes dual-polarity concrete DD on `one_sh` without needing `cond`, enqueues the
    /// standalone `y` directly (covering both `cond ∧ y` and `¬cond ∧ y` and enabling clean 1/2-pin
    /// fallbacks and core supersedes).
    #[allow(clippy::too_many_arguments)]
    fn try_promote_deconditioned_pin(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        one_sh: ShapeSet,
        cond_pe: [u16; 4],
        cond_pw: [u16; 4],
        p2e: [u16; 4],
        p2w: [u16; 4],
        max_np: u32,
        dd_b: u64,
    ) -> bool {
        let ye = [
            p2e[0] & !cond_pe[0],
            p2e[1] & !cond_pe[1],
            p2e[2] & !cond_pe[2],
            p2e[3] & !cond_pe[3],
        ];
        let yw = [
            p2w[0] & !cond_pw[0],
            p2w[1] & !cond_pw[1],
            p2w[2] & !cond_pw[2],
            p2w[3] & !cond_pw[3],
        ];
        let y_np = count_pins(&ye, &yw);
        if y_np == 0 || y_np > max_np || self.lines[idx].swept_pins.contains_key(&(ye, yw)) {
            return false;
        }
        let Some(yst) = build_state_with_explicit_pins(&self.root, self.ctx, one_sh, &ye, &yw)
        else {
            return false;
        };
        let Some(ya) = apply_root_lead(&yst, self.ctx, first_lead) else {
            return false;
        };
        let ysh = SharedState::from_state(&ya, self.ctx);
        let mut yws = extract_up_to_two_witnesses(&ya, self.ctx);
        if let Some(hi_w) = high_to_east_witness(&ya, self.ctx) {
            if !yws.contains(&hi_w) {
                yws.push(hi_w);
            }
        }
        let mut y_clean = !yws.is_empty()
            && yws.iter().all(|&(ew, ww)| {
                self.dd_concrete.reset_search_limits(Some(dd_b));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&ysh.to_dd_state(ew, ww), self.target);
                !self.dd_concrete.aborted() && ok
            });
        // For standalone 1-pin promotions, also verify the mixed-suit covering witnesses so a
        // 1-pin that won only via correlated all-high-in-one-hand side cards never jumps the queue.
        if y_clean && y_np == 1 {
            for (ew, ww) in self.extract_covering_witnesses(&ya) {
                if yws.contains(&(ew, ww)) {
                    continue;
                }
                self.dd_concrete.reset_search_limits(Some(dd_b));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&ysh.to_dd_state(ew, ww), self.target);
                if self.dd_concrete.aborted() || !ok {
                    y_clean = false;
                    break;
                }
            }
        }
        if !y_clean {
            return false;
        }
        let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
        let wy = build_state_with_explicit_pins(&self.root, self.ctx, live_shapes, &ye, &yw)
            .map_or(0, |s1| {
                uncovered_weight_vs_combo(&self.root, self.ctx, &s1, &self.lines[idx].combo)
            });
        if wy == 0 {
            return false;
        }
        let e = self.lines[idx].queued_2pins.entry((ye, yw)).or_insert(0);
        *e = (*e).max(wy);
        true
    }

    /// Probes the complement `¬x = (pw, pe)` of a newly merged 1-pin `x = (pe, pw)` on its single
    /// heaviest uncovered live shape (~0.5ms concrete DD) to discover disjunctive fallback chances
    /// when `x` is offside (second-level double-finesse cards, alternative suit finesses, and
    /// `¬x ∧ y` fallback conjunctions), promoting clean standalone 1-pins `y` at top priority.
    pub(super) fn enqueue_1pin_complement_fallbacks(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        pe: [u16; 4],
        pw: [u16; 4],
        budget: u64,
    ) {
        let (cpe, cpw) = (pw, pe);
        let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
        let Some((_, cst)) = live_shapes
            .iter_ones()
            .filter_map(|si| {
                let mut one = ShapeSet::EMPTY;
                one.set(si);
                let st = build_state_with_explicit_pins(&self.root, self.ctx, one, &cpe, &cpw)?;
                let uw =
                    uncovered_weight_vs_combo(&self.root, self.ctx, &st, &self.lines[idx].combo);
                (uw > 0).then_some((uw, st))
            })
            .max_by_key(|&(uw, _)| uw)
        else {
            return;
        };
        let Some(c_after) = apply_root_lead(&cst, self.ctx, first_lead) else {
            return;
        };
        let dd_b = (budget / 12).max(60_000);
        let sh = SharedState::from_state(&c_after, self.ctx);
        let ws = extract_up_to_two_witnesses(&c_after, self.ctx);
        let mut wins: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
        let mut loss: Option<([SuitMask; 4], [SuitMask; 4])> = None;
        for &(ew, ww) in &ws {
            self.dd_concrete.reset_search_limits(Some(dd_b));
            let (ok, _) = self
                .dd_concrete
                .can_make(&sh.to_dd_state(ew, ww), self.target);
            if !self.dd_concrete.aborted() {
                if ok {
                    wins.push((ew, ww));
                } else if loss.is_none() {
                    loss = Some((ew, ww));
                }
            }
        }
        if loss.is_none() && !wins.is_empty() {
            for &(ew, ww) in &self.extract_covering_witnesses(&c_after) {
                if ws.contains(&(ew, ww)) {
                    continue;
                }
                self.dd_concrete.reset_search_limits(Some(dd_b));
                let (ok, _) = self
                    .dd_concrete
                    .can_make(&sh.to_dd_state(ew, ww), self.target);
                if !self.dd_concrete.aborted() && !ok {
                    loss = Some((ew, ww));
                    break;
                }
            }
        }
        let Some(lw) = loss else {
            return;
        };
        if wins.is_empty() {
            if let Some((ew, ww)) = high_to_east_witness(&c_after, self.ctx) {
                if !ws.contains(&(ew, ww)) {
                    self.dd_concrete.reset_search_limits(Some(dd_b));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&sh.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() && ok {
                        wins.push((ew, ww));
                    }
                }
            }
        }
        let cands = self.discover_causal_pins(
            idx, &cst, first_lead, &wins, Some(lw), cpe, cpw, budget, false,
        );
        let one_sh = cst.valid_shapes;
        let mut drilled_2pin = false;
        for (p2e, p2w) in cands {
            let promoted_1pin = self.try_promote_deconditioned_pin(
                idx, first_lead, one_sh, cpe, cpw, p2e, p2w, 1, dd_b,
            );
            if promoted_1pin {
                continue;
            }
            if count_pins(&p2e, &p2w) != 2 {
                continue;
            }
            // Check whether `¬x ∧ y` is already DD-clean on `one_sh` or requires one more side-suit
            // pin `z` (`¬x ∧ y ∧ z`, e.g. a 2-card fallback chance `y ∧ z` when primary 1-pin `x`
            // fails): if `y ∧ z` holds independently of `¬x`, enqueue clean 2-pin `y ∧ z` directly.
            let mut p2_loss: Option<([SuitMask; 4], [SuitMask; 4])> = None;
            let mut p2_wins: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
            let mut p2_st_opt: Option<State> = None;
            if !drilled_2pin {
                if let Some(s2) =
                    build_state_with_explicit_pins(&self.root, self.ctx, one_sh, &p2e, &p2w)
                {
                    if let Some(s2a) = apply_root_lead(&s2, self.ctx, first_lead) {
                        let sh2 = SharedState::from_state(&s2a, self.ctx);
                        for (ew, ww) in extract_up_to_two_witnesses(&s2a, self.ctx) {
                            self.dd_concrete.reset_search_limits(Some(dd_b));
                            let (ok, _) = self
                                .dd_concrete
                                .can_make(&sh2.to_dd_state(ew, ww), self.target);
                            if !self.dd_concrete.aborted() {
                                if ok {
                                    p2_wins.push((ew, ww));
                                } else if p2_loss.is_none() {
                                    p2_loss = Some((ew, ww));
                                }
                            }
                        }
                        p2_st_opt = Some(s2);
                    }
                }
            }
            if let (Some(s2), Some(lw2)) = (p2_st_opt, p2_loss) {
                drilled_2pin = true;
                for (p3e, p3w) in self.discover_causal_pins(
                    idx, &s2, first_lead, &p2_wins, Some(lw2), p2e, p2w, budget, false,
                ) {
                    self.try_promote_deconditioned_pin(
                        idx, first_lead, one_sh, cpe, cpw, p3e, p3w, 2, dd_b,
                    );
                }
            }
            if !self.lines[idx].swept_pins.contains_key(&(p2e, p2w)) {
                let w2 = build_state_with_explicit_pins(
                    &self.root,
                    self.ctx,
                    live_shapes,
                    &p2e,
                    &p2w,
                )
                .map_or(0, |s2| {
                    uncovered_weight_vs_combo(&self.root, self.ctx, &s2, &self.lines[idx].combo)
                });
                if w2 > 0 {
                    let e = self.lines[idx].queued_2pins.entry((p2e, p2w)).or_insert(0);
                    *e = (*e).max(w2);
                }
            }
        }
    }

    /// Enqueues causal 2-pin refinements (~2ms DD, zero synchronous sub-sweeps) after a 1-pin
    /// line was synthesized via `try_same_family_chunked_core_upgrade` instead of
    /// `sweep_pin_with_hints`, so follow-up conjunctions (e.g. `x ∧ y` on uncovered breaks)
    /// populate `queued_2pins` immediately.
    pub(super) fn enqueue_1pin_refinements_after_chunked_spawn(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        pe: [u16; 4],
        pw: [u16; 4],
        budget: u64,
    ) {
        let Some(pin_suit) = (0..4).find(|&s| (pe[s] | pw[s]) != 0) else {
            return;
        };
        let mut non_winners: Vec<(u128, State, State)> = Vec::new();
        for sidx in self.root.valid_shapes.iter_ones() {
            if self.dead_shapes.contains(sidx) {
                continue;
            }
            let mut one_sh = ShapeSet::EMPTY;
            one_sh.set(sidx);
            let Some(sh_st) =
                build_state_with_explicit_pins(&self.root, self.ctx, one_sh, &pe, &pw)
            else {
                continue;
            };
            for piece_st in self.subtract_forbidden(&sh_st, &self.lines[idx].forbidden) {
                let uncov = uncovered_weight_vs_combo(
                    &self.root,
                    self.ctx,
                    &piece_st,
                    &self.lines[idx].combo,
                );
                if uncov == 0 {
                    continue;
                }
                if let Some(probe) = apply_root_lead(&piece_st, self.ctx, first_lead) {
                    non_winners.push((uncov, piece_st, probe));
                }
            }
        }
        if non_winners.is_empty() {
            return;
        }
        let max_2pins = 4usize.saturating_add(sat_usize(budget / 500_000));
        let mut discovered: Vec<([u16; 4], [u16; 4])> = Vec::new();
        let mut dummy_xor = Vec::new();
        self.collect_mixed_shape_causal_refinements(
            idx,
            first_lead,
            pe,
            pw,
            pin_suit,
            &mut non_winners,
            &mut discovered,
            &mut dummy_xor,
            max_2pins,
            budget,
        );
        if !discovered.is_empty() {
            self.enqueue_discovered_causal_refinements(
                idx,
                pe,
                pw,
                1,
                Some(pin_suit),
                discovered,
            );
        }
    }

    /// Diversifies across `pin_suit` lengths among `non_winners` and discovers causal 1/2-pin
    /// refinements via fast concrete DD witness flips (both `WIN -> LOSS` and dual `LOSS -> WIN`).
    #[allow(clippy::too_many_arguments)]
    fn collect_mixed_shape_causal_refinements(
        &mut self,
        idx: usize,
        first_lead: Option<Card>,
        pe: [u16; 4],
        pw: [u16; 4],
        pin_suit: usize,
        non_winners: &mut [(u128, State, State)],
        discovered: &mut Vec<([u16; 4], [u16; 4])>,
        xor_discovered: &mut Vec<([u16; 4], [u16; 4])>,
        max_2pins: usize,
        budget: u64,
    ) {
        non_winners.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let max_mixed = 2usize.saturating_add(sat_usize(budget / 600_000));
        let max_probes = max_mixed.saturating_mul(2);
        let pin2_dd_b = (budget / 12).max(60_000);
        let mut mixed_checked = 0usize;
        let mut probes_checked = 0usize;
        let mut seen_len_mask = 0u16;
        let mut xor_hints_loaded = false;
        let mut xor_probes = 0usize;
        for diversify in [true, false] {
            for &(_, sh_st, probe) in non_winners.iter() {
                if mixed_checked >= max_mixed
                    || probes_checked >= max_probes
                    || discovered.len() >= max_2pins
                {
                    break;
                }
                let Some(sidx) = sh_st.valid_shapes.iter_ones().next() else {
                    continue;
                };
                let pbit = 1u16 << self.ctx.shapes[sidx][pin_suit];
                if diversify && (seen_len_mask & pbit) != 0 {
                    continue;
                }
                probes_checked += 1;
                let shared = SharedState::from_state(&probe, self.ctx);
                let ws = extract_up_to_two_witnesses(&probe, self.ctx);
                let mut dd_wins: Vec<([SuitMask; 4], [SuitMask; 4])> = Vec::new();
                let mut dd_loss: Option<([SuitMask; 4], [SuitMask; 4])> = None;
                for &(ew, ww) in &ws {
                    self.dd_concrete.reset_search_limits(Some(pin2_dd_b));
                    let (ok, _) = self
                        .dd_concrete
                        .can_make(&shared.to_dd_state(ew, ww), self.target);
                    if !self.dd_concrete.aborted() {
                        if ok {
                            dd_wins.push((ew, ww));
                        } else if dd_loss.is_none() {
                            dd_loss = Some((ew, ww));
                        }
                    }
                }
                let n_fl_p: u32 = probe.floating.iter().map(|m| m.count_ones()).sum();
                if dd_wins.is_empty() && dd_loss.is_some() {
                    if let Some((ew, ww)) = high_to_east_witness(&probe, self.ctx) {
                        if !ws.contains(&(ew, ww)) {
                            self.dd_concrete.reset_search_limits(Some(pin2_dd_b));
                            let (ok, _) = self
                                .dd_concrete
                                .can_make(&shared.to_dd_state(ew, ww), self.target);
                            if !self.dd_concrete.aborted() && ok {
                                dd_wins.push((ew, ww));
                            }
                        }
                    }
                }
                if dd_loss.is_none() && !dd_wins.is_empty() && n_fl_p > 16 {
                    for &(ew, ww) in &self.extract_covering_witnesses(&probe) {
                        if ws.contains(&(ew, ww)) {
                            continue;
                        }
                        self.dd_concrete.reset_search_limits(Some(pin2_dd_b));
                        let (ok, _) = self
                            .dd_concrete
                            .can_make(&shared.to_dd_state(ew, ww), self.target);
                        if !self.dd_concrete.aborted() && !ok {
                            dd_loss = Some((ew, ww));
                            break;
                        }
                    }
                }
                if let Some(lw) = dd_loss {
                    let try_dual = dd_wins.is_empty() && (seen_len_mask & pbit) == 0;
                    if !dd_wins.is_empty() || try_dual {
                        let mut found = false;
                        for p2 in self.discover_causal_pins(
                            idx,
                            &sh_st,
                            first_lead,
                            &dd_wins,
                            Some(lw),
                            pe,
                            pw,
                            budget,
                            false,
                        ) {
                            found = true;
                            if !discovered.contains(&p2) {
                                discovered.push(p2);
                            }
                        }
                        if found {
                            seen_len_mask |= pbit;
                            mixed_checked += 1;
                        } else if try_dual {
                            seen_len_mask |= pbit;
                        }
                    }
                } else if pe == [0; 4]
                    && pw == [0; 4]
                    && xor_probes < 2
                    && self.lines[idx].combo.states.len() == 1
                    && self.lines[idx].swept_pins.len() <= 1
                    && self.lines[idx].queued_2pins.is_empty()
                    && discovered.is_empty()
                    && !dd_wins.is_empty()
                    && !self.lines[idx].hint_overlay.is_empty()
                {
                    xor_probes += 1;
                    if !xor_hints_loaded {
                        let xsv = self.xor_solver.get_or_insert_with(|| {
                            Box::new(Solver::new(SolveConfig {
                                tt_mb: 2,
                                ..SolveConfig::default()
                            }))
                        });
                        xsv.apply_hint_overlay(&self.lines[idx].hint_overlay);
                        xor_hints_loaded = true;
                    }
                    let mut found = false;
                    for p2 in self.discover_hint_xor_pins(
                        idx,
                        &sh_st,
                        non_winners,
                        first_lead,
                        budget,
                    ) {
                        found = true;
                        if !xor_discovered.contains(&p2) && !discovered.contains(&p2) {
                            xor_discovered.push(p2);
                        }
                    }
                    if found {
                        seen_len_mask |= pbit;
                        mixed_checked += 1;
                    }
                }
            }
        }
    }

    /// Strategy-causal 1-pin discovery on DD-tautological (`dd_loss.is_none()`) uncovered shapes
    /// of an unpinned sweep (where every covering witness wins DD via hidden-card peeks — e.g.
    /// opening-lead cover holds, two-way finesses, or multi-suit disjunctions — yet unpinned
    /// `sh_st` failed hints): checks each suit's top floating stopper candidate `bit` on both
    /// sides (`W:bit` vs `E:bit`) using an isolated probe solver loaded with `lines[idx]`'s
    /// overlay (zero side effects on `self.solver`), requiring strict one-sided XOR confirmed on
    /// at least 2 additional uncovered shapes (3 shapes total). Strictly rank-relabeling invariant.
    fn discover_hint_xor_pins(
        &mut self,
        idx: usize,
        sh_st: &State,
        non_winners: &[(u128, State, State)],
        first_lead: Option<Card>,
        budget: u64,
    ) -> Vec<([u16; 4], [u16; 4])> {
        let mut out = Vec::new();
        if sh_st.valid_shapes.iter_ones().count() != 1 {
            return out;
        }
        let Some(xsv) = self.xor_solver.as_deref_mut() else {
            return out;
        };
        let info_b = (budget / 10).max(35_000);
        let one_sh = sh_st.valid_shapes;
        for s in 0..4 {
            let cm = sh_st.floating_stopper_candidates(s);
            if cm == 0 {
                continue;
            }
            let bit = 1u16 << (15 - cm.leading_zeros() as u8);
            let mut w_pw = [0u16; 4];
            w_pw[s] = bit;
            let mut e_pe = [0u16; 4];
            e_pe[s] = bit;
            let (Some(w_st), Some(e_st)) = (
                build_state_with_explicit_pins(sh_st, self.ctx, one_sh, &[0; 4], &w_pw)
                    .and_then(|st| apply_root_lead(&st, self.ctx, first_lead)),
                build_state_with_explicit_pins(sh_st, self.ctx, one_sh, &e_pe, &[0; 4])
                    .and_then(|st| apply_root_lead(&st, self.ctx, first_lead)),
            ) else {
                continue;
            };
            let tx = xsv.begin_hint_tx();
            xsv.reset_search_limits(Some(info_b));
            let w_ok = xsv.can_make_following_hints(&w_st, self.ctx, self.target);
            xsv.finish_hint_tx(tx, false);
            let tx = xsv.begin_hint_tx();
            xsv.reset_search_limits(Some(info_b));
            let e_ok = xsv.can_make_following_hints(&e_st, self.ctx, self.target);
            xsv.finish_hint_tx(tx, false);
            if w_ok == e_ok {
                continue;
            }
            let (cand, opp) = if w_ok {
                (([0; 4], w_pw), (e_pe, [0; 4]))
            } else {
                ((e_pe, [0; 4]), ([0; 4], w_pw))
            };
            if self.lines[idx]
                .swept_pins
                .get(&cand)
                .is_some_and(|&pb| pb >= budget)
            {
                continue;
            }
            // Cross-validate strict one-sided win (`cand` wins, `opp` fails) on at least 2
            // additional distinct uncovered shapes (3 shapes total), eliminating 1-shape flukes
            // and abort-boundary noise while preserving genuine multi-shape fallback 1-pins.
            let mut alt_hits = 0usize;
            let mut alt_checked = 0usize;
            for &(_, alt_st, _) in non_winners {
                if alt_st.valid_shapes == one_sh {
                    continue;
                }
                let (Some(a_win), Some(a_opp)) = (
                    build_state_with_explicit_pins(
                        &alt_st,
                        self.ctx,
                        alt_st.valid_shapes,
                        &cand.0,
                        &cand.1,
                    )
                    .and_then(|st| apply_root_lead(&st, self.ctx, first_lead)),
                    build_state_with_explicit_pins(
                        &alt_st,
                        self.ctx,
                        alt_st.valid_shapes,
                        &opp.0,
                        &opp.1,
                    )
                    .and_then(|st| apply_root_lead(&st, self.ctx, first_lead)),
                ) else {
                    continue;
                };
                alt_checked += 1;
                let tx = xsv.begin_hint_tx();
                xsv.reset_search_limits(Some(info_b));
                let aw_ok = xsv.can_make_following_hints(&a_win, self.ctx, self.target);
                xsv.finish_hint_tx(tx, false);
                if aw_ok {
                    let tx = xsv.begin_hint_tx();
                    xsv.reset_search_limits(Some(info_b));
                    let ao_ok = xsv.can_make_following_hints(&a_opp, self.ctx, self.target);
                    xsv.finish_hint_tx(tx, false);
                    if !ao_ok {
                        alt_hits += 1;
                        if alt_hits >= 2 {
                            break;
                        }
                    }
                }
                if alt_checked >= 5 || alt_hits + (5 - alt_checked) < 2 {
                    break;
                }
            }
            if alt_hits >= 2 {
                out.push(cand);
            }
        }
        out
    }

    /// Completes same-suit Boolean pairs / 0-pin break mirrors and inserts unswept refinements
    /// with positive uncovered weight into `lines[idx].queued_2pins`.
    fn enqueue_discovered_causal_refinements(
        &mut self,
        idx: usize,
        pe: [u16; 4],
        pw: [u16; 4],
        swept_n_pins: u32,
        discovered_pin_suit: Option<usize>,
        mut discovered: Vec<([u16; 4], [u16; 4])>,
    ) {
        let base_len = discovered.len();
        for di in 0..base_len {
            let (dpe, dpw) = discovered[di];
            let d_np: u32 = dpe.iter().chain(dpw.iter()).map(|m| m.count_ones()).sum();
            if swept_n_pins == 0 && d_np == 1 {
                if discovered_pin_suit.is_some_and(|ps| (dpe[ps] | dpw[ps]) != 0)
                    && !discovered.contains(&(dpw, dpe))
                {
                    discovered.push((dpw, dpe));
                }
                continue;
            }
            for s in 0..4 {
                if dpe[s] != 0 && dpw[s] != 0 && (pe[s] | pw[s]) != 0 {
                    let parent_bit = pe[s] | pw[s];
                    let extra_bit = (dpe[s] | dpw[s]) & !parent_bit;
                    if extra_bit.count_ones() == 1 {
                        let (mut spe, mut spw) = (pe, pw);
                        if pe[s] != 0 {
                            spe[s] |= extra_bit;
                        } else {
                            spw[s] |= extra_bit;
                        }
                        if !discovered.contains(&(spe, spw)) {
                            discovered.push((spe, spw));
                        }
                    }
                }
            }
        }
        let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
        for (dpe, dpw) in discovered {
            if self.lines[idx].swept_pins.contains_key(&(dpe, dpw)) {
                continue;
            }
            let w2 = build_state_with_explicit_pins(&self.root, self.ctx, live_shapes, &dpe, &dpw)
                .map_or(0, |st2| {
                    uncovered_weight_vs_combo(&self.root, self.ctx, &st2, &self.lines[idx].combo)
                });
            if w2 > 0 {
                let e = self.lines[idx].queued_2pins.entry((dpe, dpw)).or_insert(0);
                *e = (*e).max(w2);
            }
        }
    }

    /// Enqueues strictly disjoint Shannon cofactors `B ∧ ¬(A \ B)` (`2..=3` pins) when a
    /// `1..=2`-pin sweep `B = (pe, pw)` overlapped an active `1..=2`-pin `A` with `|A \ B| == 1`.
    fn enqueue_shannon_fallback_cofactors(
        &mut self,
        idx: usize,
        pe: [u16; 4],
        pw: [u16; 4],
        pre_merge_lb: u128,
    ) {
        let mut cofactors: Vec<([u16; 4], [u16; 4])> = Vec::new();
        for st in &self.lines[idx].combo.states {
            if count_layouts(st, self.ctx).saturating_mul(8) < pre_merge_lb.max(1) {
                continue;
            }
            let (ape, apw) = explicit_pins_relative_to_root(st, &self.root, self.ctx);
            let anp = count_pins(&ape, &apw);
            if anp == 0 || anp > 2 {
                continue;
            }
            let de = [
                ape[0] & !pe[0],
                ape[1] & !pe[1],
                ape[2] & !pe[2],
                ape[3] & !pe[3],
            ];
            let dw = [
                apw[0] & !pw[0],
                apw[1] & !pw[1],
                apw[2] & !pw[2],
                apw[3] & !pw[3],
            ];
            if count_pins(&de, &dw) != 1
                || (0..4).any(|s| ((pe[s] | pw[s]) & (de[s] | dw[s])) != 0)
            {
                continue;
            }
            let cfe = [pe[0] | dw[0], pe[1] | dw[1], pe[2] | dw[2], pe[3] | dw[3]];
            let cfw = [pw[0] | de[0], pw[1] | de[1], pw[2] | de[2], pw[3] | de[3]];
            let cnp = count_pins(&cfe, &cfw);
            if cnp <= 3
                && !self.lines[idx].swept_pins.contains_key(&(cfe, cfw))
                && !cofactors.contains(&(cfe, cfw))
            {
                cofactors.push((cfe, cfw));
            }
        }
        if cofactors.is_empty() {
            return;
        }
        let live_shapes = self.root.valid_shapes.and_not(self.dead_shapes);
        for (cfe, cfw) in cofactors {
            let uw = build_state_with_explicit_pins(&self.root, self.ctx, live_shapes, &cfe, &cfw)
                .map_or(0, |cst| {
                    uncovered_weight_vs_combo(&self.root, self.ctx, &cst, &self.lines[idx].combo)
                });
            if uw.saturating_mul(16) >= pre_merge_lb.max(1) {
                let e = self.lines[idx].queued_2pins.entry((cfe, cfw)).or_insert(0);
                *e = (*e).max(uw);
            }
        }
    }

    pub(super) fn bump_parent_1pin_for_conjunctions(
        &mut self,
        idx: usize,
        pe: [u16; 4],
        pw: [u16; 4],
        budget: u64,
    ) {
        let cur_pb = self.lines[idx]
            .swept_pins
            .get(&(pe, pw))
            .copied()
            .unwrap_or(budget);
        if cur_pb == u64::MAX {
            return;
        }
        let mut bump_to = cur_pb;
        for (&(kpe, kpw), &kb) in &self.lines[idx].swept_pins {
            if kb == u64::MAX || (kpe == pe && kpw == pw) {
                continue;
            }
            let knp: u32 = kpe.iter().chain(kpw.iter()).map(|m| m.count_ones()).sum();
            let extends = knp >= 2
                && knp <= 3
                && (0..4).all(|s| (kpe[s] & pe[s]) == pe[s] && (kpw[s] & pw[s]) == pw[s]);
            if extends && kb >= bump_to && kb <= cur_pb.saturating_mul(2) {
                bump_to = kb.saturating_add(1);
            }
        }
        if bump_to > cur_pb {
            self.lines[idx].swept_pins.insert((pe, pw), bump_to);
        }
    }

}
