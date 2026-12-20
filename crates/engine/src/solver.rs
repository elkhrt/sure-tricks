#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::dd::{DdSolver, DdState};
use crate::quick_tricks;
use crate::state::{RootContext, State};
use crate::tt::{
    compute_bucket_hash, encode_rel_owners_with_cond, hash_shape_set, min_rank_to_rel_k,
    rel_k_to_min_rank, TranspositionTable,
};
use crate::types::{Card, Player, Suit};

/// Configuration options for the Sure Tricks zero-window alpha-beta solver.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SolveConfig {
    /// Size of the transposition table in megabytes (default: 16).
    pub tt_mb: usize,
    /// Optional hard cap on visited search nodes (default: None).
    pub max_nodes: Option<u64>,
    /// Enable sound QuickTricks lower/upper bound pruning at trick starts (default: true).
    pub use_quick_tricks: bool,
    /// Enable double-dummy witness upper bound tightening before stepping down (default: true).
    pub use_dd_upper_bound: bool,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            tt_mb: 16,
            max_nodes: None,
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        }
    }
}

/// Final result of solving a position for exact Sure Tricks.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SolveResult {
    /// Total NS tricks guaranteed from the root (including `state.tricks_ns`).
    pub sure_tricks: u8,
    /// For declarer side: a move guaranteeing `sure_tricks`.
    /// For defense: a move holding declarer to `<= sure_tricks`.
    pub best_move: Option<Card>,
    /// Number of search nodes visited during `solve`.
    pub nodes: u64,
    /// Transposition table hits accumulated during `solve`.
    pub tt_hits: u64,
    /// Transposition table probes accumulated during `solve`.
    pub tt_probes: u64,
    /// Number of valid East shapes at the root state.
    pub valid_shapes_count: u32,
    /// True if the search terminated early due to `max_nodes`.
    pub aborted: bool,
}

const HINT_TT_SIZE: usize = 262_144;
const HINT_TT_MASK: usize = HINT_TT_SIZE - 1;

#[inline]
fn public_strategy_hash(state: &State) -> usize {
    let mut h: u64 = (state.lead.index() as u64)
        ^ ((state.trick_len as u64) << 3)
        ^ ((state.tricks_ns as u64) << 6);
    for p in 0..2 {
        let pack = (state.ns_cards[p][0] as u64)
            | ((state.ns_cards[p][1] as u64) << 16)
            | ((state.ns_cards[p][2] as u64) << 32)
            | ((state.ns_cards[p][3] as u64) << 48);
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ pack;
    }
    // Hash ONLY remaining opponent honors (T, J, Q, K, A = bits 8..=12) so `hint_tt` never
    // collides when a decisive honor drops vs stays out (`♥J` vs `♥5`, `♣Q` vs `♣5`, `♦K` vs `♦2`),
    // while still generalizing 100% across shapes where defenders follow with different spot cards!
    const HONOR_MASK: u16 = 0x1F00;
    let opp_honors = (((state.pinned_e[0] | state.pinned_w[0] | state.floating[0]) & HONOR_MASK) as u64)
        | ((((state.pinned_e[1] | state.pinned_w[1] | state.floating[1]) & HONOR_MASK) as u64) << 16)
        | ((((state.pinned_e[2] | state.pinned_w[2] | state.floating[2]) & HONOR_MASK) as u64) << 32)
        | ((((state.pinned_e[3] | state.pinned_w[3] | state.floating[3]) & HONOR_MASK) as u64) << 48);
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ opp_honors;
    let played = (state.played_e[0] as u64)
        | ((state.played_e[1] as u64) << 4)
        | ((state.played_e[2] as u64) << 8)
        | ((state.played_e[3] as u64) << 12)
        | ((state.played_w[0] as u64) << 16)
        | ((state.played_w[1] as u64) << 20)
        | ((state.played_w[2] as u64) << 24)
        | ((state.played_w[3] as u64) << 28);
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ played;
    for i in 0..state.trick_len as usize {
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB) ^ (state.trick_cards[i].0 as u64 + 1);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    (h as usize) & HINT_TT_MASK
}

/// Exact zero-window alpha-beta solver for Sure Tricks.
pub struct Solver {
    config: SolveConfig,
    tt: TranspositionTable,
    dd_solver: DdSolver,
    /// Shape- and pin-independent declarer strategy hint table keyed by public board state.
    /// Pure move-ordering hint (100% sound): preserves the prior winning strategy at every
    /// declarer node across shape expansions and card unpinnings.
    hint_tt: Vec<Option<Card>>,
    /// Log of `(hint_tt_idx, Card)` entries committed since the last drain, allowing per-line
    /// overlays in `WorklistSymbolicSuitPlay` to preserve each line's own proven strategy without
    /// wiping shared endgame hints in `hint_tt`.
    hint_write_log: Vec<(usize, Card)>,
    /// Staging buffer for `hint_tt` entries discovered during the current `can_make` call;
    /// committed to `hint_tt` ONLY when the root `can_make` succeeds (prevents failed/aborted
    /// probes from poisoning the winning strategy hints!).
    pending_hints: Vec<(usize, Card)>,
    killers: [[[Option<Card>; 2]; 4]; 52],
    nodes: u64,
    aborted: bool,
    /// When true, restricts declarer to the single proven move in `hint_tt` whenever a legal
    /// hint exists (branching factor = 1), and never writes negative bounds to `self.tt`.
    follow_hints_only: bool,
}

impl Solver {
    pub fn new(config: SolveConfig) -> Self {
        let tt = TranspositionTable::new_mb(config.tt_mb);
        let dd_mb = (config.tt_mb / 2).clamp(1, 16);
        let dd_solver = DdSolver::new(dd_mb);
        Self {
            config,
            tt,
            dd_solver,
            hint_tt: vec![None; HINT_TT_SIZE],
            hint_write_log: Vec::with_capacity(1024),
            pending_hints: Vec::with_capacity(1024),
            killers: [[[None; 2]; 4]; 52],
            nodes: 0,
            aborted: false,
            follow_hints_only: false,
        }
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.dd_solver.clear();
        self.hint_tt.fill(None);
        self.hint_write_log.clear();
        self.pending_hints.clear();
        self.killers = [[[None; 2]; 4]; 52];
        self.nodes = 0;
        self.aborted = false;
    }

    /// Probes the shape-independent declarer strategy hint for `state`'s public board position.
    #[inline]
    pub fn probe_strategy_hint(&self, state: &State) -> Option<Card> {
        self.hint_tt[public_strategy_hash(state)]
    }

    /// Records a winning declarer move hint for `state`'s public board position.
    #[inline]
    pub fn record_strategy_hint(&mut self, state: &State, card: Card) {
        let idx = public_strategy_hash(state);
        self.hint_tt[idx] = Some(card);
        if self.hint_write_log.len() < 32_768 {
            self.hint_write_log.push((idx, card));
        }
    }

    pub fn clear_hint_write_log(&mut self) {
        self.hint_write_log.clear();
    }

    pub fn drain_hint_writes_into(&mut self, dst: &mut std::collections::HashMap<usize, Card>) {
        for (idx, card) in self.hint_write_log.drain(..) {
            dst.insert(idx, card);
        }
    }

    pub fn apply_hint_overlay(&mut self, overlay: &std::collections::HashMap<usize, Card>) {
        for (&idx, &card) in overlay {
            self.hint_tt[idx] = Some(card);
        }
    }

    pub fn set_max_nodes(&mut self, max_nodes: Option<u64>) {
        self.config.max_nodes = max_nodes;
    }

    /// Reset node counter, abort flag, and node limit while preserving the transposition table.
    pub fn reset_search_limits(&mut self, max_nodes: Option<u64>) {
        self.nodes = 0;
        self.aborted = false;
        self.config.max_nodes = max_nodes;
    }

    /// Clear move-ordering heuristics (`hint_tt`, `pending_hints`, `killers`) between distinct
    /// root moves so one move's search order does not pollute an unrelated move's search.
    pub fn clear_move_ordering(&mut self) {
        self.hint_tt.fill(None);
        self.hint_write_log.clear();
        self.pending_hints.clear();
        self.killers = [[[None; 2]; 4]; 52];
    }

    /// Fast sound DD-witness upper-bound check on a symbolic state: extracts one concrete layout
    /// consistent with `state` and checks if declarer cannot even make `target_total_ns` tricks
    /// double-dummy within `node_budget` DD nodes. Returns `(definitely_dead, nodes_used)`.
    /// Extracts a concrete `(east, west)` witness from `state.cond_shapes` (with `cond_e`/`cond_w`
    /// pinned to East/West), if `state` is a native conditional union (`!cond_shapes.is_empty()`).
    fn extract_cond_witness(
        state: &State,
        ctx: &RootContext,
    ) -> Option<([u16; 4], [u16; 4])> {
        if !state.has_cond() {
            return None;
        }
        let sidx = state.cond_shapes.iter_ones().next()?;
        let mut cs = *state;
        cs.valid_shapes = crate::types::ShapeSet::EMPTY;
        cs.valid_shapes.set(sidx);
        cs.cond_shapes = crate::types::ShapeSet::EMPTY;
        let ce = cs.cond_e;
        let cw = cs.cond_w;
        cs.cond_e = [0; 4];
        cs.cond_w = [0; 4];
        for s in 0..4 {
            let m_e = ce[s] & cs.floating[s];
            let m_w = cw[s] & cs.floating[s];
            cs.floating[s] &= !(m_e | m_w);
            cs.pinned_e[s] |= m_e;
            cs.pinned_w[s] |= m_w;
        }
        cs.propagate_forced_pins(ctx);
        cs.extract_witness_for_shape(ctx, sidx)
    }

    pub(crate) fn dd_witness_fails(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
        node_budget: u64,
    ) -> (bool, u64) {
        if node_budget < 256 {
            return (false, 0);
        }
        let mut used_total = 0u64;
        if let Some(&shape_idx) = select_diverse_shapes(state, ctx, 1).first() {
            if let Some((e_hand, w_hand)) = state.extract_witness_for_shape(ctx, shape_idx) {
                let dd_state = DdState::from_concrete(state, ctx, e_hand, w_hand);
                self.dd_solver.reset_search_limits(Some(node_budget));
                let (ok, _, _) = self.dd_solver.can_make_full(&dd_state, target_total_ns);
                used_total = used_total.saturating_add(self.dd_solver.nodes());
                if !self.dd_solver.aborted() && !ok {
                    return (true, used_total);
                }
            }
        }
        // If `state` is a native conditional union (`cond_shapes != EMPTY`), also test a concrete
        // witness from `cond_shapes`! Any move that fails on the conditional branch is pruned
        // in ~0.3ms instead of burning millions of nodes on `valid_shapes`!
        let rem_b = node_budget.saturating_sub(used_total);
        if rem_b >= 256 {
            if let Some((e_hand, w_hand)) = Self::extract_cond_witness(state, ctx) {
                let dd_state = DdState::from_concrete(state, ctx, e_hand, w_hand);
                self.dd_solver.reset_search_limits(Some(rem_b));
                let (ok, _, _) = self.dd_solver.can_make_full(&dd_state, target_total_ns);
                used_total = used_total.saturating_add(self.dd_solver.nodes());
                if !self.dd_solver.aborted() && !ok {
                    return (true, used_total);
                }
            }
        }
        (false, used_total)
    }

    pub fn nodes(&self) -> u64 {
        self.nodes
    }

    pub fn aborted(&self) -> bool {
        self.aborted
    }

    /// Zero-window alpha-beta search returning `(can_ns_make_target, best_move_for_current_player)`.
    pub fn can_make(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
    ) -> (bool, Option<Card>) {
        // Fast concrete DD witness pre-check + fair root-move slicing on deep symbolic roots:
        // 1. If ANY sampled concrete witness fails DD, `can_make` is 100%-soundly `false` in ~1ms!
        // 2. If `max_nodes` is set on a declarer lead with `rem >= 6`, prune any root move that
        //    fails DD on a concrete witness (~1ms each) and allocate escalating fair node slices
        //    across surviving moves so Move #1 (e.g. `♠9`) can NEVER starve a fast winning move
        //    in a later suit (e.g. `♣7`)!
        let rem = state.remaining_tricks();
        if !self.follow_hints_only
            && self.config.use_quick_tricks
            && rem >= 6
            && state.floating != [0; 4]
            && state.tricks_ns < target_total_ns
            && state.tricks_ns + rem >= target_total_ns
        {
            let w_cap = self
                .config
                .max_nodes
                .map(|m| (m / 8).clamp(2_000, 25_000))
                .unwrap_or(25_000);
            let mut witnesses: Vec<DdState> = Vec::new();
            let mut root_w_mv: Option<Card> = None;
            let sh_ids = select_diverse_shapes(state, ctx, 2);
            for (wi, &sid) in sh_ids.iter().enumerate() {
                if let Some((ew, ww)) = state.extract_witness_for_shape(ctx, sid) {
                    let dd = DdState::from_concrete(state, ctx, ew, ww);
                    self.dd_solver.reset_search_limits(Some(w_cap));
                    let (w_ok, w_mv, _) = self.dd_solver.can_make_full(&dd, target_total_ns);
                    if !self.dd_solver.aborted() {
                        if !w_ok {
                            return (false, None);
                        }
                        if wi == 0 {
                            root_w_mv = w_mv;
                        }
                        witnesses.push(dd);
                    }
                }
            }
            // Also include a concrete witness from `cond_shapes` when solving a native
            // conditional union, so root moves that fail the conditional branch are pruned!
            if let Some((ew, ww)) = Self::extract_cond_witness(state, ctx) {
                let dd = DdState::from_concrete(state, ctx, ew, ww);
                self.dd_solver.reset_search_limits(Some(w_cap));
                let (w_ok, _, _) = self.dd_solver.can_make_full(&dd, target_total_ns);
                if !self.dd_solver.aborted() {
                    if !w_ok {
                        return (false, None);
                    }
                    witnesses.push(dd);
                }
            }
            if let (Some(dd0), Some(w_mv)) = (witnesses.first().copied(), root_w_mv) {
                if state.current_player().is_declarer_side()
                    && self.probe_strategy_hint(state).is_none()
                    && state.apply_move(ctx, w_mv).is_some()
                {
                    self.record_strategy_hint(state, w_mv);
                }
                // Walk up to 12 plies (3 tricks) of witness 0's DD PV via cheap TT lookups.
                let mut cur_st = *state;
                let mut cur_dd = dd0;
                let mut next_mv = Some(w_mv);
                for ply in 0..12 {
                    let mv = if ply == 0 {
                        next_mv.take()
                    } else if cur_st.current_player().is_declarer_side() {
                        self.dd_solver.reset_search_limits(Some(500));
                        let (p_ok, p_mv, _) =
                            self.dd_solver.can_make_full(&cur_dd, target_total_ns);
                        if self.dd_solver.aborted() || !p_ok {
                            break;
                        }
                        p_mv
                    } else {
                        let mut def_buf = Vec::new();
                        cur_st.legal_moves_equiv(ctx, &mut def_buf);
                        def_buf.into_iter().find(|&c| cur_dd.apply_move(c).is_some())
                    };
                    let Some(c) = mv else {
                        break;
                    };
                    let Some(nst) = cur_st.apply_move(ctx, c) else {
                        break;
                    };
                    let Some(ndd) = cur_dd.apply_move(c) else {
                        break;
                    };
                    if cur_st.current_player().is_declarer_side()
                        && self.probe_strategy_hint(&cur_st).is_none()
                    {
                        self.record_strategy_hint(&cur_st, c);
                    }
                    cur_st = nst;
                    cur_dd = ndd;
                }
            }

            // Fair escalating root-move slicing when `max_nodes` is bounded on declarer's turn.
            if state.current_player().is_declarer_side() {
                if let Some(total_limit) = self.config.max_nodes {
                    if total_limit >= 60_000 {
                        let mut moves = Vec::new();
                        state.legal_moves_equiv(ctx, &mut moves);
                        if moves.len() > 1 {
                            // Promote hint move to front.
                            if let Some(h) = self.probe_strategy_hint(state) {
                                if let Some(pos) = moves.iter().position(|&c| c == h) {
                                    moves.swap(0, pos);
                                }
                            }
                            // 100%-sound concrete witness pruning of losing root moves.
                            if !witnesses.is_empty() {
                                let mv_cap = 8_000u64;
                                moves.retain(|&c| {
                                    for dd in &witnesses {
                                        if let Some(child_dd) = dd.apply_move(c) {
                                            self.dd_solver.reset_search_limits(Some(mv_cap));
                                            let (m_ok, _, _) = self
                                                .dd_solver
                                                .can_make_full(&child_dd, target_total_ns);
                                            if !self.dd_solver.aborted() && !m_ok {
                                                return false;
                                            }
                                        }
                                    }
                                    true
                                });
                            }
                            if moves.is_empty() {
                                self.aborted = false;
                                return (false, None);
                            }
                            let mut active = moves;
                            let mut slice = (total_limit / (active.len() as u64 * 2).max(2))
                                .clamp(15_000, 120_000);
                            while !active.is_empty() && self.nodes < total_limit {
                                let mut next_active = Vec::new();
                                for &c in &active {
                                    let rem_b = total_limit.saturating_sub(self.nodes);
                                    if rem_b == 0 {
                                        next_active.push(c);
                                        continue;
                                    }
                                    let Some(child) = state.apply_move(ctx, c) else {
                                        continue;
                                    };
                                    let child_cap = slice.min(rem_b);
                                    self.pending_hints.clear();
                                    self.config.max_nodes = Some(self.nodes.saturating_add(child_cap));
                                    self.aborted = false;
                                    let (ok, _, _) =
                                        self.can_make_inner(&child, ctx, target_total_ns);
                                    self.config.max_nodes = Some(total_limit);
                                    if !self.aborted && ok {
                                        for &(idx, card) in &self.pending_hints {
                                            self.hint_tt[idx] = Some(card);
                                            if self.hint_write_log.len() < 32_768 {
                                                self.hint_write_log.push((idx, card));
                                            }
                                        }
                                        self.pending_hints.clear();
                                        self.record_strategy_hint(state, c);
                                        return (true, Some(c));
                                    }
                                    self.pending_hints.clear();
                                    if self.aborted {
                                        next_active.push(c);
                                    }
                                }
                                active = next_active;
                                if active.is_empty() {
                                    self.aborted = false;
                                    return (false, None);
                                }
                                slice = slice.saturating_mul(2);
                            }
                            self.aborted = true;
                            return (false, None);
                        }
                    }
                }
            }
        }
        self.pending_hints.clear();
        let (ok, mv, _) = self.can_make_inner(state, ctx, target_total_ns);
        if !self.aborted && ok && !self.follow_hints_only {
            for &(idx, card) in &self.pending_hints {
                self.hint_tt[idx] = Some(card);
                if self.hint_write_log.len() < 32_768 {
                    self.hint_write_log.push((idx, card));
                }
            }
        }
        self.pending_hints.clear();
        let legal_mv = mv.filter(|&c| state.apply_move(ctx, c).is_some());
        (ok, legal_mv)
    }

    /// Fast 100%-sound fixed-strategy verifier: restricts declarer to the proven winning move
    /// in `hint_tt` whenever a legal hint exists (branching factor = 1), falling back to full
    /// declarer search only after defender play leaves the hinted envelope.
    /// Never writes negative/failed bounds to `self.tt`.
    pub fn can_make_following_hints(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
    ) -> bool {
        let prev = self.follow_hints_only;
        self.follow_hints_only = true;
        let (ok, _) = self.can_make(state, ctx, target_total_ns);
        self.follow_hints_only = prev;
        !self.aborted && ok
    }

    /// Recursive zero-window alpha-beta search with DDS-style winning-ranks propagation.
    ///
    /// Returns `(can_ns_make_target, best_move, min_rank)` where `min_rank[s]` is the lowest
    /// absolute rank (`0..=12`) in suit `s` that mattered in the proof, or `13` if no card
    /// in suit `s` mattered.
    fn can_make_inner(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
    ) -> (bool, Option<Card>, [u8; 4]) {
        // Instant bounds check (before node counting).
        if state.tricks_ns >= target_total_ns {
            return (true, None, [13; 4]);
        }
        let rem = state.remaining_tricks();
        if state.tricks_ns + rem < target_total_ns {
            return (false, None, [13; 4]);
        }

        if self.aborted {
            return (false, None, [0; 4]);
        }
        self.nodes += 1;
        if let Some(limit) = self.config.max_nodes {
            if self.nodes > limit {
                self.aborted = true;
                return (false, None, [0; 4]);
            }
        }

        // Fast concrete-leaf handoff: when `state.floating == [0; 4]`, there is a unique
        // concrete layout `(state.pinned_e, state.pinned_w)`, so Sure Tricks == Double-Dummy.
        // Delegate directly to `DdSolver` (zero-alloc, Haglund Partition TT, 50x faster).
        if self.config.use_quick_tricks && state.floating == [0; 4] {
            let dd = DdState::from_concrete(state, ctx, state.pinned_e, state.pinned_w);
            let rem_budget = self
                .config
                .max_nodes
                .map(|limit| limit.saturating_sub(self.nodes).max(1));
            self.dd_solver.reset_search_limits(rem_budget);
            let (ok, mv, mr) = self.dd_solver.can_make_full(&dd, target_total_ns);
            self.nodes = self.nodes.saturating_add(self.dd_solver.nodes());
            if self.dd_solver.aborted() {
                self.aborted = true;
                return (false, None, [0; 4]);
            }
            return (ok, mv, mr);
        }

        let need_rem = target_total_ns - state.tricks_ns;
        let mut tt_info: Option<(u64, [u64; 4], [u16; 4])> = None;
        let mut tt_best: Option<Card> = None;

        if state.trick_len == 0 {
            if rem >= 3 {
                let ns_len = [
                    [
                        state.ns_cards[0][0].count_ones() as u8,
                        state.ns_cards[0][1].count_ones() as u8,
                        state.ns_cards[0][2].count_ones() as u8,
                        state.ns_cards[0][3].count_ones() as u8,
                    ],
                    [
                        state.ns_cards[1][0].count_ones() as u8,
                        state.ns_cards[1][1].count_ones() as u8,
                        state.ns_cards[1][2].count_ones() as u8,
                        state.ns_cards[1][3].count_ones() as u8,
                    ],
                ];
                let pe_len = [
                    state.pinned_e[0].count_ones() as u8,
                    state.pinned_e[1].count_ones() as u8,
                    state.pinned_e[2].count_ones() as u8,
                    state.pinned_e[3].count_ones() as u8,
                ];
                let pw_len = [
                    state.pinned_w[0].count_ones() as u8,
                    state.pinned_w[1].count_ones() as u8,
                    state.pinned_w[2].count_ones() as u8,
                    state.pinned_w[3].count_ones() as u8,
                ];
                let fl_len = [
                    state.floating[0].count_ones() as u8,
                    state.floating[1].count_ones() as u8,
                    state.floating[2].count_ones() as u8,
                    state.floating[3].count_ones() as u8,
                ];

                let mut key = compute_bucket_hash(
                    state.lead,
                    &ns_len,
                    &pe_len,
                    &pw_len,
                    &fl_len,
                    &state.played_e,
                    &state.valid_shapes,
                );
                if state.has_cond() {
                    key ^= hash_shape_set(&state.cond_shapes).rotate_left(17);
                    if key == 0 {
                        key = 1;
                    }
                }
                let (rel_owners, live) = encode_rel_owners_with_cond(
                    &state.ns_cards,
                    &state.pinned_e,
                    &state.pinned_w,
                    &state.floating,
                    state.has_cond(),
                    &state.cond_e,
                    &state.cond_w,
                );

                let probe = self.tt.probe(key, &rel_owners, need_rem);
                if let Some((can, best, hit_rel_k)) = probe.cutoff {
                    if can && state.lead.is_declarer_side() {
                        if let Some(c) = best {
                            let ply = ((state.tricks_played as usize) * 4).min(51);
                            if self.pending_hints.len() < HINT_TT_SIZE || ply < 28 {
                                self.pending_hints.push((public_strategy_hash(state), c));
                            }
                        }
                    }
                    let hit_min_rank = rel_k_to_min_rank(&hit_rel_k, &live);
                    return (can, best, hit_min_rank);
                }
                tt_best = probe.best_move;
                tt_info = Some((key, rel_owners, live));
            }

            if self.config.use_quick_tricks && rem >= 2 {
                if state.lead.is_declarer_side() {
                    let (qt, mr) = if state.has_cond() {
                        let mut hull = *state;
                        hull.valid_shapes = state.valid_shapes.or(state.cond_shapes);
                        hull.cond_shapes = crate::types::ShapeSet::EMPTY;
                        hull.cond_e = [0; 4];
                        hull.cond_w = [0; 4];
                        quick_tricks::quick_tricks_ns_with_ranks(&hull, ctx)
                    } else {
                        quick_tricks::quick_tricks_ns_with_ranks(state, ctx)
                    };
                    if qt >= need_rem {
                        return (true, None, mr);
                    }
                } else {
                    let (qt, mr) = quick_tricks::quick_tricks_ew_with_ranks(state, ctx);
                    if rem.saturating_sub(qt) < need_rem {
                        return (false, None, mr);
                    }
                }
            }
        }

        let mut moves = Vec::with_capacity(16);
        let mut run_bounds = [(0u8, 0u8); 52];
        state.legal_moves_equiv_with_runs(ctx, &mut moves, &mut run_bounds);

        let player = state.current_player();
        if moves.is_empty() {
            return (player.is_defender(), None, [0; 4]);
        }

        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
        if tt_best.is_none() && player.is_declarer_side() {
            tt_best = self.hint_tt[public_strategy_hash(state)];
        }
        if self.follow_hints_only && player.is_declarer_side() {
            if let Some(h) = self.hint_tt[public_strategy_hash(state)] {
                if moves.contains(&h) {
                    moves.clear();
                    moves.push(h);
                }
            }
        }
        self.order_moves(state, ctx, ply, tt_best, &mut moves);

        if player.is_declarer_side() {
            // OR node: first winning move cuts off.
            let mut acc_min_rank = [13u8; 4];
            for &c in &moves {
                let Some(next) = state.apply_move(ctx, c) else {
                    continue;
                };
                let hint_mark = self.pending_hints.len();
                let (ok, _, mut child_min_rank) = self.can_make_inner(&next, ctx, target_total_ns);
                if self.aborted {
                    self.pending_hints.truncate(hint_mark);
                    return (false, None, [0; 4]);
                }
                if state.trick_len == 3 {
                    update_trick_min_rank(state.lead, &next, &mut child_min_rank);
                }
                if ok {
                    self.record_killer(ply, player.index(), c);
                    if self.pending_hints.len() < HINT_TT_SIZE || ply < 28 {
                        self.pending_hints.push((public_strategy_hash(state), c));
                    }
                    if let Some((key, rel_owners, live)) = tt_info {
                        let rel_k = min_rank_to_rel_k(&child_min_rank, &live);
                        self.tt
                            .store(key, &rel_owners, rel_k, need_rem, rem, Some(c), rem);
                    }
                    return (true, Some(c), child_min_rank);
                }
                // Roll back hints recorded inside failed declarer branches so `hint_tt` is NEVER
                // polluted with dead moves and never overflows `HINT_TT_SIZE` before the winning
                // shallow Trick 2-6 moves are pushed!
                self.pending_hints.truncate(hint_mark);
                let (run_last, run_top) = run_bounds[c.0 as usize];
                let cs = c.suit_idx();
                if run_top > run_last && child_min_rank[cs] <= run_top {
                    child_min_rank[cs] = child_min_rank[cs].min(run_last);
                }
                for s in 0..4 {
                    acc_min_rank[s] = acc_min_rank[s].min(child_min_rank[s]);
                }
            }
            if !self.follow_hints_only {
                if let Some((key, rel_owners, live)) = tt_info {
                    let rel_k = min_rank_to_rel_k(&acc_min_rank, &live);
                    self.tt
                        .store(key, &rel_owners, rel_k, 0, need_rem - 1, None, rem);
                }
            }
            (false, None, acc_min_rank)
        } else {
            // AND node: first refuting move cuts off.
            let mut acc_min_rank = [13u8; 4];
            for &c in &moves {
                let Some(next) = state.apply_move(ctx, c) else {
                    continue;
                };
                let (ok, _, mut child_min_rank) = self.can_make_inner(&next, ctx, target_total_ns);
                if self.aborted {
                    return (false, None, [0; 4]);
                }
                if state.trick_len == 3 {
                    update_trick_min_rank(state.lead, &next, &mut child_min_rank);
                }
                if !ok {
                    self.record_killer(ply, player.index(), c);
                    if !self.follow_hints_only {
                        if let Some((key, rel_owners, live)) = tt_info {
                            let rel_k = min_rank_to_rel_k(&child_min_rank, &live);
                            self.tt
                                .store(key, &rel_owners, rel_k, 0, need_rem - 1, Some(c), rem);
                        }
                    }
                    return (false, Some(c), child_min_rank);
                }
                let (run_last, run_top) = run_bounds[c.0 as usize];
                let cs = c.suit_idx();
                if run_top > run_last && child_min_rank[cs] <= run_top {
                    child_min_rank[cs] = child_min_rank[cs].min(run_last);
                }
                for s in 0..4 {
                    acc_min_rank[s] = acc_min_rank[s].min(child_min_rank[s]);
                }
            }
            if let Some((key, rel_owners, live)) = tt_info {
                let rel_k = min_rank_to_rel_k(&acc_min_rank, &live);
                self.tt
                    .store(key, &rel_owners, rel_k, need_rem, rem, None, rem);
            }
            (true, None, acc_min_rank)
        }
    }

    /// Solve `state` for exact Sure Tricks, invoking `on_progress(target, nodes)` before each
    /// zero-window probe.
    pub fn solve_with_progress<F: FnMut(u8, u64)>(
        &mut self,
        state: &State,
        ctx: &RootContext,
        mut on_progress: F,
    ) -> SolveResult {
        self.nodes = 0;
        self.aborted = false;

        let rem = state.remaining_tricks();
        let max_possible = state.tricks_ns + rem;
        let valid_shapes_count = state.valid_shapes.count_ones();

        if rem == 0 {
            return SolveResult {
                sure_tricks: state.tricks_ns,
                best_move: None,
                nodes: self.nodes,
                tt_hits: self.tt.hits,
                tt_probes: self.tt.probes,
                valid_shapes_count,
                aborted: false,
            };
        }

        let mut hi = max_possible;

        // Tighten upper bound with a fast double-dummy solve on concrete witness layouts
        // (works both at trick start and mid-trick via DdState::from_concrete).
        if self.config.use_dd_upper_bound && rem >= 5 {
            let allow_dd = self.config.max_nodes.map_or(true, |lim| lim >= 4_000);
            if allow_dd {
                if let Some(dd_tricks) = self.dd_upper_bound(state, ctx) {
                    hi = hi.min(dd_tricks);
                }
            }
        }

        let player = state.current_player();
        let mut last_refuting_move: Option<Card> = None;

        for t in (state.tricks_ns + 1..=hi).rev() {
            on_progress(t, self.nodes);
            let (ok, mv) = self.can_make(state, ctx, t);
            if self.aborted {
                return SolveResult {
                    sure_tricks: state.tricks_ns,
                    best_move: None,
                    nodes: self.nodes,
                    tt_hits: self.tt.hits,
                    tt_probes: self.tt.probes,
                    valid_shapes_count,
                    aborted: true,
                };
            }
            if ok {
                let best_move = if player.is_declarer_side() {
                    mv.or_else(|| self.find_root_winning_move(state, ctx, t))
                } else if t < max_possible {
                    last_refuting_move
                        .or_else(|| self.find_root_refuting_move(state, ctx, t + 1))
                        .or_else(|| first_legal_move(state, ctx))
                } else {
                    first_legal_move(state, ctx)
                };
                return SolveResult {
                    sure_tricks: t,
                    best_move,
                    nodes: self.nodes,
                    tt_hits: self.tt.hits,
                    tt_probes: self.tt.probes,
                    valid_shapes_count,
                    aborted: self.aborted,
                };
            } else {
                last_refuting_move = mv;
            }
        }

        // Even `state.tricks_ns + 1` failed -> sure_tricks == state.tricks_ns.
        let best_move = if player.is_defender() {
            last_refuting_move
                .or_else(|| self.find_root_refuting_move(state, ctx, state.tricks_ns + 1))
                .or_else(|| first_legal_move(state, ctx))
        } else {
            first_legal_move(state, ctx)
        };

        SolveResult {
            sure_tricks: state.tricks_ns,
            best_move,
            nodes: self.nodes,
            tt_hits: self.tt.hits,
            tt_probes: self.tt.probes,
            valid_shapes_count,
            aborted: self.aborted,
        }
    }

    /// Solve `state` for exact Sure Tricks without a progress callback.
    pub fn solve(&mut self, state: &State, ctx: &RootContext) -> SolveResult {
        self.solve_with_progress(state, ctx, |_, _| {})
    }

    /// Scores every legal move in `state.legal_moves_all(ctx, ...)` with its exact resulting
    /// Sure Tricks value, reusing the warm transposition table across moves.
    ///
    /// Returns `(scores, aborted)` where `scores` contains `(card, sure_tricks)` for every
    /// legal move scored before any `max_nodes` cutoff.
    pub fn score_legal_moves<F: FnMut(Card, u8)>(
        &mut self,
        state: &State,
        ctx: &RootContext,
        on_move_scored: F,
    ) -> (Vec<(Card, u8)>, bool) {
        self.score_legal_moves_bounded(state, ctx, None, on_move_scored)
    }

    /// Like `score_legal_moves`, but accepts an optional known `upper_bound` (e.g. `root_sure_tricks`
    /// on a declarer turn) so child moves skip impossible targets above `upper_bound`.
    pub fn score_legal_moves_bounded<F: FnMut(Card, u8)>(
        &mut self,
        state: &State,
        ctx: &RootContext,
        upper_bound: Option<u8>,
        mut on_move_scored: F,
    ) -> (Vec<(Card, u8)>, bool) {
        self.nodes = 0;
        self.aborted = false;

        if state.remaining_tricks() == 0 {
            return (Vec::new(), false);
        }

        let mut equiv_moves = Vec::with_capacity(16);
        state.legal_moves_equiv(ctx, &mut equiv_moves);
        let mut all_moves = Vec::with_capacity(16);
        state.legal_moves_all(ctx, &mut all_moves);

        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
        self.order_moves(state, ctx, ply, None, &mut equiv_moves);

        let mut scored = [None; 52];
        let mut results = Vec::with_capacity(all_moves.len());

        let total_cap = self.config.max_nodes;
        let mut cumulative_nodes: u64 = 0;
        let mut any_aborted = false;
        let num_equiv = equiv_moves.len().max(1) as u64;

        for (idx, &c) in equiv_moves.iter().enumerate() {
            let Some(next) = state.apply_move(ctx, c) else {
                continue;
            };
            let per_move_opt = total_cap.map(|cap| {
                let remaining_moves = (num_equiv - idx as u64).max(1);
                let remaining_budget = cap.saturating_sub(cumulative_nodes);
                (remaining_budget / remaining_moves).max(600_000)
            });
            self.clear_move_ordering();
            self.reset_search_limits(per_move_opt);
            let score_opt = self.solve_exact_with_upper(&next, ctx, upper_bound);
            cumulative_nodes = cumulative_nodes.saturating_add(self.nodes);
            let Some(score) = score_opt else {
                any_aborted = true;
                continue;
            };
            scored[c.0 as usize] = Some(score);
            results.push((c, score));
            on_move_scored(c, score);
        }
        self.config.max_nodes = total_cap;
        self.nodes = cumulative_nodes;
        self.aborted = any_aborted;

        for &c in &all_moves {
            if scored[c.0 as usize].is_some() {
                continue;
            }
            if let Some(rep) = find_exact_equiv_rep(state, ctx, c) {
                if let Some(score) = scored[rep.0 as usize] {
                    scored[c.0 as usize] = Some(score);
                    results.push((c, score));
                    on_move_scored(c, score);
                    continue;
                }
            }
            if !self.aborted {
                if let Some(next) = state.apply_move(ctx, c) {
                    if let Some(score) = self.solve_exact_preserving_nodes(&next, ctx) {
                        scored[c.0 as usize] = Some(score);
                        results.push((c, score));
                        on_move_scored(c, score);
                    }
                }
            }
        }

        (results, self.aborted)
    }

    /// Exact top-down Sure Tricks solve for a child state, returning `None` if aborted
    /// (never returning a misleading truncated lower bound as if it were exact).
    fn solve_exact_with_upper(
        &mut self,
        state: &State,
        ctx: &RootContext,
        upper_cap: Option<u8>,
    ) -> Option<u8> {
        if self.aborted {
            return None;
        }
        let rem = state.remaining_tricks();
        if rem == 0 {
            return Some(state.tricks_ns);
        }
        let mut hi = state.tricks_ns + rem;
        if let Some(cap) = upper_cap {
            hi = hi.min(cap);
        }

        if self.config.use_dd_upper_bound && state.trick_len == 0 && rem >= 5 {
            let allow_dd = self
                .config
                .max_nodes
                .map_or(true, |lim| lim.saturating_sub(self.nodes) >= 4_000);
            if allow_dd {
                if let Some(dd_tricks) = self.dd_upper_bound(state, ctx) {
                    hi = hi.min(state.tricks_ns + dd_tricks);
                }
            }
        }

        for t in (state.tricks_ns + 1..=hi).rev() {
            let (ok, _) = self.can_make(state, ctx, t);
            if self.aborted {
                return None;
            }
            if ok {
                return Some(t);
            }
        }

        Some(state.tricks_ns)
    }

    /// Exact Sure Tricks solve for a child state without resetting `self.nodes` or `self.tt`,
    /// returning `None` if `self.config.max_nodes` is exceeded.
    fn solve_exact_preserving_nodes(&mut self, state: &State, ctx: &RootContext) -> Option<u8> {
        if self.aborted {
            return None;
        }
        let rem = state.remaining_tricks();
        if rem == 0 {
            return Some(state.tricks_ns);
        }
        let mut hi = state.tricks_ns + rem;

        if self.config.use_dd_upper_bound && state.trick_len == 0 && rem >= 5 {
            let allow_dd = self
                .config
                .max_nodes
                .map_or(true, |lim| lim.saturating_sub(self.nodes) >= 4_000);
            if allow_dd {
                if let Some(dd_tricks) = self.dd_upper_bound(state, ctx) {
                    hi = hi.min(state.tricks_ns + dd_tricks);
                }
            }
        }

        for t in (state.tricks_ns + 1..=hi).rev() {
            let (ok, _) = self.can_make(state, ctx, t);
            if self.aborted {
                return None;
            }
            if ok {
                return Some(t);
            }
        }

        Some(state.tricks_ns)
    }

    /// Extracts up to 8 diverse concrete `(east, west)` witness layouts across active shapes
    /// and solves each double-dummy using the fast `DdSolver` with a small node cap, taking
    /// the minimum as a guaranteed valid upper bound on remaining NS tricks.
    fn dd_upper_bound(&self, state: &State, ctx: &RootContext) -> Option<u8> {
        let max_witnesses = match self.config.max_nodes {
            Some(lim) if lim < 50_000 => 2,
            Some(lim) if lim < 200_000 => 4,
            _ => 8,
        };
        let per_witness_cap = match self.config.max_nodes {
            Some(lim) => (lim / 16).min(50_000).max(1_000),
            None => 50_000,
        };

        let shape_indices = select_diverse_shapes(state, ctx, max_witnesses);
        if shape_indices.is_empty() {
            return None;
        }

        let mut dd_solver = DdSolver::new(1);
        dd_solver.set_max_nodes(Some(per_witness_cap));

        let mut best_upper: Option<u8> = None;

        for shape_idx in shape_indices {
            let Some((e_hand, w_hand)) = state.extract_witness_for_shape(ctx, shape_idx) else {
                continue;
            };
            let dd_state = DdState::from_concrete(state, ctx, e_hand, w_hand);

            dd_solver.clear();
            let (dd_tricks, _) = dd_solver.solve(&dd_state);
            if !dd_solver.aborted() {
                best_upper = Some(match best_upper {
                    Some(prev) => prev.min(dd_tricks),
                    None => dd_tricks,
                });
                if best_upper == Some(state.tricks_ns) {
                    break;
                }
            }
        }

        best_upper
    }

    /// 1-ply root scan to recover a concrete winning move for declarer when QuickTricks or TT
    /// cut off at the root without returning a move.
    fn find_root_winning_move(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
    ) -> Option<Card> {
        let mut moves = Vec::with_capacity(16);
        state.legal_moves_equiv(ctx, &mut moves);
        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
        self.order_moves(state, ctx, ply, None, &mut moves);
        for &c in &moves {
            let Some(next) = state.apply_move(ctx, c) else {
                continue;
            };
            let (ok, _) = self.can_make(&next, ctx, target_total_ns);
            if self.aborted {
                return None;
            }
            if ok {
                return Some(c);
            }
        }
        moves.first().copied()
    }

    /// 1-ply root scan to recover a concrete refuting move for a defender when QuickTricks,
    /// TT, or DD upper bound skipped `target_total_ns`.
    fn find_root_refuting_move(
        &mut self,
        state: &State,
        ctx: &RootContext,
        target_total_ns: u8,
    ) -> Option<Card> {
        let mut moves = Vec::with_capacity(16);
        state.legal_moves_equiv(ctx, &mut moves);
        let ply = ((state.tricks_played as usize) * 4 + (state.trick_len as usize)).min(51);
        self.order_moves(state, ctx, ply, None, &mut moves);
        for &c in &moves {
            let Some(next) = state.apply_move(ctx, c) else {
                continue;
            };
            let (ok, _) = self.can_make(&next, ctx, target_total_ns);
            if self.aborted {
                return None;
            }
            if !ok {
                return Some(c);
            }
        }
        moves.first().copied()
    }

    #[inline]
    fn record_killer(&mut self, ply: usize, player_idx: usize, card: Card) {
        if self.killers[ply][player_idx][0] != Some(card) {
            self.killers[ply][player_idx][1] = self.killers[ply][player_idx][0];
            self.killers[ply][player_idx][0] = Some(card);
        }
    }

    pub(crate) fn order_moves(
        &self,
        state: &State,
        ctx: &RootContext,
        ply: usize,
        tt_best: Option<Card>,
        moves: &mut [Card],
    ) {
        let n = moves.len();
        if n <= 1 {
            return;
        }

        let player = state.current_player();
        let p_idx = player.index();
        let k0 = self.killers[ply][p_idx][0];
        let k1 = self.killers[ply][p_idx][1];

        let trick_info = if state.trick_len > 0 {
            let (winner, best_card) = current_trick_best(state, ctx.trump);
            let partner_winning = winner == player.partner();
            Some((state.trick_cards[0].suit(), best_card, partner_winning))
        } else {
            None
        };

        let mut scores = [0i32; 52];
        for (i, &c) in moves.iter().enumerate() {
            let score = if Some(c) == tt_best {
                100_000
            } else if Some(c) == k0 {
                50_000
            } else if Some(c) == k1 {
                40_000
            } else if let Some((led_suit, best_card, partner_winning)) = trick_info {
                let beats = card_beats(c, best_card, led_suit, ctx.trump);
                if c.suit() == led_suit {
                    if state.trick_len == 3 {
                        // 4th hand: lowest winning card first (unless partner already wins),
                        // then lowest card.
                        if partner_winning {
                            1_000 - c.rank() as i32
                        } else if beats {
                            2_000 - c.rank() as i32
                        } else {
                            500 - c.rank() as i32
                        }
                    } else if beats {
                        // 2nd/3rd hand winning cards first.
                        if state.trick_len == 2 && !partner_winning {
                            2_000 + c.rank() as i32
                        } else {
                            2_000 - c.rank() as i32
                        }
                    } else {
                        500 - c.rank() as i32
                    }
                } else {
                    // Show-out (ruffing or discarding).
                    if beats {
                        // Winning ruff: in 4th hand (nobody left to over-ruff) prefer lowest winning trump;
                        // in 2nd/3rd hand prefer higher winning trumps first to avoid over-ruffs.
                        if state.trick_len == 3 {
                            3_000 - c.rank() as i32
                        } else {
                            3_000 + c.rank() as i32
                        }
                    } else {
                        let trump_penalty = if Some(c.suit()) == ctx.trump {
                            -500
                        } else {
                            0
                        };
                        400 + trump_penalty - c.rank() as i32
                    }
                }
            } else {
                // Leading to a new trick: higher cards first.
                c.rank() as i32 * 10
            };
            scores[i] = score;
        }

        // Insertion sort descending by score (n is small, typically <= 13).
        for i in 1..n {
            let key_card = moves[i];
            let key_score = scores[i];
            let mut j = i;
            while j > 0 && scores[j - 1] < key_score {
                moves[j] = moves[j - 1];
                scores[j] = scores[j - 1];
                j -= 1;
            }
            moves[j] = key_card;
            scores[j] = key_score;
        }
    }
}

#[inline]
fn first_legal_move(state: &State, ctx: &RootContext) -> Option<Card> {
    let mut moves = Vec::with_capacity(16);
    state.legal_moves_equiv(ctx, &mut moves);
    moves.first().copied()
}

#[inline]
fn card_beats(c: Card, best: Card, led_suit: Suit, trump: Option<Suit>) -> bool {
    if Some(c.suit()) == trump {
        if Some(best.suit()) == trump {
            c.rank() > best.rank()
        } else {
            true
        }
    } else if Some(best.suit()) == trump {
        false
    } else {
        c.suit() == led_suit && c.rank() > best.rank()
    }
}

#[inline]
fn current_trick_best(state: &State, trump: Option<Suit>) -> (Player, Card) {
    debug_assert!(state.trick_len > 0);
    let led_suit = state.trick_cards[0].suit();
    let mut best_offset = 0usize;
    let mut best_card = state.trick_cards[0];
    for i in 1..state.trick_len as usize {
        let c = state.trick_cards[i];
        if card_beats(c, best_card, led_suit, trump) {
            best_offset = i;
            best_card = c;
        }
    }
    (Player::from_usize(state.lead.index() + best_offset), best_card)
}

/// Update `min_rank` for a just-completed 4-card trick.
///
/// If the winning card's suit was contested by at least one other card in the trick,
/// the winning card's rank mattered, so `min_rank[ws] = min_rank[ws].min(winner_card.rank())`.
#[inline]
fn update_trick_min_rank(trick_lead: Player, next: &State, min_rank: &mut [u8; 4]) {
    let win_offset = (next.lead.index() + 4 - trick_lead.index()) & 3;
    let winner_card = next.trick_cards[win_offset];
    let ws = winner_card.suit_idx();
    let mut count = 0u8;
    for tc in &next.trick_cards {
        if tc.suit_idx() == ws {
            count += 1;
        }
    }
    if count >= 2 {
        min_rank[ws] = min_rank[ws].min(winner_card.rank());
    }
}

/// Pick up to `max_count` diverse active shape indices from `state.valid_shapes`:
/// first, last, max/min trump length (if trump), max/min suit imbalance, plus evenly spaced.
fn select_diverse_shapes(state: &State, ctx: &RootContext, max_count: usize) -> Vec<usize> {
    let active: Vec<usize> = state.valid_shapes.iter_ones().collect();
    if active.len() <= max_count {
        return active;
    }

    let mut chosen = Vec::with_capacity(max_count);
    #[inline]
    fn push_unique(chosen: &mut Vec<usize>, idx: usize, max_count: usize) {
        if chosen.len() < max_count && !chosen.contains(&idx) {
            chosen.push(idx);
        }
    }

    // 1. First and last active shapes.
    push_unique(&mut chosen, active[0], max_count);
    push_unique(&mut chosen, active[active.len() - 1], max_count);

    // 2. Max and min trump length (if trump contract).
    if let Some(trump_suit) = ctx.trump {
        let ts = trump_suit.index();
        let mut max_t_idx = active[0];
        let mut min_t_idx = active[0];
        let mut max_t = ctx.shapes[max_t_idx][ts];
        let mut min_t = max_t;
        for &idx in &active[1..] {
            let t = ctx.shapes[idx][ts];
            if t > max_t {
                max_t = t;
                max_t_idx = idx;
            }
            if t < min_t {
                min_t = t;
                min_t_idx = idx;
            }
        }
        push_unique(&mut chosen, max_t_idx, max_count);
        push_unique(&mut chosen, min_t_idx, max_count);
    }

    // 3. Most imbalanced (max sum of squares) and most balanced (min sum of squares).
    let imbalance = |idx: usize| -> u16 {
        let s = ctx.shapes[idx];
        (s[0] as u16) * (s[0] as u16)
            + (s[1] as u16) * (s[1] as u16)
            + (s[2] as u16) * (s[2] as u16)
            + (s[3] as u16) * (s[3] as u16)
    };
    let mut max_imb_idx = active[0];
    let mut min_imb_idx = active[0];
    let mut max_imb = imbalance(max_imb_idx);
    let mut min_imb = max_imb;
    for &idx in &active[1..] {
        let imb = imbalance(idx);
        if imb > max_imb {
            max_imb = imb;
            max_imb_idx = idx;
        }
        if imb < min_imb {
            min_imb = imb;
            min_imb_idx = idx;
        }
    }
    push_unique(&mut chosen, max_imb_idx, max_count);
    push_unique(&mut chosen, min_imb_idx, max_count);

    // 4. Fill remaining slots with evenly spaced indices across `active`.
    let remaining = max_count.saturating_sub(chosen.len());
    if remaining > 0 {
        for i in 1..=remaining {
            let pos = (i * (active.len() - 1)) / (remaining + 1);
            push_unique(&mut chosen, active[pos], max_count);
        }
    }
    // Fallback if evenly spaced collided with already-chosen indices.
    if chosen.len() < max_count {
        for &idx in &active {
            push_unique(&mut chosen, idx, max_count);
            if chosen.len() >= max_count {
                break;
            }
        }
    }

    chosen
}

/// If `card` belongs to a single-owner touching equivalence run whose top card is guaranteed
/// to have the exact same Sure Tricks value as `card`, returns that top representative card.
fn find_exact_equiv_rep(state: &State, ctx: &RootContext, card: Card) -> Option<Card> {
    let player = state.current_player();
    let s = card.suit_idx();
    let bit = card.bit();
    let bucket = match player {
        Player::North | Player::South => state.ns_cards[player.ns_index()][s],
        Player::East | Player::West => {
            let pinned = if player == Player::East {
                state.pinned_e[s]
            } else {
                state.pinned_w[s]
            };
            if (pinned & bit) != 0 {
                pinned
            } else if (state.floating[s] & bit) != 0 {
                let partner_to_play = state.trick_len < 2;
                let partner_can_compare = if let Some(led_s) = state.led_suit() {
                    if led_s.index() == s {
                        partner_to_play
                    } else {
                        partner_to_play && ctx.trump == Some(Suit::from_usize(s))
                    }
                } else {
                    true
                };
                if partner_can_compare {
                    return None;
                }
                state.floating[s]
            } else {
                return None;
            }
        }
    };

    let live = state.live_cards_in_suit(s);
    let mut top = card.rank();

    let mut above = live & (!0u16 << (card.rank() + 1));
    while above != 0 {
        let r = above.trailing_zeros() as u8;
        let b = 1u16 << r;
        above &= !b;
        if (bucket & b) == 0 {
            break;
        }
        top = r;
    }

    if top != card.rank() {
        Some(Card::new(card.suit(), top))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{parse_hand, DealProblem};

    fn verify_move_scores(problem: &DealProblem, played: &[&str]) {
        let (ctx, mut state) = RootContext::build(problem).expect("valid problem");
        for &card_str in played {
            let card = Card::parse(card_str).expect("valid card");
            state = state.apply_move(&ctx, card).expect("legal played card");
        }

        let mut solver = Solver::new(SolveConfig::default());
        let root_res = solver.solve(&state, &ctx);
        assert!(!root_res.aborted);

        let mut callback_count = 0usize;
        let (scores, aborted) = solver.score_legal_moves(&state, &ctx, |_, _| {
            callback_count += 1;
        });
        assert!(!aborted);
        assert_eq!(callback_count, scores.len());

        let mut all_moves = Vec::new();
        state.legal_moves_all(&ctx, &mut all_moves);
        assert_eq!(
            scores.len(),
            all_moves.len(),
            "every legal move must be scored"
        );

        for &c in &all_moves {
            let entry = scores.iter().find(|&&(sc, _)| sc == c);
            assert!(entry.is_some(), "missing score for {:?}", c);
        }

        if state.current_player().is_declarer_side() {
            assert_eq!(
                scores.iter().map(|&(_, s)| s).max(),
                Some(root_res.sure_tricks),
                "max move score on declarer turn must equal root sure_tricks"
            );
        } else {
            assert_eq!(
                scores.iter().map(|&(_, s)| s).min(),
                Some(root_res.sure_tricks),
                "min move score on defender turn must equal root sure_tricks"
            );
        }

        // Cross-check every single move score against a fresh cold solve.
        for &(c, score) in &scores {
            let next = state.apply_move(&ctx, c).expect("legal move");
            let mut fresh = Solver::new(SolveConfig::default());
            let fresh_res = fresh.solve(&next, &ctx);
            assert_eq!(
                score, fresh_res.sure_tricks,
                "score mismatch for {:?}",
                c
            );
        }
    }

    #[test]
    fn score_legal_moves_declarer_and_defender_turns() {
        // 1. Declarer turn in NT with touching cards (AKQ and 5432).
        let p1 = DealProblem {
            north: parse_hand("AKQ.54.32.").unwrap(),
            south: parse_hand("32.AK.AKQ.").unwrap(),
            opp_cards: parse_hand("JT987.QJT9.JT987.").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        verify_move_scores(&p1, &[]);
        // Defender (East) turn following suit with a floating run of 5 cards (JT987).
        verify_move_scores(&p1, &["SA"]);
        // South (3rd hand) turn.
        verify_move_scores(&p1, &["SA", "S7"]);
        // West (4th hand) turn with floating run.
        verify_move_scores(&p1, &["SA", "S7", "S2"]);

        // 2. Trump contract with defender on lead.
        let p2 = DealProblem {
            north: parse_hand("AK2.Q3.54.").unwrap(),
            south: parse_hand("Q43.A2.AK.").unwrap(),
            opp_cards: parse_hand("JT98.KJT98.QJT98.").unwrap(),
            trump: Some(Suit::Spades),
            lead: Player::East,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        verify_move_scores(&p2, &[]);
        // South following to East's lead.
        verify_move_scores(&p2, &["HK"]);
        // West in 3rd hand.
        verify_move_scores(&p2, &["HK", "H2"]);
    }
}
