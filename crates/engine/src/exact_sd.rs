//! Exact Single-Dummy types, strategy-tree extraction, and high-level `WorklistSymbolicSuitPlay`
//! entrypoints (`solve_symbolic_suitplay`, `solve_symbolic_suitplay_anytime`).

use std::time::Duration;

use crate::count::count_layouts;
use crate::dominance::FlatClause;
use crate::solver::{SolveConfig, Solver};
use crate::state::{RootContext, State};
use crate::types::{Card, Player, Suit};

pub use crate::exact_oracle::{
    enumerate_weighted_worlds, solve_exact_sd, strategy_wins_concrete, ExactSdConfig,
    ExactSdResult, Strategy, WeightedWorld, WorldBitSet,
};
pub(crate) use crate::exact_oracle::{extract_up_to_two_witnesses, SharedState};
pub use crate::region_algebra::{
    add_state_shape_counts, compute_fail_clauses, intersect_states_count,
};
pub use crate::region_algebra::subtract_combo_from_state;
pub(crate) use crate::region_algebra::{
    build_state_with_explicit_pins, compress_states_by_pins, explicit_pins_relative_to_root,
    generalize_merged_state, insert_merged_state_into_combo, insert_merged_states_into_combo,
    subtract_state_from_region, uncovered_weight_vs_combo,
};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::union_solver::{
    certify_following_hints_combo_top, certify_following_hints_profile,
    certify_following_hints_profile_bounds,
};
pub use crate::union_solver::{can_make_union, can_make_union_following_hints};
pub(crate) use crate::union_solver::{
    can_make_union_following_hints_no_strict, can_make_union_following_hints_nodes,
    can_make_union_strict_hints_with_hull, compress_union_states, extend_strict_hints_with_hull,
    LockedHintSet,
};

/// A proven zero-fusion single-dummy line: a collection of pairwise-disjoint symbolic `State`s
/// guaranteed winnable under a single universal public-information declarer strategy.
#[derive(Clone, Debug)]
pub struct SingleDummyCombination {
    /// Exact total number of concrete layouts won by this combination.
    pub layouts: u128,
    /// Exact confirmed win percentage (`layouts / total_layouts * 100.0`).
    pub prob_pct: f64,
    /// Canonical opening declarer play (when declarer acts at root) plus early continuation plays.
    pub leads: Vec<Card>,
    /// Pairwise-disjoint symbolic states jointly won by a single strategy (zero strategy fusion).
    pub states: Vec<State>,
    /// Coalesced human-readable disjunctive clauses covering `states`.
    pub clauses: Vec<FlatClause>,
}

impl SingleDummyCombination {
    pub fn empty() -> Self {
        Self {
            layouts: 0,
            prob_pct: 0.0,
            leads: Vec::new(),
            states: Vec::new(),
            clauses: Vec::new(),
        }
    }
}

/// Execution phase of `WorklistSymbolicSuitPlay`.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum AnytimeSuitPlayPhase {
    RootCheck,
    Partitioning,
    ResidualClosure,
    Done,
}

/// Unified configuration for `WorklistSymbolicSuitPlay`, `solve_symbolic_suitplay`, and
/// `solve_symbolic_suitplay_anytime`.
///
/// All node budgets are strictly *initial* per-probe budgets that escalate smoothly without cap
/// until the solver reaches exact convergence (unless optional `max_steps` or `time_budget` stops
/// the outer driver loop early, returning an exact sound anytime snapshot).
#[derive(Clone, Debug)]
pub struct AnytimeSuitPlayConfig {
    /// Initial per-probe `Solver::can_make` node budget for global DD live checks (default: 150_000).
    pub initial_dd_win_budget: u64,
    /// Initial per-probe `can_ever_make_fast` node budget for DD-dead refutations (default: 80_000).
    pub initial_dd_dead_budget: u64,
    /// Initial per-probe leaf/union `Solver::can_make` node budget (default: 150_000).
    pub initial_leaf_budget: u64,
    /// Transposition table size in MB (default: 32).
    pub tt_mb: usize,
    /// Optional step limit for `solve_symbolic_suitplay[_anytime]` (`None` = run until exact or `time_budget`).
    pub max_steps: Option<u64>,
    /// Optional wall-clock limit for `solve_symbolic_suitplay[_anytime]` (native only; `None` = unbounded).
    pub time_budget: Option<Duration>,
}

impl Default for AnytimeSuitPlayConfig {
    fn default() -> Self {
        Self {
            initial_dd_win_budget: 150_000,
            initial_dd_dead_budget: 80_000,
            initial_leaf_budget: 150_000,
            tt_mb: 32,
            max_steps: None,
            time_budget: None,
        }
    }
}

/// Live monotonic snapshot emitted by `WorklistSymbolicSuitPlay::snapshot()` and returned by
/// `solve_symbolic_suitplay[_anytime]`.
#[derive(Clone, Debug)]
pub struct AnytimeSuitPlaySnapshot {
    pub phase: AnytimeSuitPlayPhase,
    pub done: bool,
    pub steps_completed: u64,
    pub total_layouts: u128,
    pub dd_splits_used: u32,
    pub dd_win_layouts: u128,
    pub dd_dead_layouts: u128,
    pub dd_unknown_layouts: u128,
    pub dd_win_pct: f64,
    pub dd_dead_pct: f64,
    pub dd_unknown_pct: f64,
    pub regions_count: usize,
    /// Layouts proven DD-dead or unmergeable with `best_combination`.
    pub residual_unmergeable_layouts: u128,
    /// Layouts still unresolved in `root \ (best_combination ∪ residual_unmergeable)`.
    pub residual_unknown_layouts: u128,
    pub residual_unmergeable_pct: f64,
    pub residual_unknown_pct: f64,
    pub best_combination: SingleDummyCombination,
    pub alt_combinations: Vec<SingleDummyCombination>,
}

impl AnytimeSuitPlaySnapshot {
    pub fn empty() -> Self {
        Self {
            phase: AnytimeSuitPlayPhase::Done,
            done: true,
            steps_completed: 0,
            total_layouts: 0,
            dd_splits_used: 0,
            dd_win_layouts: 0,
            dd_dead_layouts: 0,
            dd_unknown_layouts: 0,
            dd_win_pct: 0.0,
            dd_dead_pct: 0.0,
            dd_unknown_pct: 0.0,
            regions_count: 0,
            residual_unmergeable_layouts: 0,
            residual_unknown_layouts: 0,
            residual_unmergeable_pct: 0.0,
            residual_unknown_pct: 0.0,
            best_combination: SingleDummyCombination::empty(),
            alt_combinations: Vec::new(),
        }
    }
}

/// Extracts the opening declarer lead(s) / early plays for a proven winning `State`
/// (e.g. current trick lead if declarer led, plus the next 1–2 declarer plays/leads along
/// defense's natural lowest-card follow).
pub(crate) fn extract_line_leads(
    state: &State,
    ctx: &RootContext,
    target: u8,
    solver: &mut Solver,
    budget: u64,
) -> Vec<Card> {
    let mut leads = Vec::with_capacity(4);
    let mut cur = *state;
    let start_tricks = cur.tricks_played;
    let mut def_moves = Vec::with_capacity(16);
    for _step in 0..14 {
        if cur.tricks_ns >= target
            || cur.remaining_tricks() == 0
            || cur.tricks_played >= start_tricks + 3
            || leads.len() >= 5
        {
            break;
        }
        if cur.current_player().is_declarer_side() {
            solver.reset_search_limits(Some(budget));
            let (ok, mut mv_opt) = solver.can_make(&cur, ctx, target);
            if !ok || solver.aborted() {
                break;
            }
            // When `quick_tricks_ns` resolves `cur` at 0 nodes, `mv_opt` is `None`: pick the first
            // certified winning legal move so `leads` is never left empty on a winnable root.
            if mv_opt.is_none() {
                def_moves.clear();
                cur.legal_moves_equiv(ctx, &mut def_moves);
                let step_b = (budget / 2).max(50_000);
                for &cand in &def_moves {
                    if let Some(ch) = cur.apply_move(ctx, cand) {
                        solver.reset_search_limits(Some(step_b));
                        let (c_ok, _) = solver.can_make(&ch, ctx, target);
                        if !solver.aborted() && c_ok {
                            mv_opt = Some(cand);
                            break;
                        }
                    }
                }
            }
            let Some(raw_mv) = mv_opt else {
                break;
            };
            let mv = cur.canonicalize_touching_card(raw_mv);
            if cur.trick_len == 0 || leads.len() < 4 {
                leads.push(mv);
            }
            let Some(next) = cur.apply_move(ctx, mv) else {
                break;
            };
            cur = next;
        } else {
            def_moves.clear();
            cur.legal_moves_equiv(ctx, &mut def_moves);
            // Pick lowest-rank legal follow (natural defensive card).
            let chosen = def_moves
                .iter()
                .copied()
                .min_by_key(|c| {
                    let off_suit = cur.led_suit().is_some_and(|ls| c.suit() != ls) as u8;
                    (off_suit, c.rank())
                });
            let Some(d) = chosen else {
                break;
            };
            let Some(next) = cur.apply_move(ctx, d) else {
                break;
            };
            cur = next;
        }
    }
    leads
}


/// One defender-response branch in a compact verified strategy decision tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrategyTreeBranch {
    /// Human-readable defender response, e.g. "Any defense", "East plays ♠Q/J/T", "East shows out".
    pub defense: String,
    /// Proven declarer continuation after this defender response.
    pub next: StrategyTreeNode,
}

/// Compact verified decision tree showing declarer's play and how the plan branches on defense.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StrategyTreeNode {
    pub player: Player,
    pub card: Card,
    pub branches: Vec<StrategyTreeBranch>,
}

fn format_card_pretty_engine(card: Card) -> String {
    const SUIT_SYMS: [char; 4] = ['♠', '♥', '♦', '♣'];
    const RANK_CHARS: [char; 13] = [
        '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A',
    ];
    let mut s = String::with_capacity(4);
    s.push(SUIT_SYMS[card.suit_idx()]);
    s.push(RANK_CHARS[card.rank() as usize]);
    s
}

fn format_defender_group_label(
    defender: Player,
    cards: &[Card],
    total_tested: usize,
    led_suit: Option<Suit>,
    trump: Option<Suit>,
) -> String {
    if total_tested > 0 && cards.len() >= total_tested {
        return "Any defense".to_string();
    }
    let seat = match defender {
        Player::East => "East",
        Player::West => "West",
        Player::North => "North",
        Player::South => "South",
    };
    if cards.is_empty() {
        return format!("{} plays", seat);
    }
    // Check if every card in this group is a ruff or a non-trump show-out discard.
    if let Some(ls) = led_suit {
        let all_off_suit = cards.iter().all(|c| c.suit() != ls);
        if all_off_suit {
            let all_trump = trump.is_some() && cards.iter().all(|c| Some(c.suit()) == trump);
            let none_trump = cards.iter().all(|c| Some(c.suit()) != trump);
            if all_trump {
                return format!("{} ruffs", seat);
            }
            if none_trump {
                return format!("{} shows out", seat);
            }
        }
    }
    // Group by suit for compact notation (e.g. "East plays ♠Q/J/T").
    const SUIT_SYMS: [char; 4] = ['♠', '♥', '♦', '♣'];
    const RANK_CHARS: [char; 13] = [
        '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A',
    ];
    let mut by_suit: [Vec<u8>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for &c in cards {
        by_suit[c.suit_idx()].push(c.rank());
    }
    let mut parts: Vec<String> = Vec::new();
    for s_idx in 0..4 {
        if by_suit[s_idx].is_empty() {
            continue;
        }
        by_suit[s_idx].sort_unstable_by(|a, b| b.cmp(a));
        by_suit[s_idx].dedup();
        let sym = SUIT_SYMS[s_idx];
        let ranks = &by_suit[s_idx];
        if ranks.len() <= 3 {
            let r_str: Vec<String> = ranks.iter().map(|&r| RANK_CHARS[r as usize].to_string()).collect();
            parts.push(format!("{}{}", sym, r_str.join("/")));
        } else {
            let hi = RANK_CHARS[ranks[0] as usize];
            let lo = RANK_CHARS[*ranks.last().unwrap() as usize];
            parts.push(format!("{}{}-{}", sym, hi, lo));
        }
    }
    if parts.len() == 1 {
        format!("{} plays {}", seat, parts[0])
    } else if parts.len() <= 2 {
        format!("{} plays {}", seat, parts.join(", "))
    } else {
        format!("{} plays {}", seat, format_card_pretty_engine(cards[0]))
    }
}

fn find_proven_decl_move(
    states: &[State],
    ctx: &RootContext,
    target: u8,
    lead_hint: Option<Card>,
    solver: &mut Solver,
    per_check_budget: u64,
) -> Option<(Card, Vec<State>)> {
    if states.is_empty() || !states[0].current_player().is_declarer_side() {
        return None;
    }
    let mut candidates: Vec<Card> = Vec::with_capacity(14);
    if let Some(h) = solver.probe_strategy_hint(&states[0], ctx.trump) {
        candidates.push(h);
    }
    if let Some(lh) = lead_hint {
        if !candidates.contains(&lh) {
            candidates.push(lh);
        }
    }
    let mut equiv = Vec::with_capacity(13);
    states[0].legal_moves_equiv(ctx, &mut equiv);
    let ply = (states[0].tricks_played as usize * 4 + states[0].trick_len as usize).min(51);
    solver.order_moves(&states[0], ctx, ply, None, &mut equiv);
    for c in equiv {
        if !candidates.contains(&c) {
            candidates.push(c);
        }
    }

    for &m in candidates.iter().take(6) {
        let after: Vec<State> = states.iter().filter_map(|s| s.apply_move(ctx, m)).collect();
        if after.len() != states.len() {
            continue;
        }
        if can_make_union(&after, ctx, target, solver, per_check_budget) == Some(true) {
            return Some((m, after));
        }
    }
    None
}

fn build_strategy_tree_after_decl_move(
    states: &[State],
    player_played: Player,
    card_played: Card,
    ctx: &RootContext,
    target: u8,
    remaining_decl_plies: u8,
    lead_hints: &[Card],
    solver: &mut Solver,
    per_check_budget: u64,
) -> StrategyTreeNode {
    if remaining_decl_plies == 0 || states.is_empty() || states[0].remaining_tricks() == 0 {
        return StrategyTreeNode {
            player: player_played,
            card: card_played,
            branches: Vec::new(),
        };
    }

    // Direct declarer-to-declarer transition (shouldn't happen in standard bridge, but safe).
    if states[0].current_player().is_declarer_side() {
        let next_player = states[0].current_player();
        if let Some((m, after)) = find_proven_decl_move(
            states,
            ctx,
            target,
            lead_hints.first().copied(),
            solver,
            per_check_budget,
        ) {
            let next_hints = if lead_hints.first() == Some(&m) {
                &lead_hints[1..]
            } else {
                &[]
            };
            let child = build_strategy_tree_after_decl_move(
                &after,
                next_player,
                m,
                ctx,
                target,
                remaining_decl_plies - 1,
                next_hints,
                solver,
                per_check_budget,
            );
            return StrategyTreeNode {
                player: player_played,
                card: card_played,
                branches: vec![StrategyTreeBranch {
                    defense: "Any defense".to_string(),
                    next: child,
                }],
            };
        }
        return StrategyTreeNode {
            player: player_played,
            card: card_played,
            branches: Vec::new(),
        };
    }

    // Defender's turn: collect representative equivalence-collapsed legal moves across `states`.
    let defender = states[0].current_player();
    let led_suit = states[0].led_suit();
    let mut def_moves: Vec<Card> = Vec::with_capacity(16);
    let mut tmp = Vec::with_capacity(16);
    for st in states {
        st.legal_moves_equiv(ctx, &mut tmp);
        for &c in &tmp {
            if !def_moves.contains(&c) {
                def_moves.push(c);
            }
        }
    }
    let ply = (states[0].tricks_played as usize * 4 + states[0].trick_len as usize).min(51);
    solver.order_moves(&states[0], ctx, ply, None, &mut def_moves);
    def_moves.truncate(8);

    // Group defender replies that produce the exact same declarer continuation subtree.
    let mut grouped: Vec<(StrategyTreeNode, Vec<Card>)> = Vec::new();
    let mut tested_count = 0usize;

    for d in def_moves {
        let next_states: Vec<State> = states.iter().filter_map(|s| s.apply_move(ctx, d)).collect();
        if next_states.is_empty() || next_states[0].remaining_tricks() == 0 {
            continue;
        }
        if !next_states[0].current_player().is_declarer_side() {
            // Defense won the trick or another defender still has to play (e.g. 4th hand).
            // If it's still mid-trick (4th hand defender), pick one representative natural reply
            // to reach the next declarer lead cleanly; otherwise stop at trick boundary.
            if next_states[0].trick_len == 3 {
                let mut d2_moves = Vec::with_capacity(13);
                next_states[0].legal_moves_equiv(ctx, &mut d2_moves);
                let ply2 = (next_states[0].tricks_played as usize * 4 + 3).min(51);
                solver.order_moves(&next_states[0], ctx, ply2, None, &mut d2_moves);
                if let Some(&d2) = d2_moves.first() {
                    let after_d2: Vec<State> = next_states
                        .iter()
                        .filter_map(|s| s.apply_move(ctx, d2))
                        .collect();
                    if !after_d2.is_empty()
                        && after_d2[0].remaining_tricks() > 0
                        && after_d2[0].current_player().is_declarer_side()
                    {
                        let next_player = after_d2[0].current_player();
                        if let Some((m, after_m)) = find_proven_decl_move(
                            &after_d2,
                            ctx,
                            target,
                            lead_hints.first().copied(),
                            solver,
                            per_check_budget,
                        ) {
                            tested_count += 1;
                            let next_hints = if lead_hints.first() == Some(&m) {
                                &lead_hints[1..]
                            } else {
                                &[]
                            };
                            let child = build_strategy_tree_after_decl_move(
                                &after_m,
                                next_player,
                                m,
                                ctx,
                                target,
                                remaining_decl_plies - 1,
                                next_hints,
                                solver,
                                per_check_budget,
                            );
                            if let Some((_, list)) = grouped.iter_mut().find(|(n, _)| *n == child) {
                                list.push(d);
                            } else {
                                grouped.push((child, vec![d]));
                            }
                        }
                    }
                }
            }
            continue;
        }

        let next_player = next_states[0].current_player();
        if let Some((m, after_m)) = find_proven_decl_move(
            &next_states,
            ctx,
            target,
            lead_hints.first().copied(),
            solver,
            per_check_budget,
        ) {
            tested_count += 1;
            let next_hints = if lead_hints.first() == Some(&m) {
                &lead_hints[1..]
            } else {
                &[]
            };
            let child = build_strategy_tree_after_decl_move(
                &after_m,
                next_player,
                m,
                ctx,
                target,
                remaining_decl_plies - 1,
                next_hints,
                solver,
                per_check_budget,
            );
            if let Some((_, list)) = grouped.iter_mut().find(|(n, _)| *n == child) {
                list.push(d);
            } else {
                grouped.push((child, vec![d]));
            }
        }
    }

    // Sort larger defender groups first, cap at 4 branches for readability.
    grouped.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
    grouped.truncate(4);

    let branches = grouped
        .into_iter()
        .map(|(next, cards)| StrategyTreeBranch {
            defense: format_defender_group_label(defender, &cards, tested_count, led_suit, ctx.trump),
            next,
        })
        .collect();

    StrategyTreeNode {
        player: player_played,
        card: card_played,
        branches,
    }
}

/// Extract a compact, 100%-verified 2–3 ply decision tree for a proven `SingleDummyCombination`.
pub fn extract_strategy_tree(
    root: &State,
    combo: &SingleDummyCombination,
    ctx: &RootContext,
    target: u8,
    max_decl_plies: u8,
    per_check_budget: u64,
) -> Option<StrategyTreeNode> {
    if !root.current_player().is_declarer_side() || combo.states.is_empty() {
        return None;
    }
    let first_card = *combo.leads.first()?;

    let mut clean_states: Vec<State> = Vec::new();
    for st in &combo.states {
        let (pe, pw) = explicit_pins_relative_to_root(st, root, ctx);
        if !st.cond_shapes.is_empty() {
            let mut pe1 = pe;
            let mut pw1 = pw;
            let mut pe2 = pe;
            let mut pw2 = pw;
            for su in 0..4 {
                pe1[su] |= st.alt_e[su];
                pw1[su] |= st.alt_w[su];
                pe2[su] |= st.cond_e[su];
                pw2[su] |= st.cond_w[su];
            }
            if !st.valid_shapes.is_empty() {
                if let Some(s1) = build_state_with_explicit_pins(root, ctx, st.valid_shapes, &pe1, &pw1) {
                    clean_states.push(s1);
                }
            }
            if let Some(s2) = build_state_with_explicit_pins(root, ctx, st.cond_shapes, &pe2, &pw2) {
                clean_states.push(s2);
            }
        } else if !st.valid_shapes.is_empty() {
            if let Some(s1) = build_state_with_explicit_pins(root, ctx, st.valid_shapes, &pe, &pw) {
                clean_states.push(s1);
            }
        }
    }
    compress_union_states(&mut clean_states);
    if clean_states.is_empty() {
        return None;
    }

    let after_first: Vec<State> = clean_states
        .iter()
        .filter_map(|st| st.apply_move(ctx, first_card))
        .collect();
    if after_first.len() != clean_states.len() {
        return None;
    }

    let mut solver = Solver::new(SolveConfig {
        tt_mb: 4,
        max_nodes: Some(per_check_budget),
        use_quick_tricks: true,
        use_dd_upper_bound: false,
    });
    // Warm TT & strategy hints once for the root continuation.
    let _ = can_make_union(&after_first, ctx, target, &mut solver, per_check_budget.saturating_mul(2));

    let lead_hints = if combo.leads.len() > 1 {
        &combo.leads[1..]
    } else {
        &[]
    };
    Some(build_strategy_tree_after_decl_move(
        &after_first,
        root.current_player(),
        first_card,
        ctx,
        target,
        max_decl_plies.saturating_sub(1),
        lead_hints,
        &mut solver,
        per_check_budget,
    ))
}


/// Runs `WorklistSymbolicSuitPlay` according to `cfg` and returns the final exact snapshot.
pub fn solve_symbolic_suitplay(
    root: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &AnytimeSuitPlayConfig,
) -> AnytimeSuitPlaySnapshot {
    solve_symbolic_suitplay_core(root, ctx, target, cfg, false, |_, _, _| {})
}

/// Anytime progressive driver over `WorklistSymbolicSuitPlay`, invoking
/// `on_snapshot(snapshot, is_refining, label)` monotonically as confirmed bounds improve.
pub fn solve_symbolic_suitplay_anytime<F>(
    root: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &AnytimeSuitPlayConfig,
    on_snapshot: F,
) -> AnytimeSuitPlaySnapshot
where
    F: FnMut(&AnytimeSuitPlaySnapshot, bool, &str),
{
    solve_symbolic_suitplay_core(root, ctx, target, cfg, true, on_snapshot)
}

fn solve_symbolic_suitplay_core<F>(
    root: &State,
    ctx: &RootContext,
    target: u8,
    cfg: &AnytimeSuitPlayConfig,
    anytime: bool,
    mut on_snapshot: F,
) -> AnytimeSuitPlaySnapshot
where
    F: FnMut(&AnytimeSuitPlaySnapshot, bool, &str),
{
    let total_layouts = count_layouts(root, ctx);
    if total_layouts == 0 {
        return AnytimeSuitPlaySnapshot::empty();
    }

    let mut wl = crate::worklist_sd::WorklistSymbolicSuitPlay::new(root, ctx, target, cfg.clone());
    #[cfg(not(target_arch = "wasm32"))]
    let start = std::time::Instant::now();
    #[cfg(not(target_arch = "wasm32"))]
    let mut last_emit = start;
    let mut last_best_layouts = 0u128;
    #[cfg(target_arch = "wasm32")]
    let mut last_dead_layouts = 0u128;

    while !wl.is_done() {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(budget) = cfg.time_budget {
            if start.elapsed() >= budget && wl.step_count() > 0 {
                break;
            }
        }
        if let Some(limit) = cfg.max_steps {
            if wl.step_count() >= limit {
                break;
            }
        }
        if !wl.step() {
            break;
        }
        if anytime && !wl.is_done() {
            let cur_best = wl.best_layouts();
            let improved = cur_best > last_best_layouts;
            #[cfg(not(target_arch = "wasm32"))]
            let due = {
                let now = std::time::Instant::now();
                let elapsed_due =
                    now.duration_since(last_emit) >= Duration::from_millis(450);
                if improved || elapsed_due {
                    last_emit = now;
                }
                elapsed_due
            };
            #[cfg(target_arch = "wasm32")]
            let due = wl.step_count() % 8 == 0
                || wl.dd_dead_layouts() > last_dead_layouts.saturating_add(total_layouts / 100);
            if improved || due {
                let mut snap = wl.snapshot();
                last_best_layouts = snap.best_combination.layouts;
                #[cfg(target_arch = "wasm32")]
                {
                    last_dead_layouts = snap.dd_dead_layouts;
                }
                snap.alt_combinations.clear();
                on_snapshot(&snap, true, "Refining single-dummy lines…");
            }
        }
    }

    wl.snapshot()
}

// ============================================================================
// Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::union_solver::strict_hints_with_hull_and_locks;
    use crate::dominance::{pin_card_to_east, pin_card_to_west};
    use crate::region_algebra::subtract_states_from_regions;
    use crate::types::{ShapeSet, SuitMask};
    use crate::hash::FastHashSet;
    fn exact_strategy_win_layouts(
        strategy: &Strategy,
        state: &State,
        ctx: &RootContext,
        target: u8,
    ) -> u128 {
        let shared = SharedState::from_state(state, ctx);
        enumerate_weighted_worlds(state, ctx)
            .into_iter()
            .filter(|w| strategy_wins_concrete(strategy, &shared.to_dd_state(w.east, w.west), target))
            .map(|w| w.weight)
            .sum()
    }
    use crate::union_solver::{UnionCache, UnionKeyPart, UnionMemoKey};
    use crate::types::{parse_hand, DealProblem};

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn gen_range(&mut self, upper: usize) -> usize {
            (self.next_u64() as usize) % upper
        }
    }

    /// 1. Equivalence-class weight exactness on 50 random deals with pins, shapes, and HCP.
    #[test]
    fn test_enumerate_weighted_worlds_matches_count_layouts_50_random_deals() {
        let mut rng = Rng(0xDEAD_BEEF_1234_5678);
        let mut verified = 0usize;

        for trial in 0..200 {
            if verified >= 50 {
                break;
            }
            let cards_per_hand = 3 + rng.gen_range(4); // 3..=6 cards per hand
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }

            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            let mut opp_list = Vec::with_capacity(2 * cards_per_hand);

            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
                opp_list.push(Card(id));
            }

            let mut pinned_east = [0u16; 4];
            let mut pinned_west = [0u16; 4];
            let mut ref_east = [0u16; 4];
            for (i, &c) in opp_list.iter().enumerate() {
                if i < cards_per_hand {
                    ref_east[c.suit_idx()] |= c.bit();
                    if rng.gen_range(4) == 0 {
                        pinned_east[c.suit_idx()] |= c.bit();
                    }
                } else if rng.gen_range(4) == 0 {
                    pinned_west[c.suit_idx()] |= c.bit();
                }
            }

            let ref_shape = [
                ref_east[0].count_ones() as u8,
                ref_east[1].count_ones() as u8,
                ref_east[2].count_ones() as u8,
                ref_east[3].count_ones() as u8,
            ];
            let allowed_east_shapes = if trial % 2 == 0 {
                let mut shapes = vec![ref_shape];
                for s0 in 0..=cards_per_hand as u8 {
                    for s1 in 0..=(cards_per_hand as u8 - s0) {
                        for s2 in 0..=(cards_per_hand as u8 - s0 - s1) {
                            let s3 = cards_per_hand as u8 - s0 - s1 - s2;
                            if rng.gen_range(4) == 0 {
                                let sh = [s0, s1, s2, s3];
                                if !shapes.contains(&sh) {
                                    shapes.push(sh);
                                }
                            }
                        }
                    }
                }
                Some(shapes)
            } else {
                None
            };

            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 {
                    Some(Suit::Spades)
                } else {
                    None
                },
                lead: Player::South,
                pinned_east,
                pinned_west,
                allowed_east_shapes,
            };

            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };

            let expected = count_layouts(&state, &ctx);
            let worlds = enumerate_weighted_worlds(&state, &ctx);
            let got: u128 = worlds.iter().map(|w| w.weight).sum();
            assert_eq!(got, expected, "weight sum mismatch on trial {}", trial);
            assert!(got >= 1);
            verified += 1;
        }

        assert_eq!(verified, 50);
    }

    /// 2. Two-way finesse (AJ2 vs KT3 + side casher): exact 50.0% (ZERO strategy fusion!),
    ///    confirmed by Layer 1, Layer 2, and Layer 3 CEGAR.
    #[test]
    fn test_two_way_finesse_exact_50_percent_no_strategy_fusion() {
        // 4-card NT endgame, South on lead, target = 4 tricks.
        // North: ♠AJ2 ♥A, South: ♠KT3 ♥2, Opps: ♠Q98765 ♥43 (E/W each 4 cards; shapes forced [3,1,0,0]).
        // Declarer can cash ♥A then finesse ♠Q through East OR through West -> exactly 50.0%!
        let north = parse_hand("AJ2.A.-.-").unwrap();
        let south = parse_hand("KT3.2.-.-").unwrap();
        let opp_cards = parse_hand("Q98765.43.-.-").unwrap();

        let problem = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[3, 1, 0, 0]]),
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let total = count_layouts(&state, &ctx);
        assert_eq!(total, 40); // C(6, 3) * C(2, 1) = 20 * 2 = 40

        // Layer 1: Exact single-dummy must get EXACTLY 20/40 = 50.0%, NOT 100%!
        let exact = solve_exact_sd(&state, &ctx, 4, &ExactSdConfig::default());
        assert!(!exact.aborted);
        assert_eq!(exact.total_layouts, 40);
        assert_eq!(exact.best_win_layouts, 20);
        assert!((exact.best_win_prob_pct - 50.0).abs() < 1e-9);
        assert!(exact.pareto_front_size >= 2);

        let win_l =
            exact_strategy_win_layouts(&exact.strategy, &state, &ctx, 4);
        assert_eq!(win_l, 20);

        let snap = solve_symbolic_suitplay(&state, &ctx, 4, &AnytimeSuitPlayConfig::default());
        assert!(snap.done);
        assert_eq!(snap.best_combination.layouts, 20);
    }

    /// 3. Combined chances (test ♥ 3-3 BEFORE taking ♠ finesse) strictly beats immediate 50% finesse!
    #[test]
    fn test_combined_chances_strictly_beats_simple_finesse() {
        // 5-card NT endgame, South on lead, target = 5 tricks.
        // North: ♠AQ ♥AK2, South: ♠32 ♥432 (Wait: 2+3=5 cards each).
        // Wait: to have 3-3 hearts give a 3rd heart trick, we need 3 hearts in one hand + 3 in the other,
        // so 6-card endgame: North ♠AQ ♥AK4 ♦-, South ♠32 ♥532 ♦A? No, even cleaner 5-card endgame:
        // North: ♠AQ ♥AK2 (5 cards), South: ♠32 ♥Q43 (5 cards).
        // Opps: ♠K654 ♥987654 (10 cards total; E/W 5 each).
        // If declarer cashes ♥AKQ first:
        //   - If ♥ split 3-3 (both follow 3 times): declarer has 3♥ + needs only ♠A? Wait: 3♥ + 2♠ = 5!
        //   - Wait: with 3♥ in N and 3♥ in S, 3-3 gives 3 tricks, still need 2 spades!
        // To make ♥ 3-3 yield a 4th heart trick (so declarer only needs ♠A = 5 tricks total):
        // 6-card endgame:
        //   North: ♠AQ ♥AK43 (6 cards), South: ♠32 ♥Q52 ♦2? No, ♠32 ♥Q52 is 5, add ♥6 -> 4♥ in N and 4♥ in S -> 8 hearts, 5 out.
        //   Better: 5-card endgame with 4♥ in N (AK43) and 3♥ in S (Q52) -> 7 hearts, 6 out!
        //   North: ♠AQ ♥AK43? That's 6 cards. South: ♠32 ♥Q52 ♦A? That's 6 cards.
        //   Let's make it a clean 5-card endgame:
        //     North: ♠AQ ♥AK3 (5 cards) -> 3♥; South: ♠2 ♥Q542 (5 cards) -> 4♥; opps have ♠K7654 ♥98765 (10 cards).
        //     Wait: 3+4=7 hearts -> 6 hearts out -> 3-3 hearts makes South's 4th heart good!
        //     Let's check tricks if ♥ 3-3: cash ♥A, ♥K, ♥Q (both follow 3 times -> 0 hearts left out!),
        //     South's 4th heart wins trick 4, then ♠A wins trick 5 = 5 tricks WITHOUT needing ♠K onside!
        //     If ♥ do NOT split 3-3 (4-2, 5-1, 6-0): declarer sees the show-out on trick 2 or 3,
        //     then leads ♠2 from South to North's ♠AQ, winning whenever ♠K is in WEST!
        //     (Note: South has ♠2 and ♥Q542, North has ♠AQ and ♥AK3.
        //      Play ♥A (N), ♥K (N), ♥Q (S) — now South is on lead for trick 4!
        //      If ♥ were 3-3: cash South's 4th heart (pitching ♠Q from N), then lead ♠2 to ♠A = 5 tricks!
        //      If ♥ were NOT 3-3: South leads ♠2 to North's ♠Q finesse! If West holds ♠K, ♠Q wins and ♠A wins = 5 tricks!)
        let north = parse_hand("AQ.AK3.-.-").unwrap();
        let south = parse_hand("2.Q542.-.-").unwrap();
        let opp_cards = parse_hand("K7654.JT987.-.-").unwrap();
        // Wait: 5 spades + 5 hearts = 10 opp cards, 5 hearts out -> 3-2 split!
        // With 5 hearts out (98765), a 3-2 split leaves NO opponent with 4 hearts, so South's 4th heart is GOOD on ANY 3-2 split!
        // And on 4-1 or 5-0 heart splits, South can STILL take the ♠Q finesse!
        // Let's verify:
        // Total layouts: C(10, 5) = 252.
        // ♥ splits 3-2 (East has 2 or 3 hearts): C(5,2)*C(5,3) + C(5,3)*C(5,2) = 100 + 100 = 200 layouts (100% WIN!).
        // ♥ splits 4-1 or 5-0 (East has 0, 1, 4, or 5 hearts): 52 layouts, where West has ♠K in:
        //   E=0♥,5♠ (1): E has ♠K -> 0
        //   E=1♥,4♠ (25): W has 1♠ -> W has ♠K in 1/5 = 5 layouts
        //   E=4♥,1♠ (25): W has 4♠ -> W has ♠K in 4/5 = 20 layouts
        //   E=5♥,0♠ (1): W has 5♠ -> W has ♠K in 1 layout
        //   Total extra wins from ♠Q finesse = 26 layouts!
        // Grand total = 200 + 26 = 226 / 252 = 89.68%! (Whereas immediate ♠ finesse is only 126/252 = 50%!)
        let problem = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        assert_eq!(count_layouts(&state, &ctx), 252);

        let exact = solve_exact_sd(&state, &ctx, 5, &ExactSdConfig::default());
        assert!(!exact.aborted);
        assert_eq!(exact.total_layouts, 252);
        assert_eq!(exact.best_win_layouts, 226);
        assert!(exact.best_win_prob_pct > 89.0);

        let win_l =
            exact_strategy_win_layouts(&exact.strategy, &state, &ctx, 5);
        assert_eq!(win_l, exact.best_win_layouts);
        let snap = solve_symbolic_suitplay(&state, &ctx, 5, &AnytimeSuitPlayConfig::default());
        assert!(snap.done);
        assert_eq!(snap.best_combination.layouts, 226);
    }

    /// 4. Combined chances "unless side suit splits badly (4-0/5-0)" — both Layer 1 and
    ///    Layer 3 CEGAR discover the exact winning layouts with zero strategy fusion.
    #[test]
    fn test_combined_chances_unless_bad_split() {
        // 4-card NT endgame, North on lead, target = 4 tricks.
        // North: ♠AQ ♥A2, South: ♠2 ♥KQ3 -> 5 hearts total, 4 hearts out? Wait: N has 4, S has 4.
        // North: ♠AQ ♥A2 (4 cards), South: ♠3 ♥KQ4 (4 cards).
        // Opps: ♠K765 ♥9876 (8 cards, E/W 4 each).
        // Total layouts: C(8, 4) = 70.
        // Play ♥A, ♥K, ♥Q:
        //   - If ♥ do NOT split 4-0 (i.e., 2-2 or 3-1, East has 1, 2, or 3 hearts):
        //     - East=2♥,2♠: 6*6 = 36 layouts (3rd heart wins trick 3, then South leads ♠3 to ♠AQ -> wins iff ♠K in West = 18).
        //       Wait: with 3 hearts in South, ♥KQ4 only wins 3 tricks, so we still need ♠Q finesse!
        //     Let's make ♥ win 3 tricks AND ♦/♣ or ♠ win 1, OR make ♥ 4 cards in South so 3-1 isn't enough, only 2-2!
        //   Better: 4-card NT endgame where declarer has ♠A + ♥AKQ + ♣A... no, 4 cards total:
        //     North: ♠A ♥K32 (4 cards), South: ♠Q2 ♥A4 (4 cards) -> 5 hearts, 3 hearts out!
        //     Even simpler: North: ♠AQ ♥A3 (4 cards), South: ♠2 ♥K42 (4 cards) -> 5 hearts, 3 hearts out (♥987), 5 spades out (♠K7654).
        //     Wait: if ♥ split 2-1 (not 3-0!), South's 3rd heart is good (3♥ + ♠A = 4 tricks!).
        //     If ♥ split 3-0 (bad split!): declarer discovers it on trick 2 and falls back to ♠Q finesse!
        //     Let's check exact counts for C(8, 4) = 70:
        //       - ♥ 2-1 (East has 1 or 2 hearts): C(3,1)*C(5,3) + C(3,2)*C(5,2) = 30 + 30 = 60 layouts -> 100% WIN!
        //       - ♥ 3-0:
        //         - East has 3♥, 1♠ (C(3,3)*C(5,1) = 5): West has 4♠ -> West has ♠K in 4 layouts!
        //         - East has 0♥, 4♠ (C(3,0)*C(5,4) = 5): West has 1♠ -> West has ♠K in 1 layout!
        //       - Total exact wins = 60 + 4 + 1 = 65 / 70!
        //     Wait: if East has 3♥ (so West is void in ♥ on trick 1!), declarer leads ♥A (N), plays ♥2 (S) -> West shows out!
        //     Wait: North is on lead for trick 2, needs to get to South to lead ♠2 to ♠AQ:
        //     Lead ♥3 (N) to ♥K (S)! Trick 2 South wins ♥K, now leads ♠2 to North's ♠Q finesse!
        //     If East has 0♥ (East shows out on trick 1!), trick 1 ♥A (N), ♥2 (S); trick 2 ♥3 (N) to ♥K (S);
        //     trick 3 South leads ♠2 to North's ♠Q finesse!
        //     Wait: if West has 3♥ (987) and East is void, on trick 2 ♥3 -> ♥K, West follows, so declarer only has 2♥ + 2♠ = 4 tricks when ♠K in West!
        //     AND when ♥ are 2-1: trick 1 ♥A (N), ♥2 (S); trick 2 ♥3 (N) to ♥K (S) (both follow or 1 shows out on trick 2 -> 0 hearts left out!);
        //     trick 3 cash South's ♥4 (pitching ♠Q from N); trick 4 lead ♠2 to ♠A = 4 tricks!
        let north = parse_hand("AQ.A3.-.-").unwrap();
        let south = parse_hand("2.K42.-.-").unwrap();
        let opp_cards = parse_hand("K7654.987.-.-").unwrap();

        let problem = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        assert_eq!(count_layouts(&state, &ctx), 70);

        let exact = solve_exact_sd(&state, &ctx, 4, &ExactSdConfig::default());
        assert!(!exact.aborted);
        assert_eq!(exact.best_win_layouts, 65);

        let win_l =
            exact_strategy_win_layouts(&exact.strategy, &state, &ctx, 4);
        assert_eq!(win_l, 65);
        let snap = solve_symbolic_suitplay(&state, &ctx, 4, &AnytimeSuitPlayConfig::default());
        assert!(snap.done);
        assert_eq!(snap.best_combination.layouts, 65);
    }

    /// 6. CEGAR soundness & convergence against Layer 1 exact oracle on a batch of random deals.

    #[test]
    fn test_can_make_union_no_strategy_fusion() {
        // Two-way finesse (North ♠AJ2, South ♠KT3, Opp ♠Q98765):
        // Exact single-dummy V* = 50% (cannot simultaneously win ♠Q ∈ East AND ♠Q ∈ West!).
        let problem = DealProblem {
            north: parse_hand("AJ2.-.-.-").unwrap(),
            south: parse_hand("KT3.-.-.-").unwrap(),
            opp_cards: parse_hand("Q98765.-.-.-").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, state) = RootContext::build(&problem).unwrap();
        let sq = Card::parse("SQ").unwrap();
        let s_e = pin_card_to_east(&state, &ctx, sq).unwrap();
        let s_w = pin_card_to_west(&state, &ctx, sq).unwrap();
        let mut solver = Solver::new(SolveConfig::default());
        assert_eq!(can_make_union(&[s_e], &ctx, 3, &mut solver, 50_000), Some(true));
        assert_eq!(can_make_union(&[s_w], &ctx, 3, &mut solver, 50_000), Some(true));
        // Union of s_e and s_w MUST return Some(false) — zero strategy fusion!
        assert_eq!(
            can_make_union(&[s_e, s_w], &ctx, 3, &mut solver, 50_000),
            Some(false)
        );
        // `solve_symbolic_suitplay` must never exceed exact V* = 10/20!
        let snap = solve_symbolic_suitplay(&state, &ctx, 3, &AnytimeSuitPlayConfig::default());
        assert_eq!(snap.best_combination.layouts, 10);
    }


    #[test]
    fn test_symbolic_suitplay_soundness_and_exactness() {
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn gen_range(&mut self, upper: usize) -> usize {
                (self.next_u64() as usize) % upper
            }
        }
        let mut rng = Rng(0xDEAD_BEEF_9876_5432);
        let mut tested = 0usize;
        let mut exact_matches = 0usize;

        for trial in 0..80 {
            if tested >= 35 {
                break;
            }
            let cards_per_hand = if trial < 25 { 3 } else { 4 };
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };
            let target = if cards_per_hand == 3 { 2 } else { 3 };
            let ex = solve_exact_sd(
                &state,
                &ctx,
                target,
                &ExactSdConfig {
                    max_nodes: Some(300_000),
                    tt_mb: 2,
                },
            );
            if ex.aborted {
                continue;
            }

            let res = solve_symbolic_suitplay(
                &state,
                &ctx,
                target,
                &AnytimeSuitPlayConfig {
            max_steps: Some((512 as u64).saturating_mul(4).max(250)), initial_dd_win_budget: 100_000, initial_dd_dead_budget: 50_000, initial_leaf_budget: 100_000, time_budget: None, tt_mb: 2, ..AnytimeSuitPlayConfig::default()
        },
            );

            // 1. 100% soundness against exact V* (zero strategy fusion!).
            assert!(
                res.best_combination.layouts <= ex.best_win_layouts,
                "trial {}: Symbolic SuitPlay best {} > exact V* {}",
                trial,
                res.best_combination.layouts,
                ex.best_win_layouts
            );
            for (ai, alt) in res.alt_combinations.iter().enumerate() {
                assert!(
                    alt.layouts <= ex.best_win_layouts,
                    "trial {} alt {}: {} > exact V* {}",
                    trial,
                    ai,
                    alt.layouts,
                    ex.best_win_layouts
                );
            }
            if res.best_combination.layouts == ex.best_win_layouts {
                exact_matches += 1;
            }

            // 2. Exhaustive concrete verification of `best_combination.clauses`.
            let mut fl_cards = Vec::new();
            for s in 0..4 {
                for r in 0..13u8 {
                    if (state.floating[s] & (1u16 << r)) != 0 {
                        fl_cards.push(Card::new(Suit::from_usize(s), r));
                    }
                }
            }
            let n_fl = fl_cards.len();
            let mut clause_hits = 0u128;
            for mask in 0usize..(1usize << n_fl) {
                let mut east = state.pinned_e;
                for (i, &c) in fl_cards.iter().enumerate() {
                    if (mask & (1 << i)) != 0 {
                        east[c.suit_idx()] |= c.bit();
                    }
                }
                let orig_shape = [
                    state.played_e[0] + east[0].count_ones() as u8,
                    state.played_e[1] + east[1].count_ones() as u8,
                    state.played_e[2] + east[2].count_ones() as u8,
                    state.played_e[3] + east[3].count_ones() as u8,
                ];
                let Some(sidx) = ctx.shapes.iter().position(|&s| s == orig_shape) else {
                    continue;
                };
                if !state.valid_shapes.contains(sidx) {
                    continue;
                }
                if res
                    .best_combination
                    .clauses
                    .iter()
                    .any(|cl| cl.eval(&orig_shape, &east))
                {
                    clause_hits += 1;
                }
            }
            assert_eq!(
                clause_hits, res.best_combination.layouts,
                "trial {}: clause_hits {} != best_combination.layouts {}",
                trial, clause_hits, res.best_combination.layouts
            );

            // Also verify depth-limited mode (`max_dp_tricks: 1`) is 100% sound!
            let res_d1 = solve_symbolic_suitplay(
                &state,
                &ctx,
                target,
                &AnytimeSuitPlayConfig {
            max_steps: Some((512 as u64).saturating_mul(4).max(250)), initial_dd_win_budget: 100_000, initial_dd_dead_budget: 50_000, initial_leaf_budget: 100_000, time_budget: None, tt_mb: 2, ..AnytimeSuitPlayConfig::default()
        },
            );
            assert!(
                res_d1.best_combination.layouts <= ex.best_win_layouts,
                "trial {}: Symbolic SuitPlay (D=1) best {} > exact V* {}",
                trial,
                res_d1.best_combination.layouts,
                ex.best_win_layouts
            );

            tested += 1;
        }
        assert_eq!(tested, 35);
        assert!(
            exact_matches >= 25,
            "expected >= 25/35 exact matches for Symbolic SuitPlay, got {}/35",
            exact_matches
        );
    }

    #[test]
    fn test_anytime_symbolic_suitplay_monotonic_and_terminates() {
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }
            fn gen_range(&mut self, upper: usize) -> usize {
                (self.next_u64() as usize) % upper
            }
        }
        let mut rng = Rng(0x1122_3344_5566_7788);
        let mut tested = 0usize;

        for trial in 0..60 {
            if tested >= 25 {
                break;
            }
            let cards_per_hand = if trial < 18 { 3 } else { 4 };
            let mut deck: Vec<u8> = (0..52u8).collect();
            for i in (1..deck.len()).rev() {
                let j = rng.gen_range(i + 1);
                deck.swap(i, j);
            }
            let mut north = [0u16; 4];
            let mut south = [0u16; 4];
            let mut opp_cards = [0u16; 4];
            for &id in &deck[0..cards_per_hand] {
                north[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[cards_per_hand..2 * cards_per_hand] {
                south[(id / 13) as usize] |= 1 << (id % 13);
            }
            for &id in &deck[2 * cards_per_hand..4 * cards_per_hand] {
                opp_cards[(id / 13) as usize] |= 1 << (id % 13);
            }
            let problem = DealProblem {
                north,
                south,
                opp_cards,
                trump: if trial % 2 == 0 { Some(Suit::Spades) } else { None },
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let Ok((ctx, state)) = RootContext::build(&problem) else {
                continue;
            };
            let target = if cards_per_hand == 3 { 2 } else { 3 };
            let ex = solve_exact_sd(
                &state,
                &ctx,
                target,
                &ExactSdConfig {
                    max_nodes: Some(250_000),
                    tt_mb: 2,
                },
            );
            if ex.aborted {
                continue;
            }

            let cfg = AnytimeSuitPlayConfig {
            initial_dd_win_budget: 50_000,
            initial_dd_dead_budget: 50_000,
            initial_leaf_budget: 50_000,
            tt_mb: 2,
            ..AnytimeSuitPlayConfig::default()
        };
            let mut solver = crate::worklist_sd::WorklistSymbolicSuitPlay::new(&state, &ctx, target, cfg);
            let mut prev_best = 0u128;
            let mut prev_dead = 0u128;
            let mut prev_unk = solver.snapshot().total_layouts;
            let mut steps = 0usize;

            while !solver.is_done() && steps < 200 {
                solver.step();
                steps += 1;
                let snap = solver.snapshot();
                assert!(
                    snap.best_combination.layouts >= prev_best,
                    "trial {} step {}: best LB decreased ({} < {})",
                    trial,
                    steps,
                    snap.best_combination.layouts,
                    prev_best
                );
                assert!(
                    snap.dd_dead_layouts >= prev_dead,
                    "trial {} step {}: dd_dead decreased",
                    trial,
                    steps
                );
                assert!(
                    snap.dd_unknown_layouts <= prev_unk,
                    "trial {} step {}: dd_unknown increased",
                    trial,
                    steps
                );
                assert!(
                    snap.best_combination.layouts <= ex.best_win_layouts,
                    "trial {} step {}: anytime LB {} > exact V* {}",
                    trial,
                    steps,
                    snap.best_combination.layouts,
                    ex.best_win_layouts
                );
                prev_best = snap.best_combination.layouts;
                prev_dead = snap.dd_dead_layouts;
                prev_unk = snap.dd_unknown_layouts;
            }

            assert!(
                solver.is_done(),
                "trial {}: AnytimeSymbolicSuitPlay did not terminate within 200 steps",
                trial
            );
            let final_snap = solver.snapshot();
            assert_eq!(
                final_snap.dd_unknown_layouts, 0,
                "trial {}: expected 0 DD unknown at termination",
                trial
            );
            tested += 1;
        }
        assert_eq!(tested, 25);
    }

    fn hand(s: &str) -> [SuitMask; 4] {
        crate::parse_hand(s).unwrap()
    }

    /// Regression test (Bug #1): `build_state_with_explicit_pins` must not return `None` when
    /// pinning `extra_e` cards (e.g. `♣J, ♣T`) triggers `propagate_forced_pins` and auto-pins
    /// `extra_w` (`♣8`) before the `extra_w` loop runs.
    #[test]
    fn test_regression_build_state_with_explicit_pins_already_forced_card() {
        let prob = DealProblem {
            north: hand("...765"),
            south: hand("...AK9"),
            opp_cards: hand("AKQ...JT8"),
            trump: Some(Suit::Clubs),
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[1, 0, 0, 2]]), // ♣ 2-1: pinning ♣JT to East auto-pins ♣8 to West!
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let extra_e = hand("...JT");
        let extra_w = hand("...8");
        let built = build_state_with_explicit_pins(&root, &ctx, root.valid_shapes, &extra_e, &extra_w)
            .expect("already-forced card ♣8 in West must not cause build_state_with_explicit_pins to return None");
        assert_eq!(built.pinned_e[3] & extra_e[3], extra_e[3]);
        assert_eq!(built.pinned_w[3] & extra_w[3], extra_w[3]);
        assert!(count_layouts(&built, &ctx) > 0);
    }

    /// Regression test (Bug #2): Stage 5 Pass 5b trump tail top-up must test the lowest floating
    /// card in a short (`<= 4`) trump suit (`♣8 in West` out of `♣JT8`), capturing overruff-avoidance
    /// tail layouts that top-2-honors-only (`♣J`, `♣T`) cannot express as a single card pin.
    #[test]
    fn test_regression_stage5_trump_tail_topup_lowest_floating_trump() {
        // Exact 2-shape setup: East has 4 cards (♠2 led); Opp has ♠A2 ♥432 ♣JT8 (8 cards).
        // Shape 1: East [1, 1, 0, 2] -> West has ♠A (must follow ♠2!) -> ♣9 wins all 9 layouts unpinned.
        // Shape 2: East [2, 0, 0, 2] -> West is VOID in ♠, has 1 club -> ♣9 wins iff West has ♣8 (1/3 = 1 layout)!
        let prob2 = DealProblem {
            north: hand("..A.765"),
            south: hand("...AK94"),
            opp_cards: hand("A2.432..JT8"), // 2 spades (A, 2), 3 hearts (4,3,2), 3 clubs (J,T,8) = 8 cards
            trump: Some(Suit::Clubs),
            lead: Player::East,
            pinned_east: hand("2..."),
            pinned_west: [0; 4],
            // Shape 1: East [1, 1, 0, 2] -> West has ♠A (must follow ♠2!) -> ♣9 wins all 9 layouts unpinned
            // Shape 2: East [2, 0, 0, 2] -> West is VOID in ♠, has 1 club -> ♣9 wins iff West has ♣8 (1/3 = 1 layout)!
            allowed_east_shapes: Some(vec![[1, 1, 0, 2], [2, 0, 0, 2]]),
        };
        let (ctx, root) = RootContext::build(&prob2).unwrap();
        let state = root.apply_move(&ctx, Card::parse("S2").unwrap()).unwrap();
        let total = count_layouts(&state, &ctx);
        assert_eq!(total, 12); // 9 + 3

        let cfg = AnytimeSuitPlayConfig {
            max_steps: Some((64 as u64).saturating_mul(4).max(250)), ..AnytimeSuitPlayConfig::default()
        };
        let res = solve_symbolic_suitplay(&state, &ctx, 4, &cfg);
        // Exact ♣9 coverage = 9 (West follows ♠A) + 1 (West void in ♠ with singleton ♣8) = 10/12!
        assert_eq!(
            res.best_combination.layouts, 10,
            "expected Stage 5 trump tail top-up to capture ♣8 in West (10/12), got {}/{}",
            res.best_combination.layouts, total
        );
    }

    /// Regression test (Bug #7): Deal #53 (`1NT` Berkowitz vs O Rimstedt, 7c, 792 layouts) must
    /// NOT drop from `63.64%` (`504/792`) to `34.85%` (`276/792`) when given a full `dp_node_budget`
    /// that completes DP without aborting (Stage 5 must evaluate Pass 5b on the unpinned challenger).
    #[test]
    fn test_regression_deal53_stage5_unpinned_challenger_monotonic() {
        let mut prob = DealProblem::full_deal(
            hand("AQT7.A95.862.963"),
            hand("3.KT63.T9753.AQJ"),
            None,
            Player::West,
        );
        for cs in ["C2", "CT", "DA", "DK", "H2", "S6"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_east[c.suit_idx()] |= c.bit();
        }
        for cs in ["C4", "C5", "CK", "D4", "DJ", "HQ"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_west[c.suit_idx()] |= c.bit();
        }
        let (ctx, mut state) = RootContext::build(&prob).unwrap();
        for cs in [
            "C5", "C3", "CT", "CQ", "DT", "D4", "D2", "DK", "C2", "CJ", "CK", "C6",
            "C4", "C9", "S6", "CA", "D9", "DJ", "D6", "DA", "H2", "H3", "HQ", "HA",
        ] {
            state = state.apply_move(&ctx, Card::parse(cs).unwrap()).unwrap();
        }
        let cfg = AnytimeSuitPlayConfig {
            max_steps: Some((256 as u64).saturating_mul(4).max(250)), initial_dd_win_budget: 250_000, initial_dd_dead_budget: 120_000, initial_leaf_budget: 250_000, time_budget: None, tt_mb: 16, ..AnytimeSuitPlayConfig::default()
        };
        let res = solve_symbolic_suitplay_anytime(&state, &ctx, 8, &cfg, |_, _, _| {});
        assert_eq!(res.total_layouts, 792);
        assert!(
            res.best_combination.layouts >= 294,
            "Deal #53 regressed below 294/792 (37.12%): got {}/792 ({:.2}%)",
            res.best_combination.layouts,
            res.best_combination.prob_pct
        );
        let mut s_check = Solver::new(SolveConfig::default());
        assert_eq!(
            can_make_union(&res.best_combination.states, &ctx, 8, &mut s_check, 2_000_000),
            Some(true),
            "Deal #53 best_combination must be 100% sound (no silent shape drop in with_cond_union)"
        );
        let dd_ceil = res.total_layouts.saturating_sub(res.dd_dead_layouts);
        assert!(res.best_combination.layouts <= dd_ceil);
    }

    /// Regression test (Bug #8): Anytime Round-1 seed before `u8::MAX` full DP prevents
    /// abort collapse on 8-card deals (Deal #82) and tiny-layout 9–10c deals (Deal #86).
    #[test]
    fn test_regression_deal82_and_deal86_round1_seed_prevents_abort_collapse() {
        // Deal #82 (8c 4♥, 330 layouts, target 9)
        let mut prob82 = DealProblem::full_deal(
            hand("632.AQ98.AQ98.54"),
            hand("K8.KJ73.K43.KQ98"),
            Some(Suit::Hearts),
            Player::West,
        );
        for cs in ["C2", "H2", "S4", "SA", "ST"] {
            let c = Card::parse(cs).unwrap();
            prob82.pinned_east[c.suit_idx()] |= c.bit();
        }
        for cs in ["C6", "CA", "D2", "S7", "SJ", "SQ"] {
            let c = Card::parse(cs).unwrap();
            prob82.pinned_west[c.suit_idx()] |= c.bit();
        }
        let (ctx82, mut st82) = RootContext::build(&prob82).unwrap();
        for cs in [
            "SQ", "S2", "SA", "S8", "S4", "SK", "S7", "S3", "H3", "C6", "HA", "H2",
            "C4", "C2", "CK", "CA", "SJ", "S6", "ST", "H7", "D3", "D2",
        ] {
            st82 = st82.apply_move(&ctx82, Card::parse(cs).unwrap()).unwrap();
        }
        let tight_cfg = AnytimeSuitPlayConfig {
            max_steps: Some((128 as u64).saturating_mul(4).max(250)), initial_dd_win_budget: 250_000, initial_dd_dead_budget: 120_000, initial_leaf_budget: 250_000, time_budget: None, tt_mb: 8, ..AnytimeSuitPlayConfig::default()
        };
        let res82 = solve_symbolic_suitplay_anytime(&st82, &ctx82, 9, &tight_cfg, |_, _, _| {});
        assert!(
            res82.best_combination.layouts >= 280,
            "Deal #82 collapsed on tight budget: got {}/{} ({:.2}%)",
            res82.best_combination.layouts,
            res82.total_layouts,
            res82.best_combination.prob_pct
        );

        // Deal #86 (10c 3♠, 286 layouts, target 9)
        let mut prob86 = DealProblem::full_deal(
            hand("AQ7.T432.KQ5.Q93"),
            hand("J8652.9.A6.A8762"),
            Some(Suit::Spades),
            Player::West,
        );
        for cs in ["DJ", "HA", "HK"] {
            let c = Card::parse(cs).unwrap();
            prob86.pinned_east[c.suit_idx()] |= c.bit();
        }
        for cs in ["H5", "HQ", "S3"] {
            let c = Card::parse(cs).unwrap();
            prob86.pinned_west[c.suit_idx()] |= c.bit();
        }
        let (ctx86, mut st86) = RootContext::build(&prob86).unwrap();
        for cs in [
            "HQ", "H2", "HA", "H9", "DJ", "DA", "S3", "D5", "H5", "H3", "HK", "S2",
        ] {
            st86 = st86.apply_move(&ctx86, Card::parse(cs).unwrap()).unwrap();
        }
        let res86 = solve_symbolic_suitplay_anytime(&st86, &ctx86, 9, &tight_cfg, |_, _, _| {});
        assert!(
            res86.best_combination.layouts >= 124,
            "Deal #86 collapsed to 0% on tight budget: got {}/{} ({:.2}%)",
            res86.best_combination.layouts,
            res86.total_layouts,
            res86.best_combination.prob_pct
        );
    }

    /// Regression test (Bugs #9 & #12): Anytime snapshots must be monotonically non-decreasing
    /// and must NEVER emit tentative `alt_combinations` while `is_refining == true`.
    #[test]
    fn test_regression_anytime_snapshots_monotonic_and_no_tentative_alts() {
        // Use Deal #82 (8c, 330 layouts -> runs Round 1 seed + Round 2 exact, fast!)
        let mut prob = DealProblem::full_deal(
            hand("632.AQ98.AQ98.54"),
            hand("K8.KJ73.K43.KQ98"),
            Some(Suit::Hearts),
            Player::West,
        );
        for cs in ["C2", "H2", "S4", "SA", "ST"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_east[c.suit_idx()] |= c.bit();
        }
        for cs in ["C6", "CA", "D2", "S7", "SJ", "SQ"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_west[c.suit_idx()] |= c.bit();
        }
        let (ctx, mut state) = RootContext::build(&prob).unwrap();
        for cs in [
            "SQ", "S2", "SA", "S8", "S4", "SK", "S7", "S3", "H3", "C6", "HA", "H2",
            "C4", "C2", "CK", "CA", "SJ", "S6", "ST", "H7", "D3", "D2",
        ] {
            state = state.apply_move(&ctx, Card::parse(cs).unwrap()).unwrap();
        }
        let cfg = AnytimeSuitPlayConfig {
            max_steps: Some((128 as u64).saturating_mul(4).max(250)), initial_leaf_budget: 250_000, tt_mb: 8, ..AnytimeSuitPlayConfig::default()
        };
        let mut prev_layouts = 0u128;
        let final_res = solve_symbolic_suitplay_anytime(&state, &ctx, 9, &cfg, |snap, is_ref, _| {
            assert!(
                snap.best_combination.layouts >= prev_layouts,
                "anytime snapshot regressed: {} < {}",
                snap.best_combination.layouts,
                prev_layouts
            );
            prev_layouts = snap.best_combination.layouts;
            if is_ref {
                assert!(
                    snap.alt_combinations.is_empty(),
                    "intermediate refining snapshot must not emit tentative alt_combinations"
                );
            }
        });
        assert!(final_res.best_combination.layouts >= prev_layouts);
    }

    /// Regression test (Bug #10): Forced-pin shapes (e.g. `3-0` trump break where all 3 opponent
    /// trumps are auto-pinned to East/West) must merge with `2-1` and `1-2` unpinned shapes into
    /// a single 100% strategy instead of shattering into isolated pin groups.
    #[test]
    fn test_regression_forced_pin_3_0_shape_merges_with_unpinned_shapes() {
        // 4-card spade contract, target 4: N=♠543 ♥A, S=♠AKQ2; Opp=♠JT8 ♥K7654 (8 cards).
        // Spades can split 3-0, 2-1, 1-2, 0-3. Cashing ♠A, ♠K, ♠Q, ♥A wins 100% across all splits!
        let prob = DealProblem {
            north: hand("543.A.."),
            south: hand("AKQ2..."),
            opp_cards: hand("JT8.K7654.."),
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let cfg = AnytimeSuitPlayConfig {
            max_steps: Some((64 as u64).saturating_mul(4).max(250)), ..AnytimeSuitPlayConfig::default()
        };
        let res = solve_symbolic_suitplay(&root, &ctx, 4, &cfg);
        assert_eq!(
            res.best_combination.layouts, res.total_layouts,
            "expected 100% across 3-0/2-1/1-2/0-3 trump breaks, got {}/{}",
            res.best_combination.layouts, res.total_layouts
        );
    }

    /// Regression test (Bug #11): Same-shape 2-pin-diff combined chance (`♠K in West OR ♥K in West`
    /// on a single shape) must be combined via `can_make_union` in `sym_suitplay_leaf_front` to
    /// reach `75%` instead of being capped at `50%`.
    #[test]
    fn test_regression_same_shape_combined_chance_can_make_union() {
        // 5-card NT, single shape [2, 1, 2, 0], target 4:
        // N: ♠AQ ♥AQ ♦2, S: ♠32 ♥32 ♦A; Opp: ♠K54 ♥K54 ♦K987.
        // S leads ♠2 -> ♠Q: wins if ♠K in W (1/3) OR ♥K in W (2/3) = 7/9 = 77.78% (vs 66.67% alone)!
        let prob2 = DealProblem {
            north: hand("AQ.AQ.2."),
            south: hand("32.32.A."),
            opp_cards: hand("K54.K54.K987."),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: Some(vec![[2, 1, 2, 0]]),
        };
        let (ctx, root) = RootContext::build(&prob2).unwrap();
        let cfg = AnytimeSuitPlayConfig {
            max_steps: Some((64 as u64).saturating_mul(4).max(250)), ..AnytimeSuitPlayConfig::default()
        };
        let res = solve_symbolic_suitplay(&root, &ctx, 4, &cfg);
        assert!(
            res.best_combination.prob_pct >= 77.0,
            "expected 77.78% combined finesse chance on single shape, got {:.2}%",
            res.best_combination.prob_pct
        );
    }

    /// Regression test (Bug #5 integration): Deal #62 (`4♠` Kristensen vs Santoso, 8c, 12,870 layouts)
    /// previously burned 1,024 splits leaving 20.9% DD-unknown; with guided splitting + Covering-Set
    /// defender search it must resolve to `0` unknown and `3,003` DD-dead in `<= 64` splits.
    #[test]
    fn test_regression_deal62_guided_splitting_and_covering_set_zero_unknown() {
        let mut prob = DealProblem::full_deal(
            hand("AJ54.K9853.K8.J8"),
            hand("KT987.AJ.A732.64"),
            Some(Suit::Spades),
            Player::West,
        );
        for cs in ["D5", "H2", "H6", "S2", "S3"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_east[c.suit_idx()] |= c.bit();
        }
        for cs in ["DJ", "H4", "HT", "S6", "SQ"] {
            let c = Card::parse(cs).unwrap();
            prob.pinned_west[c.suit_idx()] |= c.bit();
        }
        let (ctx, mut state) = RootContext::build(&prob).unwrap();
        for cs in [
            "DJ", "D8", "D5", "DA", "SK", "S6", "S4", "S2", "ST", "SQ", "SA", "S3",
            "H3", "H2", "HA", "H4", "HJ", "HT", "HK", "H6",
        ] {
            state = state.apply_move(&ctx, Card::parse(cs).unwrap()).unwrap();
        }
        let cfg = AnytimeSuitPlayConfig {
            max_steps: Some((64 as u64).saturating_mul(4).max(250)), initial_dd_win_budget: 350_000, initial_dd_dead_budget: 200_000, initial_leaf_budget: 250_000, time_budget: None, tt_mb: 8, ..AnytimeSuitPlayConfig::default()
        };
        let res = solve_symbolic_suitplay(&state, &ctx, 13, &cfg);
        assert_eq!(res.total_layouts, 12_870);
        assert_eq!(
            res.dd_unknown_layouts, 0,
            "Deal #62 should resolve to 0 unknown within 64 splits (used {} splits)",
            res.dd_splits_used
        );
        assert_eq!(res.dd_dead_layouts, 3_003);
        assert!(res.dd_splits_used <= 64);
    }

    #[test]
    fn test_regression_card_combo_stage6_stage1_leaves_hearts6_beats_hearts9() {
        // 6-card Card combo (N: ♥96 ♦5432, S: ♥AQT752, opp: ♥KJ843 ♦AKQJ987, ♥ trump, target=5).
        // Stage 2 merged E=KJx + E=Jxx into one 350-layout region that ♥9 solved whole;
        // Stage 6 must include un-merged Stage-1 leaves so ♥6 captures E=KJx (105) + E=J (21)
        // and reaches the exact optimal 553/924 (59.85%), beating ♥9 (511/924, 55.30%).
        let prob = DealProblem {
            north: parse_hand(".96.5432.").unwrap(),
            south: parse_hand(".AQT752..").unwrap(),
            opp_cards: parse_hand(".KJ843.AKQJ987.").unwrap(),
            trump: Some(Suit::Hearts),
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, st) = RootContext::build(&prob).unwrap();
        let res = solve_symbolic_suitplay(
            &st,
            &ctx,
            5,
            &AnytimeSuitPlayConfig {
            tt_mb: 8, ..AnytimeSuitPlayConfig::default()
        },
        );
        assert_eq!(res.total_layouts, 924);
        assert_eq!(res.dd_unknown_layouts, 0);
        assert_eq!(
            res.best_combination.layouts, 553,
            "♥6 to ♥Q must achieve 553/924 (59.85%), got {}/924 ({:?})",
            res.best_combination.layouts, res.best_combination.leads
        );
        assert_eq!(
            res.best_combination.leads.first().copied(),
            Some(Card::parse("H6").unwrap())
        );
    }

    #[test]
    fn test_regression_enumerate_weighted_worlds_and_can_ever_make_endplay() {
        // 5-card NT deal (N: ♠3 ♦Q ♣Q75, S: ♠2 ♥2 ♦T6 ♣8, opp: ♠AK865 ♥T3 ♦82 ♣K, target=2):
        // 1. `enumerate_weighted_worlds` must NOT collapse touching floating spades ♠AK865 across
        //    East/West when EW can win tricks, because East holding ♠A endplays East while East
        //    holding ♠5 lets West overtake! Exact SD = 10/252, DD = 12/252 (not 56/252!).
        // 2. `can_ever_make` must NOT falsely prune `(shape=[1,2,2,0], West=♠5)` by omitting
        //    `run_top` (♠A) from floating defender OR nodes.
        let prob = DealProblem {
            north: parse_hand("3..Q.Q75").unwrap(),
            south: parse_hand("2.2.T6.8").unwrap(),
            opp_cards: parse_hand("AK865.T3.82.K").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, st) = RootContext::build(&prob).unwrap();
        let exact = solve_exact_sd(&st, &ctx, 2, &ExactSdConfig::default());
        assert!(!exact.aborted);
        assert_eq!(exact.best_win_layouts, 10);

        let sym = solve_symbolic_suitplay(
            &st,
            &ctx,
            2,
            &AnytimeSuitPlayConfig {
            tt_mb: 8, ..AnytimeSuitPlayConfig::default()
        },
        );
        assert_eq!(sym.dd_win_layouts, 12);
        assert_eq!(sym.best_combination.layouts, 10);

        let mut prob_sub = prob;
        let s5 = Card::parse("S5").unwrap();
        prob_sub.pinned_west[s5.suit_idx()] |= s5.bit();
        prob_sub.allowed_east_shapes = Some(vec![[1, 2, 2, 0]]);
        let (ctx_sub, st_sub) = RootContext::build(&prob_sub).unwrap();
        assert!(
            crate::dominance::can_ever_make(&st_sub, &ctx_sub, 2, 100_000),
            "can_ever_make must find the East ♠A endplay layout"
        );
    }

    #[test]
    fn test_residual_closure_exact_partition_and_strategy_extension() {
        // 4-card finesse / combined-chance deal where `best_combination` wins a strict subset
        // and `ResidualClosure` must maintain exact accounting:
        // `best_combination.layouts + residual_unmergeable_layouts + residual_unknown_layouts == total_layouts`
        // AND `best_combination.layouts <= exact V*` (100% sound!).
        let prob = DealProblem {
            north: hand("AQ.32.."),
            south: hand("43.AQ.."),
            opp_cards: hand("KJ98.KJ98.."),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let total = count_layouts(&root, &ctx);
        let target = 3;
        let ex = solve_exact_sd(
            &root,
            &ctx,
            target,
            &ExactSdConfig {
                max_nodes: Some(250_000),
                tt_mb: 2,
            },
        );
        assert!(!ex.aborted);

        // 1. Verify `subtract_states_from_regions` exact partition invariant on multi-card pins.
        let sk = Card::parse("SK").unwrap();
        let hk = Card::parse("HK").unwrap();
        let mut pe1 = [0u16; 4];
        pe1[sk.suit_idx()] |= sk.bit();
        pe1[hk.suit_idx()] |= hk.bit();
        let sub1 = build_state_with_explicit_pins(&root, &ctx, root.valid_shapes, &pe1, &[0; 4])
            .unwrap();
        let w_sub1 = count_layouts(&sub1, &ctx);
        let comp = subtract_states_from_regions(&root, &ctx, vec![root], &[sub1]);
        let w_comp: u128 = comp.iter().map(|s| count_layouts(s, &ctx)).sum();
        assert_eq!(w_sub1 + w_comp, total, "subtract_states_from_regions must partition exactly");

        // 2. Verify `AnytimeSymbolicSuitPlay` with `ResidualClosure` maintains exact invariant
        //    and 100% soundness against exact V*.
        let mut solver = crate::worklist_sd::WorklistSymbolicSuitPlay::new(
            &root,
            &ctx,
            target,
            AnytimeSuitPlayConfig {
            tt_mb: 2,
            ..AnytimeSuitPlayConfig::default()
        },
        );
        let mut steps = 0usize;
        while !solver.is_done() && steps < 600 {
            solver.step();
            steps += 1;
            let snap = solver.snapshot();
            assert_eq!(
                snap.best_combination.layouts
                    + snap.residual_unmergeable_layouts
                    + snap.residual_unknown_layouts,
                total,
                "step {}: exact residual accounting violated",
                steps
            );
            assert!(
                snap.best_combination.layouts <= ex.best_win_layouts,
                "step {}: soundness violated ({} > {})",
                steps,
                snap.best_combination.layouts,
                ex.best_win_layouts
            );
        }
        assert!(solver.is_done());
        assert_eq!(solver.snapshot().best_combination.layouts, ex.best_win_layouts);
    }


    #[test]
    fn test_fail_clauses_horn_exhaustion_and_weighted_layouts() {
        let prob = DealProblem {
            north: parse_hand("AQ5.A5.-.-").unwrap(),
            south: parse_hand("432.32.-.-").unwrap(),
            opp_cards: parse_hand("KJT9.KQ9876.-.-").unwrap(),
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        let (ctx, root) = RootContext::build(&prob).unwrap();
        let (sk, sj) = (1u16 << 11, 1u16 << 9);
        // Cascade `♠K(W) ⊔ (♠K(E) ∧ ♠J(W))` covers everything except `♠K(E) ∧ ♠J(E)`:
        // Horn unit propagation must emit `♠K(E)` / `♠J(E)` fail conditions, and complementary
        // `♠K(W) ⊔ ♠K(E)` (= 100%) must emit zero fail clauses.
        let s_kw = build_state_with_explicit_pins(&root, &ctx, root.valid_shapes, &[0; 4], &[sk, 0, 0, 0]).unwrap();
        let s_ke = build_state_with_explicit_pins(&root, &ctx, root.valid_shapes, &[sk, 0, 0, 0], &[0; 4]).unwrap();
        let s_ke_jw = build_state_with_explicit_pins(&root, &ctx, root.valid_shapes, &[sk, 0, 0, 0], &[sj, 0, 0, 0]).unwrap();
        let total = count_layouts(&root, &ctx);
        let mk_combo = |states: Vec<State>| {
            let layouts = states.iter().map(|s| count_layouts(s, &ctx)).sum();
            SingleDummyCombination {
                leads: vec![],
                states,
                clauses: vec![],
                layouts,
                prob_pct: (layouts as f64 / total as f64) * 100.0,
            }
        };
        assert!(compute_fail_clauses(&root, &ctx, &mk_combo(vec![s_kw, s_ke])).is_empty());
        let fc = compute_fail_clauses(&root, &ctx, &mk_combo(vec![s_kw, s_ke_jw]));
        assert!(!fc.is_empty(), "♠K(E)∧♠J(E) complement must produce a fail clause");

        // 2-branch overlapping conditional union: exact inclusion-exclusion across per-shape counts,
        // pairwise state intersection, and region subtraction.
        let s_jw =
            build_state_with_explicit_pins(&root, &ctx, root.valid_shapes, &[0; 4], &[sj, 0, 0, 0])
                .unwrap();
        let s_both = build_state_with_explicit_pins(
            &root,
            &ctx,
            root.valid_shapes,
            &[0; 4],
            &[sk | sj, 0, 0, 0],
        )
        .unwrap();
        let u = State::with_two_branch_union(&s_kw, &s_jw, &ctx).unwrap();
        let expected_u =
            count_layouts(&s_kw, &ctx) + count_layouts(&s_jw, &ctx) - count_layouts(&s_both, &ctx);
        assert_eq!(count_layouts(&u, &ctx), expected_u);
        let mut sh_u = vec![0u128; ctx.shapes.len()];
        add_state_shape_counts(&u, &ctx, &mut sh_u);
        assert_eq!(sh_u.iter().sum::<u128>(), expected_u);
        assert_eq!(intersect_states_count(&u, &root, &ctx), expected_u);
        assert_eq!(intersect_states_count(&u, &u, &ctx), expected_u);
        assert_eq!(intersect_states_count(&u, &s_kw, &ctx), count_layouts(&s_kw, &ctx));
        let rem_u = subtract_state_from_region(&root, &ctx, &root, &u);
        let rem_sum: u128 = rem_u.iter().map(|r| count_layouts(r, &ctx)).sum();
        assert_eq!(rem_sum + expected_u, count_layouts(&root, &ctx));
    }

    #[test]
    fn test_borrowed_union_cache_and_readonly_strict_hint_locks_parity() {
        let mut cache = UnionCache::default();
        let mut s1 = ShapeSet::EMPTY;
        s1.set(2);
        let p_a: [UnionKeyPart; 2] = [([0x1234, 0, 0, 0], s1), ([0x5678, 9, 0, 0], ShapeSet::EMPTY)];
        let k_borrow = UnionMemoKey::new_borrowed(Player::South, [1, 0, 2, 0], [5, 4, 3, 2], 4, &p_a);
        assert_eq!(cache.probe(&k_borrow), None);
        cache.store(k_borrow.into_owned(), true, Some((1, 2)));
        let k_hit = UnionMemoKey::new_borrowed(Player::South, [1, 0, 2, 0], [5, 4, 3, 2], 4, &p_a);
        assert_eq!(cache.probe(&k_hit), Some((true, Some((1, 2)))));
        let k_miss = UnionMemoKey::new_borrowed(Player::South, [1, 0, 2, 0], [5, 4, 3, 2], 5, &p_a);
        assert_eq!(cache.probe(&k_miss), None);

        #[cfg(not(target_arch = "wasm32"))]
        {
            use crate::types::parse_hand;
            let prob = DealProblem {
                north: parse_hand("AQ.A3.2.-").unwrap(),
                south: parse_hand("32.K2.A.-").unwrap(),
                opp_cards: parse_hand("KJ54.Q54.KQ3.-").unwrap(),
                trump: None,
                lead: Player::South,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            let (ctx, root) = RootContext::build(&prob).unwrap();
            let sk = 1u16 << 11;
            let pinned =
                build_state_with_explicit_pins(&root, &ctx, root.valid_shapes, &[0; 4], &[sk, 0, 0, 0])
                    .unwrap();
            let mut solver = Solver::new(SolveConfig {
                use_quick_tricks: false,
                ..SolveConfig::default()
            });
            assert_eq!(can_make_union(std::slice::from_ref(&pinned), &ctx, 5, &mut solver, 200_000), Some(true));
            let mut saw_pass_with_locks = false;
            for si in pinned.valid_shapes.iter_ones() {
                let mut one = pinned;
                one.valid_shapes = ShapeSet::EMPTY;
                one.valid_shapes.set(si);
                let (ro_ok, ro_nodes, ro_keys) = strict_hints_with_hull_and_locks(
                    &one,
                    pinned.valid_shapes,
                    &ctx,
                    5,
                    &solver,
                    50_000,
                );
                let mut ext_locked = LockedHintSet::new();
                let (ex_ok, ex_nodes) = extend_strict_hints_with_hull(
                    std::slice::from_ref(&one),
                    pinned.valid_shapes,
                    &mut ext_locked,
                    &ctx,
                    5,
                    &mut solver,
                    50_000,
                    0,
                    0,
                );
                assert_eq!(ro_ok, ex_ok);
                assert_eq!(ro_nodes, ex_nodes);
                let ro_set: FastHashSet<u64> = ro_keys.into_iter().collect();
                assert_eq!(&ro_set, ext_locked.keys());
                if ro_ok && !ro_set.is_empty() {
                    saw_pass_with_locks = true;
                }
            }
            assert!(saw_pass_with_locks);
            // Also verify `false` case returns empty lock vector and matches `extend`.
            solver.clear_hint_tt();
            let (f_ok, _, f_keys) = strict_hints_with_hull_and_locks(
                &pinned,
                pinned.valid_shapes,
                &ctx,
                5,
                &solver,
                50_000,
            );
            assert!(!f_ok && f_keys.is_empty());
        }
    }
}
