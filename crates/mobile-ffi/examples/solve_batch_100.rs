use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use sure_tricks_engine::{
    compute_fail_clauses, count_layouts, parse_hand, solve_symbolic_suitplay_anytime,
    types::ShapeSet, Card, DealProblem, Player, RootContext, SingleDummyCombination, SolveConfig,
    Solver, State, Suit, SymbolicSuitPlayConfig,
};

const FULL_SUIT_MASK: u16 = 0x1FFF;
const RANK_CHARS: [char; 13] = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A'];

const DEFAULT_INPUT_FILES: &[&str] = &[
    "data/divergence_candidates.json",
    "data/mined_usbc_nabc.json",
    "data/mined_world_recent.json",
    "data/mined_euro_recent.json",
    "data/mined_classic_extra.json",
];

const OUTPUT_PATH: &str = "/Users/elkhrt/dev/sure-tricks/data/batch_100_solved.json";

#[derive(Deserialize, Serialize, Clone, Default)]
#[serde(rename_all = "camelCase")]
struct Auction {
    #[serde(default)]
    dealer: String,
    #[serde(default)]
    bids: Vec<String>,
}

#[derive(Deserialize, Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct DivCandidate {
    #[serde(default)]
    id: String,
    #[serde(default)]
    event: String,
    #[serde(default)]
    folder: String,
    #[serde(default)]
    board_no: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    url: String,
    #[serde(default)]
    contract: String,
    target: u8,
    trump: String,
    #[serde(default)]
    is_doubled: bool,
    lead: String,
    north: String,
    south: String,
    #[serde(default)]
    pinned_east: Vec<String>,
    #[serde(default)]
    pinned_west: Vec<String>,
    #[serde(default)]
    played_cards: Vec<String>,
    #[serde(default)]
    div_idx: usize,
    #[serde(default)]
    trick_no: usize,
    #[serde(default)]
    cards_left: usize,
    #[serde(default)]
    div_seat: String,
    #[serde(default)]
    auction: Auction,
    #[serde(default)]
    other_auction: Auction,
    #[serde(default)]
    auction_similarity: String,
    #[serde(default)]
    players: HashMap<String, String>,
    #[serde(default)]
    other_players: HashMap<String, String>,
    #[serde(default)]
    winner_name: String,
    #[serde(default)]
    winner_partner: String,
    #[serde(default)]
    winner_card: String,
    #[serde(default)]
    winner_card_pretty: String,
    #[serde(default)]
    winner_result: u8,
    #[serde(default)]
    loser_name: String,
    #[serde(default)]
    loser_partner: String,
    #[serde(default)]
    loser_card: String,
    #[serde(default)]
    loser_card_pretty: String,
    #[serde(default)]
    loser_result: u8,
    #[serde(default)]
    pair_score: i32,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct SolvedLine {
    prob_pct: f64,
    layouts: String,
    first_move: Option<String>,
    leads: Vec<String>,
    clauses: Vec<String>,
    fail_clauses: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gains_over_best_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gives_up_vs_best_pct: Option<f64>,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct SolvedBatchDeal {
    candidate: DivCandidate,
    sure_tricks: u8,
    winner_sure: Option<u8>,
    loser_sure: Option<u8>,
    winner_t: Option<f64>,
    loser_t: Option<f64>,
    winner_t1: Option<f64>,
    loser_t1: Option<f64>,
    both_table_pareto: bool,
    category: String,
    quality_score: i64,
    total_layouts: String,
    dd_win_pct: f64,
    dd_dead_pct: f64,
    dd_unknown_pct: f64,
    is_sure_tricks: bool,
    elapsed_ms: u64,
    best_line: SolvedLine,
    alt_lines: Vec<SolvedLine>,
    error: Option<String>,
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn format_card_code(card: Card) -> String {
    let suit_ch = match card.suit() {
        Suit::Spades => 'S',
        Suit::Hearts => 'H',
        Suit::Diamonds => 'D',
        Suit::Clubs => 'C',
    };
    let rank_ch = RANK_CHARS[card.rank() as usize];
    let mut s = String::with_capacity(2);
    s.push(suit_ch);
    s.push(rank_ch);
    s
}

fn format_card_pretty(c: Card) -> String {
    let s = match c.suit() {
        Suit::Spades => "♠",
        Suit::Hearts => "♥",
        Suit::Diamonds => "♦",
        Suit::Clubs => "♣",
    };
    format!("{}{}", s, RANK_CHARS[c.rank() as usize])
}

fn parse_trump(s: &str) -> Option<Suit> {
    match s.trim().to_ascii_uppercase().as_str() {
        "S" | "♠" => Some(Suit::Spades),
        "H" | "♥" => Some(Suit::Hearts),
        "D" | "♦" => Some(Suit::Diamonds),
        "C" | "♣" => Some(Suit::Clubs),
        _ => None,
    }
}

fn parse_player(s: &str) -> Player {
    match s.trim().to_ascii_uppercase().as_str() {
        "N" | "NORTH" => Player::North,
        "E" | "EAST" => Player::East,
        "S" | "SOUTH" => Player::South,
        _ => Player::West,
    }
}

/// Canonicalize a declarer-side opening card to the highest touching equivalent card
/// in the active hand (matches `crates/wasm/src/lib.rs`).
fn canonicalize_first(state: &State, card: Card) -> Card {
    if !state.current_player().is_declarer_side() {
        return card;
    }
    let p_idx = if state.current_player() == Player::North {
        0
    } else {
        1
    };
    let s_idx = card.suit().index();
    let hand_mask = state.ns_cards[p_idx][s_idx];
    if (hand_mask & (1u16 << card.rank())) == 0 {
        return card;
    }
    let other_mask = state.ns_cards[1 - p_idx][s_idx]
        | state.pinned_e[s_idx]
        | state.pinned_w[s_idx]
        | state.floating[s_idx];
    let mut top = card.rank();
    for r in (card.rank() + 1)..13 {
        let bit = 1u16 << r;
        if (other_mask & bit) != 0 {
            break;
        }
        if (hand_mask & bit) != 0 {
            top = r;
        }
    }
    Card::new(card.suit(), top)
}

/// Format declarer-side cards into natural bracketed bridge notation matching `crates/wasm/src/lib.rs`:
/// one entry per trick (just the lead / significant play), with partner's same-trick card in brackets
/// ONLY when interesting (honor discard, ruff, or overtaking/winning with an honor).
fn format_significant_leads(state: &State, ctx: &RootContext, raw_leads: &[Card]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = *state;
    let mut idx = 0usize;
    let mut cur_trick_id = cur.tricks_played;
    let mut cur_trick_first: Option<Card> = None;
    let mut def_moves = Vec::with_capacity(16);

    for _step in 0..16 {
        if idx >= raw_leads.len() || out.len() >= 3 {
            break;
        }
        if cur.current_player().is_declarer_side() {
            let raw_c = raw_leads[idx];
            let mv = if idx == 0 {
                canonicalize_first(state, raw_c)
            } else {
                raw_c
            };
            let led_suit = cur.led_suit().unwrap_or(mv.suit());
            if cur.tricks_played != cur_trick_id || cur_trick_first.is_none() {
                cur_trick_id = cur.tricks_played;
                cur_trick_first = Some(mv);
                out.push(format_card_pretty(mv));
            } else if let Some(first_c) = cur_trick_first {
                let is_discard = mv.suit() != led_suit && Some(mv.suit()) != ctx.trump;
                let is_ruff = mv.suit() != led_suit && Some(mv.suit()) == ctx.trump;
                let is_overtake =
                    mv.suit() == first_c.suit() && mv.rank() > first_c.rank() && mv.rank() >= 8;
                if let Some(last) = out.last_mut() {
                    if is_discard && mv.rank() >= 8 {
                        *last = format!("{} (discarding {})", last, format_card_pretty(mv));
                    } else if is_ruff {
                        *last = format!("{} (ruffing {})", last, format_card_pretty(mv));
                    } else if is_overtake {
                        *last = format!("{} ({})", last, format_card_pretty(mv));
                    }
                }
            }
            idx += 1;
            let Some(next) = cur.apply_move(ctx, raw_c) else {
                break;
            };
            cur = next;
        } else {
            def_moves.clear();
            cur.legal_moves_equiv(ctx, &mut def_moves);
            let chosen = def_moves.iter().copied().min_by_key(|c| {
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
    if out.is_empty() && !raw_leads.is_empty() {
        out.push(format_card_pretty(canonicalize_first(state, raw_leads[0])));
    }
    out
}

fn compute_shape_wins(
    combo: &SingleDummyCombination,
    ctx: &RootContext,
    shape_totals: &BTreeMap<String, f64>,
) -> BTreeMap<String, f64> {
    let mut shape_wins: BTreeMap<String, f64> = BTreeMap::new();
    for st in &combo.states {
        for s_idx in st.valid_shapes.iter_ones() {
            let mut one = *st;
            one.valid_shapes = ShapeSet::EMPTY;
            one.valid_shapes.set(s_idx);
            let w = count_layouts(&one, ctx) as f64;
            if w > 0.0 {
                let sh = ctx.shapes[s_idx];
                let k = format!("{}-{}-{}-{}", sh[0], sh[1], sh[2], sh[3]);
                let cap = shape_totals.get(&k).copied().unwrap_or(w);
                let entry = shape_wins.entry(k).or_insert(0.0);
                *entry = (*entry + w).min(cap);
            }
        }
    }
    shape_wins
}

fn build_primary_cfg(cards_left: u8) -> SymbolicSuitPlayConfig {
    let is_large = cards_left >= 9;
    SymbolicSuitPlayConfig {
        root_sure_tricks_budget: Some(if is_large { 500_000 } else { 400_000 }),
        max_splits: if cards_left >= 10 {
            96
        } else if is_large {
            192
        } else {
            256
        },
        dd_win_node_budget: if is_large { 180_000 } else { 250_000 },
        dd_dead_node_budget: if is_large { 100_000 } else { 120_000 },
        dd_time_budget: Some(Duration::from_millis(if is_large { 4000 } else { 5000 })),
        flatten_time_budget: Some(Duration::from_millis(800)),
        max_regions: None,
        dp_leaf_node_budget: if is_large { 180_000 } else { 250_000 },
        dp_node_budget: if is_large { 2_500_000 } else { 5_000_000 },
        dp_time_budget: Some(Duration::from_millis(if is_large { 4000 } else { 5000 })),
        max_front_size: if is_large { 16 } else { 24 },
        max_dp_tricks: if cards_left <= 8 { u8::MAX } else { 0 },
        tt_mb: 16,
    }
}

fn build_sub_eval_cfg(cards_left: u8) -> SymbolicSuitPlayConfig {
    let is_large = cards_left >= 9;
    SymbolicSuitPlayConfig {
        root_sure_tricks_budget: Some(300_000),
        max_splits: if cards_left >= 10 {
            64
        } else if is_large {
            128
        } else {
            192
        },
        dd_win_node_budget: 140_000,
        dd_dead_node_budget: 80_000,
        dd_time_budget: Some(Duration::from_millis(2500)),
        flatten_time_budget: Some(Duration::from_millis(500)),
        max_regions: None,
        dp_leaf_node_budget: 140_000,
        dp_node_budget: 1_500_000,
        dp_time_budget: Some(Duration::from_millis(2500)),
        max_front_size: 12,
        max_dp_tricks: if cards_left <= 8 { u8::MAX } else { 0 },
        tt_mb: 8,
    }
}

fn solve_one(cand: &DivCandidate) -> SolvedBatchDeal {
    let t0 = Instant::now();
    let empty_line = SolvedLine {
        prob_pct: 0.0,
        layouts: "0".to_string(),
        first_move: None,
        leads: vec![],
        clauses: vec![],
        fail_clauses: vec![],
        gains_over_best_pct: None,
        gives_up_vs_best_pct: None,
    };
    let make_err = |msg: String| SolvedBatchDeal {
        candidate: cand.clone(),
        sure_tricks: 0,
        winner_sure: None,
        loser_sure: None,
        winner_t: None,
        loser_t: None,
        winner_t1: None,
        loser_t1: None,
        both_table_pareto: false,
        category: "error".to_string(),
        quality_score: -10_000,
        total_layouts: "0".to_string(),
        dd_win_pct: 0.0,
        dd_dead_pct: 0.0,
        dd_unknown_pct: 100.0,
        is_sure_tricks: false,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        best_line: empty_line.clone(),
        alt_lines: vec![],
        error: Some(msg),
    };

    let north = match parse_hand(&cand.north) {
        Ok(h) => h,
        Err(e) => return make_err(format!("invalid north: {}", e)),
    };
    let south = match parse_hand(&cand.south) {
        Ok(h) => h,
        Err(e) => return make_err(format!("invalid south: {}", e)),
    };
    let mut opp = [0u16; 4];
    for i in 0..4 {
        opp[i] = FULL_SUIT_MASK & !(north[i] | south[i]);
    }
    let mut pe = [0u16; 4];
    let mut pw = [0u16; 4];
    for cs in &cand.pinned_east {
        if let Some(c) = Card::parse(cs) {
            pe[c.suit_idx()] |= c.bit();
        }
    }
    for cs in &cand.pinned_west {
        if let Some(c) = Card::parse(cs) {
            pw[c.suit_idx()] |= c.bit();
        }
    }

    let prob = DealProblem {
        north,
        south,
        opp_cards: opp,
        trump: parse_trump(&cand.trump),
        lead: parse_player(&cand.lead),
        pinned_east: pe,
        pinned_west: pw,
        allowed_east_shapes: None,
    };
    let (ctx, mut state) = match RootContext::build(&prob) {
        Ok(pair) => pair,
        Err(e) => return make_err(e),
    };
    for cs in &cand.played_cards {
        let Some(c) = Card::parse(cs) else {
            return make_err(format!("bad card {}", cs));
        };
        let Some(next) = state.apply_move(&ctx, c) else {
            return make_err(format!("illegal card {}", cs));
        };
        state = next;
    }

    let cards_left = ctx.cards_per_hand.saturating_sub(state.tricks_played);
    if cards_left > 11 {
        return make_err(format!(
            "skip {} cards left (>11 too large for fast live WASM)",
            cards_left
        ));
    }

    let is_large = cards_left >= 9;
    let mut solver = Solver::new(SolveConfig {
        tt_mb: 8,
        max_nodes: Some(if is_large { 500_000 } else { 900_000 }),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let root_res = solver.solve(&state, &ctx);
    let sure_tricks = root_res.sure_tricks;

    let mut winner_sure = None;
    let mut loser_sure = None;
    let winner_card_parsed = Card::parse(&cand.winner_card);
    let loser_card_parsed = Card::parse(&cand.loser_card);

    if !root_res.aborted {
        if let Some(wc) = winner_card_parsed {
            if let Some(next) = state.apply_move(&ctx, wc) {
                solver.clear_move_ordering();
                solver.reset_search_limits(Some(300_000));
                let r = solver.solve(&next, &ctx);
                if !r.aborted {
                    winner_sure = Some(r.sure_tricks);
                }
            }
        }
        if let Some(lc) = loser_card_parsed {
            if let Some(next) = state.apply_move(&ctx, lc) {
                solver.clear_move_ordering();
                solver.reset_search_limits(Some(300_000));
                let r = solver.solve(&next, &ctx);
                if !r.aborted {
                    loser_sure = Some(r.sure_tricks);
                }
            }
        }
    }

    let cfg = build_primary_cfg(cards_left);
    let res = solve_symbolic_suitplay_anytime(&state, &ctx, cand.target, &cfg, |_, _, _| {});
    let total = res.total_layouts.max(1) as f64;
    let dd_dead_pct = round2((res.dd_dead_layouts as f64 / total) * 100.0);
    let dd_unknown_pct = round2((res.dd_unknown_layouts as f64 / total) * 100.0);
    let dd_ceiling = res.total_layouts.saturating_sub(res.dd_dead_layouts);
    let dd_win_pct = round2((dd_ceiling as f64 / total) * 100.0);

    if dd_ceiling < res.best_combination.layouts {
        return make_err(format!(
            "soundness violation: SD {} > DD ceiling {} out of {}",
            res.best_combination.layouts, dd_ceiling, res.total_layouts
        ));
    }

    let shape_totals: BTreeMap<String, f64> = {
        let mut map = BTreeMap::new();
        for s_idx in state.valid_shapes.iter_ones() {
            let mut one = state;
            one.valid_shapes = ShapeSet::EMPTY;
            one.valid_shapes.set(s_idx);
            let w = count_layouts(&one, &ctx) as f64;
            if w > 0.0 {
                let sh = ctx.shapes[s_idx];
                map.insert(format!("{}-{}-{}-{}", sh[0], sh[1], sh[2], sh[3]), w);
            }
        }
        map
    };

    let to_line = |c: &SingleDummyCombination| -> (SolvedLine, BTreeMap<String, f64>) {
        let mut clauses: Vec<String> = c.clauses.iter().map(|cl| cl.format(&ctx)).collect();
        if clauses.is_empty() && c.prob_pct >= 99.9999 {
            clauses.push("All valid opponent layouts (100% Sure Tricks)".to_string());
        }
        let fail_clauses: Vec<String> = if c.prob_pct < 99.99 && c.layouts > 0 {
            compute_fail_clauses(&state, &ctx, c)
                .iter()
                .map(|cl| cl.format(&ctx))
                .collect()
        } else {
            vec![]
        };
        let first_card = c.leads.first().map(|&card| canonicalize_first(&state, card));
        let leads = format_significant_leads(&state, &ctx, &c.leads);
        let sw = compute_shape_wins(c, &ctx, &shape_totals);
        (
            SolvedLine {
                prob_pct: round2(c.prob_pct),
                layouts: c.layouts.to_string(),
                first_move: first_card.map(format_card_code),
                leads,
                clauses,
                fail_clauses,
                gains_over_best_pct: None,
                gives_up_vs_best_pct: None,
            },
            sw,
        )
    };

    let (best_line, best_shape_wins) = to_line(&res.best_combination);

    // Filter altLines to distinct canonical opening moves with probPct >= 5.0
    // and distinct from bestLine's opening move.
    let mut seen_openings: HashSet<String> = HashSet::new();
    if let Some(ref fm) = best_line.first_move {
        seen_openings.insert(fm.clone());
    }
    let mut alt_lines: Vec<SolvedLine> = Vec::new();
    for c in &res.alt_combinations {
        let (mut ln, sw) = to_line(c);
        if ln.prob_pct < 5.0 {
            continue;
        }
        let Some(ref fm) = ln.first_move else {
            continue;
        };
        if !seen_openings.insert(fm.clone()) {
            continue;
        }
        let mut gains_w = 0.0f64;
        let mut gives_up_w = 0.0f64;
        for k in shape_totals.keys() {
            let bw = best_shape_wins.get(k).copied().unwrap_or(0.0);
            let aw = sw.get(k).copied().unwrap_or(0.0);
            if aw > bw {
                gains_w += aw - bw;
            } else if bw > aw {
                gives_up_w += bw - aw;
            }
        }
        ln.gains_over_best_pct = Some(((gains_w / total) * 1000.0).round() / 10.0);
        ln.gives_up_vs_best_pct = Some(((gives_up_w / total) * 1000.0).round() / 10.0);
        alt_lines.push(ln);
        if alt_lines.len() >= 3 {
            break;
        }
    }

    let winner_canon = winner_card_parsed.map(|c| format_card_code(canonicalize_first(&state, c)));
    let loser_canon = loser_card_parsed.map(|c| format_card_code(canonicalize_first(&state, c)));

    // Check if both table plays are distinct Pareto-optimal opening moves.
    let pareto_openings: HashSet<&str> = best_line
        .first_move
        .as_deref()
        .into_iter()
        .chain(alt_lines.iter().filter_map(|l| l.first_move.as_deref()))
        .collect();
    let both_table_pareto = !alt_lines.is_empty()
        && match (winner_canon.as_deref(), loser_canon.as_deref()) {
            (Some(w), Some(l)) => w != l && pareto_openings.contains(w) && pareto_openings.contains(l),
            _ => false,
        };

    // Map known line probabilities by canonical opening move.
    let mut known_probs: HashMap<&str, f64> = HashMap::new();
    if let Some(ref fm) = best_line.first_move {
        known_probs.insert(fm.as_str(), best_line.prob_pct);
    }
    for ln in &alt_lines {
        if let Some(ref fm) = ln.first_move {
            known_probs.entry(fm.as_str()).or_insert(ln.prob_pct);
        }
    }

    let mut winner_t: Option<f64> = winner_canon
        .as_deref()
        .and_then(|w| known_probs.get(w).copied());
    let mut loser_t: Option<f64> = loser_canon
        .as_deref()
        .and_then(|l| known_probs.get(l).copied());
    let mut winner_t1: Option<f64> = None;
    let mut loser_t1: Option<f64> = None;

    // For single-line / strictly-suboptimal deals (altLines empty AND winnerCard != loserCard),
    // evaluate target (if not already known) and target + 1 on winnerCard & loserCard when legal
    // and on declarer's turn.
    if alt_lines.is_empty()
        && state.current_player().is_declarer_side()
        && !cand.winner_card.is_empty()
        && !cand.loser_card.is_empty()
        && cand.winner_card != cand.loser_card
    {
        let sub_cfg = build_sub_eval_cfg(cards_left);
        let can_try_t1 = cand.target + 1 <= ctx.cards_per_hand
            && state.tricks_ns + state.remaining_tricks() >= cand.target + 1;

        if let Some(wc) = winner_card_parsed {
            if let Some(next_w) = state.apply_move(&ctx, wc) {
                if winner_t.is_none() {
                    let r = solve_symbolic_suitplay_anytime(
                        &next_w,
                        &ctx,
                        cand.target,
                        &sub_cfg,
                        |_, _, _| {},
                    );
                    winner_t = Some(round2(r.best_combination.prob_pct));
                }
                if can_try_t1 {
                    let r1 = solve_symbolic_suitplay_anytime(
                        &next_w,
                        &ctx,
                        cand.target + 1,
                        &sub_cfg,
                        |_, _, _| {},
                    );
                    winner_t1 = Some(round2(r1.best_combination.prob_pct));
                }
            }
        }
        if let Some(lc) = loser_card_parsed {
            if let Some(next_l) = state.apply_move(&ctx, lc) {
                if loser_t.is_none() {
                    let r = solve_symbolic_suitplay_anytime(
                        &next_l,
                        &ctx,
                        cand.target,
                        &sub_cfg,
                        |_, _, _| {},
                    );
                    loser_t = Some(round2(r.best_combination.prob_pct));
                }
                if can_try_t1 {
                    let r1 = solve_symbolic_suitplay_anytime(
                        &next_l,
                        &ctx,
                        cand.target + 1,
                        &sub_cfg,
                        |_, _, _| {},
                    );
                    loser_t1 = Some(round2(r1.best_combination.prob_pct));
                }
            }
        }
    }

    let is_sure_tricks = best_line.prob_pct >= 99.99;
    let is_clean = best_line.prob_pct > 0.0 && dd_unknown_pct < 25.0;

    // Classify & compute quality score for ranking.
    let swing_t = match (winner_t, loser_t) {
        (Some(w), Some(l)) => (w - l).abs(),
        _ => 0.0,
    };
    let swing_t1 = match (winner_t1, loser_t1) {
        (Some(w), Some(l)) => (w - l).abs(),
        _ => 0.0,
    };
    let sure_miss = is_sure_tricks
        && (matches!((winner_sure, loser_sure), (Some(w), Some(l)) if w > l)
            || matches!((winner_t, loser_t), (Some(w), Some(l)) if w >= 99.99 && l < 95.0));

    let (category, quality_score): (&str, i64) = if !is_clean {
        ("noisy", -1000 + cand.pair_score as i64)
    } else if both_table_pareto {
        let alt_bonus = (alt_lines.len() as i64) * 500;
        let closeness = (100.0 - (best_line.prob_pct - alt_lines[0].prob_pct).abs()).max(0.0) as i64 * 10;
        let unk_pen = (dd_unknown_pct * 20.0) as i64;
        (
            "pareto_both_table",
            100_000 + alt_bonus + closeness - unk_pen + cand.pair_score as i64,
        )
    } else if !alt_lines.is_empty() {
        let alt_bonus = (alt_lines.len() as i64) * 400;
        let closeness = (100.0 - (best_line.prob_pct - alt_lines[0].prob_pct).abs()).max(0.0) as i64 * 8;
        let unk_pen = (dd_unknown_pct * 20.0) as i64;
        (
            "pareto_multi",
            70_000 + alt_bonus + closeness - unk_pen + cand.pair_score as i64,
        )
    } else if sure_miss {
        let swing_pts = (swing_t * 100.0) as i64;
        (
            "sure_tricks_miss",
            50_000 + swing_pts + cand.pair_score as i64,
        )
    } else if swing_t >= 5.0 {
        let swing_pts = (swing_t * 100.0) as i64;
        let unk_pen = (dd_unknown_pct * 15.0) as i64;
        (
            "strict_swing",
            30_000 + swing_pts - unk_pen + cand.pair_score as i64,
        )
    } else if swing_t1 >= 10.0 {
        let swing_pts = (swing_t1 * 50.0) as i64;
        (
            "overtrick_tradeoff",
            15_000 + swing_pts + cand.pair_score as i64,
        )
    } else {
        ("other", cand.pair_score as i64)
    };

    SolvedBatchDeal {
        candidate: cand.clone(),
        sure_tricks,
        winner_sure,
        loser_sure,
        winner_t,
        loser_t,
        winner_t1,
        loser_t1,
        both_table_pareto,
        category: category.to_string(),
        quality_score,
        total_layouts: res.total_layouts.to_string(),
        dd_win_pct,
        dd_dead_pct,
        dd_unknown_pct,
        is_sure_tricks,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        best_line,
        alt_lines,
        error: None,
    }
}

fn resolve_input_path(arg: &str) -> Option<PathBuf> {
    let p = PathBuf::from(arg);
    if p.exists() {
        return Some(p);
    }
    let repo_p = Path::new("/Users/elkhrt/dev/sure-tricks").join(arg);
    if repo_p.exists() {
        return Some(repo_p);
    }
    None
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let input_paths: Vec<PathBuf> = if args.is_empty() {
        DEFAULT_INPUT_FILES
            .iter()
            .filter_map(|p| resolve_input_path(p))
            .collect()
    } else {
        args.iter()
            .filter_map(|p| {
                let resolved = resolve_input_path(p);
                if resolved.is_none() {
                    eprintln!("Warning: input file not found, skipping: {}", p);
                }
                resolved
            })
            .collect()
    };

    if input_paths.is_empty() {
        eprintln!("No candidate JSON files found. Pass paths as CLI arguments or populate data/*.json.");
        std::process::exit(1);
    }

    let mut raw_candidates: Vec<DivCandidate> = Vec::new();
    for path in &input_paths {
        let content = fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {}", path.display(), e));
        let mut parsed: Vec<DivCandidate> = serde_json::from_str(&content)
            .unwrap_or_else(|e| panic!("failed to parse {}: {}", path.display(), e));
        println!("Loaded {:4} candidates from {}", parsed.len(), path.display());
        raw_candidates.append(&mut parsed);
    }

    // Deduplicate by (north, south, trump, lead, playedCards).
    let mut seen: HashSet<(String, String, String, String, Vec<String>)> = HashSet::new();
    let mut cands: Vec<DivCandidate> = Vec::with_capacity(raw_candidates.len());
    for c in raw_candidates {
        let key = (
            c.north.clone(),
            c.south.clone(),
            c.trump.clone(),
            c.lead.clone(),
            c.played_cards.clone(),
        );
        if seen.insert(key) {
            cands.push(c);
        }
    }

    let total_cands = cands.len();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    println!(
        "Deduplicated to {} unique candidates. Solving across {} CPU threads...",
        total_cands, n_threads
    );

    let t_all = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let done_count = AtomicUsize::new(0);
    let results: Mutex<Vec<SolvedBatchDeal>> = Mutex::new(Vec::with_capacity(total_cands));

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| loop {
                let i = next_idx.fetch_add(1, Ordering::Relaxed);
                if i >= total_cands {
                    break;
                }
                let solved = solve_one(&cands[i]);
                let finished = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                if finished % 20 == 0 || finished == total_cands {
                    eprintln!(
                        "  [{:4}/{}] elapsed={:.1}s | last={} ({}ms, {})",
                        finished,
                        total_cands,
                        t_all.elapsed().as_secs_f64(),
                        solved.candidate.id,
                        solved.elapsed_ms,
                        solved.category
                    );
                }
                let mut guard = results.lock().unwrap();
                guard.push(solved);
            });
        }
    });

    let mut out = results.into_inner().unwrap();
    out.sort_by(|a, b| {
        b.quality_score
            .cmp(&a.quality_score)
            .then_with(|| b.candidate.pair_score.cmp(&a.candidate.pair_score))
            .then_with(|| a.candidate.id.cmp(&b.candidate.id))
    });

    let n_both = out.iter().filter(|r| r.category == "pareto_both_table").count();
    let n_multi = out.iter().filter(|r| r.category == "pareto_multi").count();
    let n_sure = out.iter().filter(|r| r.category == "sure_tricks_miss").count();
    let n_swing = out.iter().filter(|r| r.category == "strict_swing").count();
    let n_ot = out.iter().filter(|r| r.category == "overtrick_tradeoff").count();
    let n_err = out.iter().filter(|r| r.error.is_some()).count();

    println!(
        "\nFinished {} deals in {:.1}s | pareto_both_table={} pareto_multi={} sure_miss={} strict_swing={} overtrick={} errors={}",
        out.len(),
        t_all.elapsed().as_secs_f64(),
        n_both,
        n_multi,
        n_sure,
        n_swing,
        n_ot,
        n_err
    );

    for (i, r) in out.iter().take(25).enumerate() {
        let c = &r.candidate;
        println!(
            "  {:2}. [{:17}] {} Bd {} {:4} T{} ({}c, {}ms) | best={} {:.1}% (DD {:.1}%, unk {:.1}%) alts={} | W:{}({:?}/{:?}) vs L:{}({:?}/{:?})",
            i + 1,
            r.category,
            c.event,
            c.board_no,
            c.contract,
            c.trick_no,
            c.cards_left,
            r.elapsed_ms,
            r.best_line.leads.join(", "),
            r.best_line.prob_pct,
            r.dd_win_pct,
            r.dd_unknown_pct,
            r.alt_lines.len(),
            c.winner_card_pretty,
            r.winner_t,
            r.winner_t1,
            c.loser_card_pretty,
            r.loser_t,
            r.loser_t1,
        );
    }

    fs::write(OUTPUT_PATH, serde_json::to_string_pretty(&out).unwrap())
        .unwrap_or_else(|e| panic!("failed to write {}: {}", OUTPUT_PATH, e));
    println!("Wrote {} solved deals to {}", out.len(), OUTPUT_PATH);
}
