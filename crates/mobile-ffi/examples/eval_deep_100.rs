use serde::Serialize;
use serde_json::Value;
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use sure_tricks_engine::{
    parse_hand, solve_symbolic_suitplay_anytime, Card, DealProblem, Player, RootContext, Suit,
    SymbolicSuitPlayConfig,
};

fn parse_suit(s: &str) -> Option<Suit> {
    match s {
        "S" => Some(Suit::Spades),
        "H" => Some(Suit::Hearts),
        "D" => Some(Suit::Diamonds),
        "C" => Some(Suit::Clubs),
        _ => None,
    }
}

fn parse_player(s: &str) -> Player {
    match s {
        "N" => Player::North,
        "E" => Player::East,
        "S" => Player::South,
        _ => Player::West,
    }
}

fn fmt_card(c: Card) -> String {
    let s = match c.suit() {
        Suit::Spades => "♠",
        Suit::Hearts => "♥",
        Suit::Diamonds => "♦",
        Suit::Clubs => "♣",
    };
    const RANKS: [char; 13] = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A'];
    format!("{}{}", s, RANKS[c.rank() as usize])
}

fn canonicalize_first(state: &sure_tricks_engine::State, card: Card) -> Card {
    if !state.current_player().is_declarer_side() {
        return card;
    }
    let p_idx = if state.current_player() == Player::North { 0 } else { 1 };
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

#[derive(Serialize)]
struct EvalRow {
    index: usize,
    id: String,
    title: String,
    contract: String,
    target: u8,
    cards_left: u8,
    total_layouts: String,
    base_ms: u64,
    deep_ms: u64,
    base_splits: u32,
    deep_splits: u32,
    base_dd_unk_pct: f64,
    deep_dd_unk_pct: f64,
    base_best_move: String,
    deep_best_move: String,
    base_best_pct: f64,
    deep_best_pct: f64,
    delta_best_pct: f64,
    best_move_changed: bool,
    base_alts: Vec<(String, f64)>,
    deep_alts: Vec<(String, f64)>,
    alt_set_changed: bool,
    soundness_err: Option<String>,
}

fn extract_alts(
    state: &sure_tricks_engine::State,
    best_first: Option<Card>,
    alts: &[sure_tricks_engine::SingleDummyCombination],
) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    if let Some(bf) = best_first {
        seen.insert(bf);
    }
    for a in alts {
        if let Some(&raw) = a.leads.first() {
            let c = canonicalize_first(state, raw);
            if seen.insert(c) && a.prob_pct >= 5.0 && out.len() < 3 {
                out.push((fmt_card(c), (a.prob_pct * 100.0).round() / 100.0));
            }
        }
    }
    out
}

fn main() {
    let raw = std::fs::read_to_string("web/src/data/showcaseDeals.json").unwrap();
    let deals: Vec<Value> = serde_json::from_str(&raw).unwrap();
    let n = deals.len();
    let threads = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(4);
    println!("Evaluating all {} showcase deals (Baseline WASM vs Deep Search) across {} cores...", n, threads);

    let only_idx: Option<usize> = std::env::var("EVAL_ONLY").ok().and_then(|s| s.parse().ok());
    let next_idx = AtomicUsize::new(0);
    let done_cnt = AtomicUsize::new(0);
    let results: Mutex<Vec<EvalRow>> = Mutex::new(Vec::with_capacity(n));
    let global_start = Instant::now();

    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= n {
                    break;
                }
                if let Some(target_idx1) = only_idx {
                    if idx + 1 != target_idx1 {
                        continue;
                    }
                }
                let d = &deals[idx];
                let id = d["id"].as_str().unwrap_or("?").to_string();
                let title = d["title"].as_str().unwrap_or("?").to_string();
                let contract = d["contract"].as_str().unwrap_or("?").to_string();
                let target = d["target"].as_u64().unwrap() as u8;

                let north = parse_hand(d["north"].as_str().unwrap()).unwrap();
                let south = parse_hand(d["south"].as_str().unwrap()).unwrap();
                let trump = parse_suit(d["trump"].as_str().unwrap());
                let lead = parse_player(d["lead"].as_str().unwrap());

                let mut prob = DealProblem::full_deal(north, south, trump, lead);
                if let Some(arr) = d["pinnedEast"].as_array() {
                    for v in arr {
                        let c = Card::parse(v.as_str().unwrap()).unwrap();
                        prob.pinned_east[c.suit().index()] |= 1u16 << c.rank();
                    }
                }
                if let Some(arr) = d["pinnedWest"].as_array() {
                    for v in arr {
                        let c = Card::parse(v.as_str().unwrap()).unwrap();
                        prob.pinned_west[c.suit().index()] |= 1u16 << c.rank();
                    }
                }
                if let Some(arr) = d["allowedEastShapes"].as_array() {
                    let shapes: Vec<[u8; 4]> = arr
                        .iter()
                        .map(|sh| {
                            let a = sh.as_array().unwrap();
                            [
                                a[0].as_u64().unwrap() as u8,
                                a[1].as_u64().unwrap() as u8,
                                a[2].as_u64().unwrap() as u8,
                                a[3].as_u64().unwrap() as u8,
                            ]
                        })
                        .collect();
                    prob.allowed_east_shapes = Some(shapes);
                }

                let (ctx, mut state) = RootContext::build(&prob).unwrap();
                if let Some(arr) = d["playedCards"].as_array() {
                    for v in arr {
                        let c = Card::parse(v.as_str().unwrap()).unwrap();
                        state = state.apply_move(&ctx, c).unwrap();
                    }
                }
                let cards_left = ctx.cards_per_hand.saturating_sub(state.tricks_played);

                // 1. Baseline (live WASM config)
                let base_cfg = SymbolicSuitPlayConfig {
                    root_sure_tricks_budget: Some(if cards_left >= 9 { 600_000 } else { 400_000 }),
                    max_splits: if cards_left >= 10 { 192 } else { 256 },
                    dd_win_node_budget: 600_000,
                    dd_dead_node_budget: 250_000,
                    dd_time_budget: Some(Duration::from_secs(15)),
                    flatten_time_budget: Some(Duration::from_secs(8)),
                    max_regions: None,
                    dp_leaf_node_budget: 250_000,
                    dp_node_budget: 6_000_000,
                    dp_time_budget: Some(Duration::from_secs(20)),
                    max_front_size: 24,
                    max_dp_tricks: if cards_left <= 8 { u8::MAX } else { 0 },
                    tt_mb: 16,
                };
                let t0 = Instant::now();
                let base_res = solve_symbolic_suitplay_anytime(&state, &ctx, target, &base_cfg, |_, _, _| {});
                let base_ms = t0.elapsed().as_millis() as u64;

                // 2. Deep search (4x-10x more splits, 4x DD & leaf budgets, monotonic anytime + deep 1-trick pass)
                let deep_cfg = SymbolicSuitPlayConfig {
                    root_sure_tricks_budget: Some(1_500_000),
                    max_splits: 1024,
                    dd_win_node_budget: 1_000_000,
                    dd_dead_node_budget: 500_000,
                    dd_time_budget: Some(Duration::from_secs(25)),
                    flatten_time_budget: Some(Duration::from_secs(12)),
                    max_regions: None,
                    dp_leaf_node_budget: 1_000_000,
                    dp_node_budget: 40_000_000,
                    dp_time_budget: Some(Duration::from_secs(30)),
                    max_front_size: 24,
                    max_dp_tricks: if cards_left <= 8 { u8::MAX } else { 1 },
                    tt_mb: 32,
                };
                let t1 = Instant::now();
                let deep_res = solve_symbolic_suitplay_anytime(&state, &ctx, target, &deep_cfg, |_, _, _| {});
                let deep_ms = t1.elapsed().as_millis() as u64;

                let total = base_res.total_layouts.max(1) as f64;
                let base_dd_unk_pct = ((base_res.dd_unknown_layouts as f64 / total) * 10000.0).round() / 100.0;
                let deep_dd_unk_pct = ((deep_res.dd_unknown_layouts as f64 / total) * 10000.0).round() / 100.0;
                let base_best_pct = (base_res.best_combination.prob_pct * 100.0).round() / 100.0;
                let deep_best_pct = (deep_res.best_combination.prob_pct * 100.0).round() / 100.0;

                let base_bf = base_res.best_combination.leads.first().map(|&c| canonicalize_first(&state, c));
                let deep_bf = deep_res.best_combination.leads.first().map(|&c| canonicalize_first(&state, c));
                let base_best_move = base_bf.map(fmt_card).unwrap_or_default();
                let deep_best_move = deep_bf.map(fmt_card).unwrap_or_default();
                let best_move_changed = base_bf != deep_bf && !base_best_move.is_empty() && !deep_best_move.is_empty();

                let base_alts = extract_alts(&state, base_bf, &base_res.alt_combinations);
                let deep_alts = extract_alts(&state, deep_bf, &deep_res.alt_combinations);
                let base_alt_moves: HashSet<&str> = base_alts.iter().map(|(m, _)| m.as_str()).collect();
                let deep_alt_moves: HashSet<&str> = deep_alts.iter().map(|(m, _)| m.as_str()).collect();
                let alt_set_changed = base_alt_moves != deep_alt_moves;

                let deep_dd_ceil = deep_res.total_layouts.saturating_sub(deep_res.dd_dead_layouts);
                let soundness_err = if deep_dd_ceil < deep_res.best_combination.layouts {
                    Some(format!("SD {} > DD ceil {}", deep_res.best_combination.layouts, deep_dd_ceil))
                } else {
                    None
                };

                let row = EvalRow {
                    index: idx + 1,
                    id: id.clone(),
                    title,
                    contract,
                    target,
                    cards_left,
                    total_layouts: base_res.total_layouts.to_string(),
                    base_ms,
                    deep_ms,
                    base_splits: base_res.dd_splits_used,
                    deep_splits: deep_res.dd_splits_used,
                    base_dd_unk_pct,
                    deep_dd_unk_pct,
                    base_best_move,
                    deep_best_move,
                    base_best_pct,
                    deep_best_pct,
                    delta_best_pct: ((deep_best_pct - base_best_pct) * 100.0).round() / 100.0,
                    best_move_changed,
                    base_alts,
                    deep_alts,
                    alt_set_changed,
                    soundness_err,
                };
                results.lock().unwrap().push(row);

                let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if done % 10 == 0 || done == n {
                    println!("  [{:3}/{}] elapsed={:.1}s", done, n, global_start.elapsed().as_secs_f64());
                }
            });
        }
    });

    let mut rows = results.into_inner().unwrap();
    rows.sort_by_key(|r| r.index);

    std::fs::write("data/deep_eval_100.json", serde_json::to_string_pretty(&rows).unwrap()).unwrap();

    let improved: Vec<&EvalRow> = rows.iter().filter(|r| r.delta_best_pct >= 0.5).collect();
    let regressed: Vec<&EvalRow> = rows.iter().filter(|r| r.delta_best_pct <= -0.5).collect();
    let move_changed: Vec<&EvalRow> = rows.iter().filter(|r| r.best_move_changed).collect();
    let alt_changed: Vec<&EvalRow> = rows.iter().filter(|r| r.alt_set_changed).collect();
    let unk_reduced: Vec<&EvalRow> = rows.iter().filter(|r| r.base_dd_unk_pct - r.deep_dd_unk_pct >= 2.0).collect();
    let errors: Vec<&EvalRow> = rows.iter().filter(|r| r.soundness_err.is_some()).collect();

    println!("\n=== DEEP EVALUATION SUMMARY (100 DEALS in {:.1}s) ===", global_start.elapsed().as_secs_f64());
    println!("Best % improved (>= +0.5%): {} deals", improved.len());
    println!("Best % lower    (<= -0.5%): {} deals", regressed.len());
    println!("Best move changed:          {} deals", move_changed.len());
    println!("Alt line set changed:       {} deals", alt_changed.len());
    println!("DD unknown reduced (>= 2%): {} deals", unk_reduced.len());
    println!("Soundness violations:       {} deals", errors.len());

    println!("\n--- DEALS WITH SIGNIFICANT CHANGE (|Δbest| >= 1.0% OR best move changed) ---");
    for r in &rows {
        if r.delta_best_pct.abs() >= 1.0 || r.best_move_changed {
            let short_title: String = r.title.chars().take(48).collect();
            println!(
                "#{:3} ({:2}c) {:4} | base={:2} {:5.1}% (unk {:4.1}%, {:3}sp, {:5}ms) -> deep={:2} {:5.1}% (unk {:4.1}%, {:4}sp, {:5}ms) | Δ={:+5.1}% | {}",
                r.index, r.cards_left, r.contract,
                r.base_best_move, r.base_best_pct, r.base_dd_unk_pct, r.base_splits, r.base_ms,
                r.deep_best_move, r.deep_best_pct, r.deep_dd_unk_pct, r.deep_splits, r.deep_ms,
                r.delta_best_pct,
                short_title
            );
        }
    }
}
