use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use sure_tricks_engine::{
    compute_fail_clauses, parse_hand, solve_symbolic_suitplay, Card, DealProblem, Player,
    RootContext, SolveConfig, Solver, Suit, SymbolicSuitPlayConfig,
};

const FULL_SUIT_MASK: u16 = 0x1FFF;

#[derive(Deserialize, Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct Auction {
    dealer: String,
    bids: Vec<String>,
}

#[derive(Deserialize, Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct DivCandidate {
    id: String,
    event: String,
    folder: String,
    board_no: String,
    path: String,
    url: String,
    contract: String,
    target: u8,
    trump: String,
    is_doubled: bool,
    lead: String,
    north: String,
    south: String,
    pinned_east: Vec<String>,
    pinned_west: Vec<String>,
    played_cards: Vec<String>,
    div_idx: usize,
    trick_no: usize,
    cards_left: usize,
    div_seat: String,
    auction: Auction,
    other_auction: Auction,
    auction_similarity: String,
    players: HashMap<String, String>,
    other_players: HashMap<String, String>,
    winner_name: String,
    winner_partner: String,
    winner_card: String,
    winner_card_pretty: String,
    winner_result: u8,
    loser_name: String,
    loser_partner: String,
    loser_card: String,
    loser_card_pretty: String,
    loser_result: u8,
    pair_score: i32,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct SolvedLine {
    prob_pct: f64,
    layouts: String,
    leads: Vec<String>,
    clauses: Vec<String>,
    fail_clauses: Vec<String>,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct SolvedDivDeal {
    candidate: DivCandidate,
    sure_tricks: u8,
    winner_sure: Option<u8>,
    loser_sure: Option<u8>,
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

fn parse_trump(s: &str) -> Option<Suit> {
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

fn solve_one(cand: &DivCandidate) -> SolvedDivDeal {
    let t0 = Instant::now();
    let empty_line = SolvedLine {
        prob_pct: 0.0,
        layouts: "0".to_string(),
        leads: vec![],
        clauses: vec![],
        fail_clauses: vec![],
    };
    let make_err = |msg: String| SolvedDivDeal {
        candidate: cand.clone(),
        sure_tricks: 0,
        winner_sure: None,
        loser_sure: None,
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
        Err(e) => return make_err(e),
    };
    let south = match parse_hand(&cand.south) {
        Ok(h) => h,
        Err(e) => return make_err(e),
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

    let is_large = cand.cards_left >= 9;
    if cand.cards_left > 11 {
        return make_err("skip >11 cards left (too large for fast live WASM)".to_string());
    }
    let mut solver = Solver::new(SolveConfig {
        tt_mb: 8,
        max_nodes: Some(if is_large { 500_000 } else { 900_000 }),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let root_res = solver.solve(&state, &ctx);
    let sure_tricks = root_res.sure_tricks;

    // Check sure tricks for winner_card and loser_card if fast
    let mut winner_sure = None;
    let mut loser_sure = None;
    if !root_res.aborted {
        if let Some(wc) = Card::parse(&cand.winner_card) {
            if let Some(next) = state.apply_move(&ctx, wc) {
                solver.clear_move_ordering();
                solver.reset_search_limits(Some(300_000));
                let r = solver.solve(&next, &ctx);
                if !r.aborted {
                    winner_sure = Some(r.sure_tricks);
                }
            }
        }
        if let Some(lc) = Card::parse(&cand.loser_card) {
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

    let cfg = SymbolicSuitPlayConfig {
        root_sure_tricks_budget: Some(if is_large { 500_000 } else { 400_000 }),
        max_splits: if is_large { 96 } else { 192 },
        dd_win_node_budget: if is_large { 120_000 } else { 180_000 },
        dd_dead_node_budget: if is_large { 60_000 } else { 100_000 },
        dd_time_budget: Some(Duration::from_millis(5000)),
        flatten_time_budget: Some(Duration::from_millis(800)),
        max_regions: None,
        dp_leaf_node_budget: if is_large { 100_000 } else { 180_000 },
        dp_node_budget: if is_large { 900_000 } else { 1_500_000 },
        dp_time_budget: Some(Duration::from_millis(4000)),
        max_front_size: 16,
        max_dp_tricks: if is_large { 1 } else { u8::MAX },
        tt_mb: 8,
    };

    let res = solve_symbolic_suitplay(&state, &ctx, cand.target, &cfg);
    let total = res.total_layouts.max(1) as f64;
    let dd_dead_pct = ((res.dd_dead_layouts as f64 / total) * 10000.0).round() / 100.0;
    let dd_unknown_pct = ((res.dd_unknown_layouts as f64 / total) * 10000.0).round() / 100.0;
    let dd_ceiling = res.total_layouts.saturating_sub(res.dd_dead_layouts);
    let dd_win_pct = ((dd_ceiling as f64 / total) * 10000.0).round() / 100.0;

    let to_line = |c: &sure_tricks_engine::SingleDummyCombination| -> SolvedLine {
        let clauses: Vec<String> = c.clauses.iter().map(|cl| cl.format(&ctx)).collect();
        let fail_clauses: Vec<String> = if c.prob_pct < 99.99 && c.layouts > 0 {
            compute_fail_clauses(&state, &ctx, c)
                .iter()
                .map(|cl| cl.format(&ctx))
                .collect()
        } else {
            vec![]
        };
        SolvedLine {
            prob_pct: (c.prob_pct * 100.0).round() / 100.0,
            layouts: c.layouts.to_string(),
            leads: c.leads.iter().map(|&card| fmt_card(card)).collect(),
            clauses,
            fail_clauses,
        }
    };

    let best_line = to_line(&res.best_combination);
    let alt_lines: Vec<SolvedLine> = res
        .alt_combinations
        .iter()
        .map(to_line)
        .filter(|l| l.prob_pct >= 5.0)
        .take(3)
        .collect();

    SolvedDivDeal {
        candidate: cand.clone(),
        sure_tricks,
        winner_sure,
        loser_sure,
        total_layouts: res.total_layouts.to_string(),
        dd_win_pct,
        dd_dead_pct,
        dd_unknown_pct,
        is_sure_tricks: best_line.prob_pct >= 99.99,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        best_line,
        alt_lines,
        error: None,
    }
}

fn main() {
    let raw = fs::read_to_string("/Users/elkhrt/dev/sure-tricks/data/divergence_candidates.json")
        .expect("read divergence_candidates.json");
    let cands: Vec<DivCandidate> = serde_json::from_str(&raw).expect("parse candidates");
    println!("Solving {} world-class divergence deals...", cands.len());

    let idx = AtomicUsize::new(0);
    let results: Mutex<Vec<SolvedDivDeal>> = Mutex::new(Vec::new());
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| loop {
                let i = idx.fetch_add(1, Ordering::Relaxed);
                if i >= cands.len() {
                    break;
                }
                let r = solve_one(&cands[i]);
                let mut g = results.lock().unwrap();
                g.push(r);
            });
        }
    });

    let mut out = results.into_inner().unwrap();
    out.sort_by(|a, b| {
        let a_good = a.error.is_none() && a.best_line.prob_pct > 0.0 && a.dd_unknown_pct < 25.0;
        let b_good = b.error.is_none() && b.best_line.prob_pct > 0.0 && b.dd_unknown_pct < 25.0;
        b_good
            .cmp(&a_good)
            .then_with(|| (!a.alt_lines.is_empty()).cmp(&(!b.alt_lines.is_empty())).reverse())
            .then_with(|| b.candidate.pair_score.cmp(&a.candidate.pair_score))
    });

    let good: Vec<&SolvedDivDeal> = out
        .iter()
        .filter(|r| {
            r.error.is_none()
                && r.best_line.prob_pct > 0.0
                && r.dd_unknown_pct < 30.0
                && (!r.alt_lines.is_empty()
                    || (r.is_sure_tricks
                        && r.winner_sure.is_some()
                        && r.loser_sure.is_some()
                        && r.winner_sure > r.loser_sure))
        })
        .collect();

    println!(
        "\nSolved {} total; {} clean sharp divergence deals (multi-line or safety-play swing)!",
        out.len(),
        good.len()
    );
    for (i, r) in good.iter().take(30).enumerate() {
        let c = &r.candidate;
        println!(
            "  {:2}. [{} Bd {}] {:4} T{} ({} left, {}ms) best={:?} {:.1}% (DD {:.1}%, unk {:.1}%) alts={} | {} {}({}) vs {} {}({}) | sure W={:?} L={:?}",
            i + 1,
            c.event,
            c.board_no,
            c.contract,
            c.trick_no,
            c.cards_left,
            r.elapsed_ms,
            r.best_line.leads.first(),
            r.best_line.prob_pct,
            r.dd_win_pct,
            r.dd_unknown_pct,
            r.alt_lines.len(),
            c.winner_name,
            c.winner_card_pretty,
            c.winner_result,
            c.loser_name,
            c.loser_card_pretty,
            c.loser_result,
            r.winner_sure,
            r.loser_sure
        );
    }

    fs::write(
        "/Users/elkhrt/dev/sure-tricks/data/divergence_solved.json",
        serde_json::to_string_pretty(&out).unwrap(),
    )
    .expect("write divergence_solved.json");
}
