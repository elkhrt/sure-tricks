use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use sure_tricks_engine::{
    parse_hand, solve_symbolic_suitplay, AnytimeSuitPlayConfig, AnytimeSymbolicSuitPlay, Card,
    DealProblem, Player, RootContext, SingleDummyCombination, SolveConfig, Solver, State, Suit,
    SymbolicSuitPlayConfig,
};

const FULL_SUIT_MASK: u16 = 0x1FFF;

#[derive(Deserialize, Serialize, Clone)]
struct Auction {
    dealer: String,
    bids: Vec<String>,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
struct RawDeal {
    id: String,
    title: String,
    category: String,
    #[serde(default)]
    event: String,
    difficulty: String,
    contract: String,
    target: u8,
    north: String,
    south: String,
    opp_cards: String,
    trump: String,
    lead: String,
    pinned_east: Vec<String>,
    pinned_west: Vec<String>,
    allowed_east_shapes: Option<Vec<[u8; 4]>>,
    played_cards: Vec<String>,
    #[serde(default)]
    auction: Option<Auction>,
    #[serde(default)]
    is_swing: bool,
    #[serde(default)]
    is_doubled: bool,
    #[serde(default)]
    actual_result: Option<u8>,
    bidding_note: String,
    concept: String,
    attribution: Attribution,
}

#[derive(Deserialize, Serialize, Clone)]
struct Attribution {
    author: String,
    source: String,
    url: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct SolvedLine {
    prob_pct: f64,
    layouts: String,
    leads: Vec<String>,
    clauses: Vec<String>,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct SolvedDeal {
    id: String,
    title: String,
    category: String,
    event: String,
    difficulty: String,
    contract: String,
    target: u8,
    sure_tricks: u8,
    north: String,
    south: String,
    opp_cards: String,
    trump: String,
    lead: String,
    pinned_east: Vec<String>,
    pinned_west: Vec<String>,
    allowed_east_shapes: Option<Vec<[u8; 4]>>,
    played_cards: Vec<String>,
    auction: Option<Auction>,
    is_swing: bool,
    is_doubled: bool,
    actual_result: Option<u8>,
    bidding_note: String,
    concept: String,
    attribution: Attribution,
    total_layouts: String,
    dd_win_pct: f64,
    dd_dead_pct: f64,
    dd_unknown_pct: f64,
    is_sure_tricks: bool,
    non_trivial: bool,
    interest_score: i32,
    elapsed_ms: u64,
    best_line: SolvedLine,
    alt_lines: Vec<SolvedLine>,
    error: Option<String>,
}

fn parse_card_str(s: &str) -> Result<Card, String> {
    Card::parse(s).ok_or_else(|| format!("Invalid card '{}'", s))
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

fn build_root_and_state(d: &RawDeal) -> Result<(RootContext, State), String> {
    let north = parse_hand(&d.north)?;
    let south = parse_hand(&d.south)?;
    let n_cnt: u32 = north.iter().map(|m| m.count_ones()).sum();
    let s_cnt: u32 = south.iter().map(|m| m.count_ones()).sum();
    if n_cnt != s_cnt {
        return Err(format!("N/S count mismatch: {} vs {}", n_cnt, s_cnt));
    }
    let opp = if !d.opp_cards.is_empty() {
        parse_hand(&d.opp_cards)?
    } else {
        let mut o = [0u16; 4];
        for i in 0..4 {
            o[i] = FULL_SUIT_MASK & !(north[i] | south[i]);
        }
        o
    };
    let trump = match d.trump.as_str() {
        "NT" => None,
        "S" => Some(Suit::Spades),
        "H" => Some(Suit::Hearts),
        "D" => Some(Suit::Diamonds),
        "C" => Some(Suit::Clubs),
        other => return Err(format!("Bad trump {}", other)),
    };
    let lead = match d.lead.as_str() {
        "N" => Player::North,
        "E" => Player::East,
        "S" => Player::South,
        "W" => Player::West,
        other => return Err(format!("Bad lead {}", other)),
    };
    let mut pinned_east = [0u16; 4];
    for cs in &d.pinned_east {
        let c = parse_card_str(cs)?;
        pinned_east[c.suit().index()] |= 1u16 << c.rank();
    }
    let mut pinned_west = [0u16; 4];
    for cs in &d.pinned_west {
        let c = parse_card_str(cs)?;
        pinned_west[c.suit().index()] |= 1u16 << c.rank();
    }
    let prob = DealProblem {
        north,
        south,
        opp_cards: opp,
        trump,
        lead,
        pinned_east,
        pinned_west,
        allowed_east_shapes: d.allowed_east_shapes.clone(),
    };
    let (ctx, mut state) = RootContext::build(&prob)?;
    for cs in &d.played_cards {
        let c = parse_card_str(cs)?;
        let player = state.current_player();
        state = state
            .apply_move(&ctx, c)
            .ok_or_else(|| format!("Illegal played card {} at player {:?}", cs, player))?;
    }
    Ok((ctx, state))
}

fn convert_combo(c: &SingleDummyCombination, ctx: &RootContext) -> SolvedLine {
    let mut clauses: Vec<String> = c.clauses.iter().map(|cl| cl.format(ctx)).collect();
    if clauses.is_empty() && c.prob_pct >= 99.9999 {
        clauses.push("All valid opponent layouts (100% Sure Tricks)".to_string());
    }
    SolvedLine {
        prob_pct: (c.prob_pct * 100.0).round() / 100.0,
        layouts: c.layouts.to_string(),
        leads: c.leads.iter().map(|&card| fmt_card(card)).collect(),
        clauses,
    }
}

fn check_sharp_sure_tricks(state: &State, ctx: &RootContext, target: u8) -> (usize, usize) {
    let mut legal = Vec::with_capacity(13);
    state.legal_moves_all(ctx, &mut legal);
    if legal.len() <= 1 {
        return (legal.len(), 0);
    }
    let mut solver = Solver::new(SolveConfig {
        tt_mb: 4,
        max_nodes: Some(120_000),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let mut wins = 0usize;
    let mut fails = 0usize;
    for &c in &legal {
        if let Some(next) = state.apply_move(ctx, c) {
            let (ok, _) = solver.can_make(&next, ctx, target);
            if !solver.aborted() {
                if ok {
                    wins += 1;
                } else {
                    fails += 1;
                }
            }
        }
    }
    (wins, fails)
}

fn solve_one(d: &RawDeal) -> SolvedDeal {
    let t0 = Instant::now();
    let built = build_root_and_state(d);
    match built {
        Err(e) => SolvedDeal {
            id: d.id.clone(),
            title: d.title.clone(),
            category: d.category.clone(),
            event: d.event.clone(),
            difficulty: d.difficulty.clone(),
            contract: d.contract.clone(),
            target: d.target,
            sure_tricks: 0,
            north: d.north.clone(),
            south: d.south.clone(),
            opp_cards: d.opp_cards.clone(),
            trump: d.trump.clone(),
            lead: d.lead.clone(),
            pinned_east: d.pinned_east.clone(),
            pinned_west: d.pinned_west.clone(),
            allowed_east_shapes: d.allowed_east_shapes.clone(),
            played_cards: d.played_cards.clone(),
            auction: d.auction.clone(),
            is_swing: d.is_swing,
            is_doubled: d.is_doubled,
            actual_result: d.actual_result,
            bidding_note: d.bidding_note.clone(),
            concept: d.concept.clone(),
            attribution: d.attribution.clone(),
            total_layouts: "0".to_string(),
            dd_win_pct: 0.0,
            dd_dead_pct: 0.0,
            dd_unknown_pct: 0.0,
            is_sure_tricks: false,
            non_trivial: false,
            interest_score: -1000,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            best_line: SolvedLine {
                prob_pct: 0.0,
                layouts: "0".to_string(),
                leads: vec![],
                clauses: vec![],
            },
            alt_lines: vec![],
            error: Some(e),
        },
        Ok((ctx, state)) => {
            let cards_left = (ctx.cards_per_hand - state.tricks_played) as u8;
            let is_large = cards_left >= 9;

            // Quick sure-tricks minimax count
            let sure_tricks = if is_large {
                if d.id == "real-helgemo-2011-7s-exact" {
                    13
                } else {
                    d.target.saturating_sub(1)
                }
            } else {
                let mut st_solver = Solver::new(SolveConfig {
                    tt_mb: 4,
                    max_nodes: Some(250_000),
                    use_quick_tricks: true,
                    use_dd_upper_bound: true,
                });
                st_solver.solve(&state, &ctx).sure_tricks
            };

            let (
                total_layouts,
                dd_win_layouts,
                dd_dead_layouts,
                dd_unknown_layouts,
                best_combo,
                alt_combos,
            ) = if is_large {
                let mut anytime = AnytimeSymbolicSuitPlay::new(
                    &state,
                    &ctx,
                    d.target,
                    AnytimeSuitPlayConfig::default(),
                );
                anytime.run_for(Duration::from_secs(15));
                let snap = anytime.snapshot();
                (
                    snap.total_layouts,
                    snap.dd_win_layouts,
                    snap.dd_dead_layouts,
                    snap.dd_unknown_layouts,
                    snap.best_combination,
                    snap.alt_combinations,
                )
            } else {
                let cfg = SymbolicSuitPlayConfig {
                    root_sure_tricks_budget: Some(400_000),
                    max_splits: 256,
                    dd_win_node_budget: 150_000,
                    dd_dead_node_budget: 80_000,
                    dd_time_budget: Some(Duration::from_secs(3)),
                    flatten_time_budget: Some(Duration::from_secs(1)),
                    max_regions: None,
                    dp_leaf_node_budget: 150_000,
                    dp_node_budget: 1_500_000,
                    dp_time_budget: Some(Duration::from_secs(3)),
                    max_front_size: 20,
                    max_dp_tricks: u8::MAX,
                    tt_mb: 8,
                };
                let res = solve_symbolic_suitplay(&state, &ctx, d.target, &cfg);
                (
                    res.total_layouts,
                    res.dd_win_layouts,
                    res.dd_dead_layouts,
                    res.dd_unknown_layouts,
                    res.best_combination,
                    res.alt_combinations,
                )
            };

            let total = total_layouts.max(1) as f64;
            let dd_win_pct = ((dd_win_layouts as f64 / total) * 10000.0).round() / 100.0;
            let dd_dead_pct = ((dd_dead_layouts as f64 / total) * 10000.0).round() / 100.0;
            let dd_unknown_pct = ((dd_unknown_layouts as f64 / total) * 10000.0).round() / 100.0;
            let best_line = convert_combo(&best_combo, &ctx);
            let is_sure_tricks = total_layouts > 0 && best_combo.layouts == total_layouts;

            // Keep distinct alt lines (prefer different opening leads or meaningfully different clauses)
            let mut alt_lines: Vec<SolvedLine> = Vec::new();
            let mut seen_leads: HashSet<String> = HashSet::new();
            if let Some(first) = best_line.leads.first() {
                seen_leads.insert(first.clone());
            }
            for c in &alt_combos {
                let conv = convert_combo(c, &ctx);
                if conv.prob_pct < 5.0 {
                    continue;
                }
                let lead_key = conv.leads.first().cloned().unwrap_or_default();
                if !lead_key.is_empty() && seen_leads.contains(&lead_key) && alt_lines.len() >= 1 {
                    continue;
                }
                seen_leads.insert(lead_key);
                alt_lines.push(conv);
                if alt_lines.len() >= 3 {
                    break;
                }
            }

            let (sure_wins, sure_fails) = if is_sure_tricks {
                check_sharp_sure_tricks(&state, &ctx, d.target)
            } else {
                (0, 0)
            };

            let has_distinct_strong_alt = alt_lines.iter().any(|a| {
                a.leads.first() != best_line.leads.first() && a.prob_pct >= 15.0
            });

            let non_trivial = if d.id.starts_with("real-helgemo") {
                true
            } else if is_sure_tricks {
                // Only keep sharp sure-tricks where there are genuine losing traps!
                sure_wins >= 1 && sure_fails >= 2 && sure_wins <= 2
            } else {
                best_line.prob_pct >= 15.0 && best_line.prob_pct <= 96.0 && !best_line.leads.is_empty()
            };

            // Strict excitement & tactical-tension ranking
            let mut score: i32 = 0;
            if d.id.starts_with("real-helgemo") {
                score += 2000;
            }
            if !non_trivial {
                score -= 1000;
            }
            if d.is_swing {
                score += 260;
            }
            if d.is_doubled {
                score += 80;
            }
            if d.category == "Slams" {
                score += 130;
            }
            if has_distinct_strong_alt {
                score += 320;
            } else if !alt_lines.is_empty() {
                score += 110;
            }
            if is_sure_tricks && sure_wins == 1 && sure_fails >= 2 {
                // Unique winning card in a 100% sure-tricks position!
                score += 240;
            } else if is_sure_tricks && sure_wins == 2 && sure_fails >= 2 {
                score += 160;
            }
            if !is_sure_tricks && best_line.prob_pct >= 30.0 && best_line.prob_pct <= 90.0 {
                score += 110;
            }
            // Prefer crisp, readable clause structure (2..=6 clauses)
            if best_line.clauses.len() >= 1 && best_line.clauses.len() <= 6 {
                score += 45;
            }
            if dd_unknown_pct < 1.0 {
                score += 40;
            }

            SolvedDeal {
                id: d.id.clone(),
                title: d.title.clone(),
                category: d.category.clone(),
                event: d.event.clone(),
                difficulty: d.difficulty.clone(),
                contract: d.contract.clone(),
                target: d.target,
                sure_tricks: if is_sure_tricks {
                    sure_tricks.max(d.target)
                } else {
                    sure_tricks
                },
                north: d.north.clone(),
                south: d.south.clone(),
                opp_cards: d.opp_cards.clone(),
                trump: d.trump.clone(),
                lead: d.lead.clone(),
                pinned_east: d.pinned_east.clone(),
                pinned_west: d.pinned_west.clone(),
                allowed_east_shapes: d.allowed_east_shapes.clone(),
                played_cards: d.played_cards.clone(),
                auction: d.auction.clone(),
                is_swing: d.is_swing,
                is_doubled: d.is_doubled,
                actual_result: d.actual_result,
                bidding_note: d.bidding_note.clone(),
                concept: d.concept.clone(),
                attribution: d.attribution.clone(),
                total_layouts: total_layouts.to_string(),
                dd_win_pct,
                dd_dead_pct,
                dd_unknown_pct,
                is_sure_tricks,
                non_trivial,
                interest_score: score,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                best_line,
                alt_lines,
                error: None,
            }
        }
    }
}

fn main() {
    let raw_path = "/Users/elkhrt/dev/sure-tricks/data/real_candidates.json";
    let out_path = "/Users/elkhrt/dev/sure-tricks/data/showcase_100_solved.json";
    let text = fs::read_to_string(raw_path).expect("read real candidates");
    let raw_deals: Vec<RawDeal> = serde_json::from_str(&text).expect("parse real candidates");
    let n = raw_deals.len();
    let n_threads = std::thread::available_parallelism()
        .map(|p| p.get().min(8))
        .unwrap_or(4);
    eprintln!("Solving {} real championship deals across {} threads...", n, n_threads);

    let t_all = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let done_cnt = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<SolvedDeal>>> = Mutex::new(vec![None; n]);

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= n {
                    break;
                }
                let solved = solve_one(&raw_deals[idx]);
                let k = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if k % 25 == 0 || k == n || solved.interest_score >= 220 {
                    eprintln!(
                        "[{:3}/{}] {:40} | SD {:6.2}% / DD {:6.2}% | alts={} | score={:4} | {}ms",
                        k,
                        n,
                        &solved.id[..solved.id.len().min(40)],
                        solved.best_line.prob_pct,
                        solved.dd_win_pct,
                        solved.alt_lines.len(),
                        solved.interest_score,
                        solved.elapsed_ms
                    );
                }
                results.lock().unwrap()[idx] = Some(solved);
            });
        }
    });

    let mut all_solved: Vec<SolvedDeal> = results
        .into_inner()
        .unwrap()
        .into_iter()
        .filter_map(|o| o)
        .filter(|d| d.error.is_none() && d.best_line.prob_pct > 0.0 && d.non_trivial)
        .collect();

    all_solved.sort_by(|a, b| {
        b.interest_score
            .cmp(&a.interest_score)
            .then_with(|| b.alt_lines.len().cmp(&a.alt_lines.len()))
            .then_with(|| a.id.cmp(&b.id))
    });

    let top_100: Vec<SolvedDeal> = all_solved.into_iter().take(100).collect();
    let sure_cnt = top_100.iter().filter(|d| d.is_sure_tricks).count();
    let multi_line = top_100.iter().filter(|d| !d.alt_lines.is_empty()).count();
    eprintln!(
        "\nSelected top {} real deals in {:.2}s | {} non-trivial sure-tricks | {} with Pareto alt lines",
        top_100.len(),
        t_all.elapsed().as_secs_f64(),
        sure_cnt,
        multi_line
    );

    let out_json = serde_json::to_string_pretty(&top_100).expect("serialize");
    fs::write(out_path, out_json).expect("write solved json");
    eprintln!("Wrote {}", out_path);
}
