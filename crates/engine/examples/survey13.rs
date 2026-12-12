use std::time::Instant;

use sure_tricks_engine::types::{low_rank, top_rank, SuitMask};
use sure_tricks_engine::{
    Card, DealProblem, Player, RootContext, SolveConfig, SolveResult, Solver, Suit,
};

/// Deterministic SplitMix64 PRNG so every benchmark run is 100% reproducible.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    /// Deal a full 52-card bridge deal: `[North, East, South, West]`.
    fn deal_52(&mut self) -> [[SuitMask; 4]; 4] {
        let mut deck = [0u8; 52];
        for (i, c) in deck.iter_mut().enumerate() {
            *c = i as u8;
        }
        for i in (1..52).rev() {
            let j = self.gen_range(i + 1);
            deck.swap(i, j);
        }
        let mut hands = [[0u16; 4]; 4];
        for p in 0..4 {
            for &c in &deck[p * 13..(p + 1) * 13] {
                let s = (c / 13) as usize;
                let r = c % 13;
                hands[p][s] |= 1u16 << r;
            }
        }
        hands
    }
}

fn hand_shape(hand: &[SuitMask; 4]) -> [u8; 4] {
    [
        hand[0].count_ones() as u8,
        hand[1].count_ones() as u8,
        hand[2].count_ones() as u8,
        hand[3].count_ones() as u8,
    ]
}

/// Generate all mathematically possible East shapes `[s, h, d, c]` for `problem`
/// that satisfy `pred`.
fn filter_shapes<F>(problem: &DealProblem, pred: F) -> Vec<[u8; 4]>
where
    F: Fn([u8; 4]) -> bool,
{
    let n = problem.cards_per_hand();
    let opp = [
        problem.opp_cards[0].count_ones() as u8,
        problem.opp_cards[1].count_ones() as u8,
        problem.opp_cards[2].count_ones() as u8,
        problem.opp_cards[3].count_ones() as u8,
    ];
    let mut out = Vec::new();
    for s in 0..=opp[0].min(n) {
        let rem1 = n - s;
        for h in 0..=opp[1].min(rem1) {
            let rem2 = rem1 - h;
            for d in 0..=opp[2].min(rem2) {
                let c = rem2 - d;
                if c <= opp[3] {
                    let shape = [s, h, d, c];
                    if pred(shape) {
                        out.push(shape);
                    }
                }
            }
        }
    }
    out
}

fn hands_hcp(suits: &[SuitMask; 4]) -> u8 {
    suits
        .iter()
        .map(|&m| (((m >> 12) & 1) * 4 + ((m >> 11) & 1) * 3 + ((m >> 10) & 1) * 2 + ((m >> 9) & 1)) as u8)
        .sum()
}

/// Pick the highest card held in `hand`, returned as a single-card mask.
fn highest_honor_mask(hand: &[SuitMask; 4]) -> Option<[SuitMask; 4]> {
    let mut best: Option<(u8, usize)> = None;
    for s in 0..4 {
        let m = hand[s];
        if m != 0 {
            let r = top_rank(m);
            if best.map_or(true, |(br, _)| r > br) {
                best = Some((r, s));
            }
        }
    }
    best.map(|(r, s)| {
        let mut mask = [0u16; 4];
        mask[s] = 1u16 << r;
        mask
    })
}

/// Pick a natural contract trump suit (or NT) for North/South.
fn choose_natural_trump(north: &[SuitMask; 4], south: &[SuitMask; 4], prefer_nt: bool) -> Option<Suit> {
    if prefer_nt {
        return None;
    }
    let ns_s = (north[0].count_ones() + south[0].count_ones()) as u8;
    let ns_h = (north[1].count_ones() + south[1].count_ones()) as u8;
    if ns_s >= 8 && ns_s >= ns_h {
        Some(Suit::Spades)
    } else if ns_h >= 8 {
        Some(Suit::Hearts)
    } else {
        None
    }
}

/// Check if there are no 6-0 (or worse) splits between East and West.
fn no_six_zero_splits(east_shape: [u8; 4], opp_lens: [u8; 4]) -> bool {
    for i in 0..4 {
        if opp_lens[i] >= 6 {
            let e = east_shape[i];
            let w = opp_lens[i] - e;
            if e == 0 || w == 0 {
                return false;
            }
        }
    }
    true
}

/// Simulate playing `num_tricks` realistic tricks from a full 52-card deal, returning
/// the remaining hands and the next player to lead.
fn simulate_tricks(
    mut hands: [[SuitMask; 4]; 4],
    trump: Option<Suit>,
    mut lead: Player,
    num_tricks: usize,
) -> ([[SuitMask; 4]; 4], Player) {
    let trump_idx = trump.map(|t| t.index());

    for _ in 0..num_tricks {
        let mut played: [(Player, Card); 4] = [(Player::North, Card(0)); 4];

        // Leader chooses a card: longest non-trump suit if defender, or longest suit if declarer.
        let lp = lead.index();
        let lead_suit = (0..4)
            .filter(|&s| hands[lp][s] != 0)
            .max_by_key(|&s| {
                let len = hands[lp][s].count_ones();
                let non_trump_bonus = if lead.is_defender() && trump_idx == Some(s) {
                    0
                } else {
                    1
                };
                (non_trump_bonus, len, 4 - s)
            })
            .unwrap();

        let lead_rank = if lead.is_declarer_side() {
            top_rank(hands[lp][lead_suit])
        } else {
            low_rank(hands[lp][lead_suit])
        };
        let lead_card = Card::new(Suit::from_usize(lead_suit), lead_rank);
        hands[lp][lead_suit] &= !(1u16 << lead_rank);
        played[0] = (lead, lead_card);

        let mut win_idx = 0usize;
        let mut cur_player = lead.next();

        for seat in 1..4 {
            let pi = cur_player.index();
            let (win_player, win_card) = played[win_idx];
            let partner_winning = win_player == cur_player.partner();

            let card = if hands[pi][lead_suit] != 0 {
                // Must follow suit.
                let suit_mask = hands[pi][lead_suit];
                let rank = if partner_winning || (trump_idx.is_some() && Some(win_card.suit_idx()) == trump_idx && Some(lead_suit) != trump_idx) {
                    low_rank(suit_mask)
                } else {
                    // Try to beat current winning card in led suit with lowest winning card, else duck.
                    let higher = suit_mask & !((1u16 << (win_card.rank() + 1)) - 1);
                    if higher != 0 {
                        low_rank(higher)
                    } else {
                        low_rank(suit_mask)
                    }
                };
                Card::new(Suit::from_usize(lead_suit), rank)
            } else if let Some(t_idx) = trump_idx {
                if !partner_winning && hands[pi][t_idx] != 0 {
                    // Ruff if we can beat any existing trump on the trick.
                    let t_mask = hands[pi][t_idx];
                    let beat_mask = if win_card.suit_idx() == t_idx {
                        t_mask & !((1u16 << (win_card.rank() + 1)) - 1)
                    } else {
                        t_mask
                    };
                    if beat_mask != 0 {
                        Card::new(Suit::from_usize(t_idx), low_rank(beat_mask))
                    } else {
                        discard_lowest(&hands[pi], trump_idx)
                    }
                } else {
                    discard_lowest(&hands[pi], trump_idx)
                }
            } else {
                discard_lowest(&hands[pi], trump_idx)
            };

            hands[pi][card.suit_idx()] &= !card.bit();
            played[seat] = (cur_player, card);

            if beats(card, win_card, lead_suit, trump_idx) {
                win_idx = seat;
            }
            cur_player = cur_player.next();
        }

        lead = played[win_idx].0;
    }

    (hands, lead)
}

fn discard_lowest(hand: &[SuitMask; 4], trump_idx: Option<usize>) -> Card {
    // Prefer lowest card from shortest non-trump suit.
    let suit = (0..4)
        .filter(|&s| hand[s] != 0)
        .min_by_key(|&s| {
            let is_trump = if trump_idx == Some(s) { 1 } else { 0 };
            (is_trump, hand[s].count_ones(), low_rank(hand[s]))
        })
        .unwrap();
    Card::new(Suit::from_usize(suit), low_rank(hand[suit]))
}

fn beats(candidate: Card, current_best: Card, lead_suit: usize, trump_idx: Option<usize>) -> bool {
    let cs = candidate.suit_idx();
    let bs = current_best.suit_idx();
    if Some(cs) == trump_idx && Some(bs) != trump_idx {
        true
    } else if cs == bs {
        candidate.rank() > current_best.rank()
    } else if Some(bs) == trump_idx {
        false
    } else if cs == lead_suit && bs != lead_suit {
        true
    } else {
        false
    }
}

struct SurveyDeal {
    id: usize,
    group: char,
    note: String,
    problem: DealProblem,
}

fn generate_survey_deals() -> Vec<SurveyDeal> {
    let mut rng = Rng::new(0x5045_5246_3133_2026);
    let mut deals = Vec::with_capacity(20);
    let mut next_id = 1usize;

    // -------------------------------------------------------------------------
    // Group A (5 deals — Tight bidding constraints):
    // 1 pinned honor + East shape ±1 per suit + narrow HCP (±2 pts)
    // -------------------------------------------------------------------------
    for idx in 0..5 {
        let prefer_nt = idx == 1 || idx == 4;
        loop {
            let hands = rng.deal_52();
            let [north, east, south, _west] = hands;
            let ns_hcp = hands_hcp(&north) + hands_hcp(&south);
            if !(22..=28).contains(&ns_hcp) {
                continue;
            }
            let trump = choose_natural_trump(&north, &south, prefer_nt);
            if !prefer_nt && trump.is_none() {
                continue;
            }
            let Some(pinned_east) = highest_honor_mask(&east) else {
                continue;
            };
            let east_shape = hand_shape(&east);

            let mut problem = DealProblem::full_deal(north, south, trump, Player::West);
            problem.pinned_east = pinned_east;
            problem.allowed_east_shapes = Some(filter_shapes(&problem, |sh| {
                (0..4).all(|i| sh[i].abs_diff(east_shape[i]) <= 1)
            }));

            deals.push(SurveyDeal {
                id: next_id,
                group: 'A',
                note: format!("NS={}hcp", ns_hcp),
                problem,
            });
            next_id += 1;
            break;
        }
    }

    // -------------------------------------------------------------------------
    // Group B (5 deals — Standard bidding constraints):
    // East 5+ card suit + 4-point HCP window + no 6-0 splits
    // -------------------------------------------------------------------------
    for idx in 0..5 {
        let prefer_nt = idx == 0 || idx == 3;
        loop {
            let hands = rng.deal_52();
            let [north, east, south, _west] = hands;
            let ns_hcp = hands_hcp(&north) + hands_hcp(&south);
            if !(21..=27).contains(&ns_hcp) {
                continue;
            }
            let east_shape = hand_shape(&east);
            let (long_suit, &long_len) = east_shape
                .iter()
                .enumerate()
                .max_by_key(|&(_, &len)| len)
                .unwrap();
            if long_len < 5 {
                continue;
            }

            let mut problem = DealProblem::full_deal(north, south, None, Player::West);
            let opp_lens = [
                problem.opp_cards[0].count_ones() as u8,
                problem.opp_cards[1].count_ones() as u8,
                problem.opp_cards[2].count_ones() as u8,
                problem.opp_cards[3].count_ones() as u8,
            ];
            if !no_six_zero_splits(east_shape, opp_lens) {
                continue;
            }

            let trump = if prefer_nt {
                None
            } else {
                // Pick an 8+ major fit different from East's overcalled suit.
                let ns_s = (north[0].count_ones() + south[0].count_ones()) as u8;
                let ns_h = (north[1].count_ones() + south[1].count_ones()) as u8;
                if ns_s >= 8 && long_suit != 0 && (ns_s >= ns_h || long_suit == 1) {
                    Some(Suit::Spades)
                } else if ns_h >= 8 && long_suit != 1 {
                    Some(Suit::Hearts)
                } else {
                    continue;
                }
            };
            problem.trump = trump;

            problem.allowed_east_shapes = Some(filter_shapes(&problem, |sh| {
                sh[long_suit] >= 5 && no_six_zero_splits(sh, opp_lens)
            }));

            deals.push(SurveyDeal {
                id: next_id,
                group: 'B',
                note: format!(
                    "E 5+{}",
                    Suit::from_usize(long_suit).symbol(),
                ),
                problem,
            });
            next_id += 1;
            break;
        }
    }

    // -------------------------------------------------------------------------
    // Group C (5 deals — High-card / Slam / 3NT contracts):
    // N/S have 26-32 HCP, NT or major trump, moderate constraints
    // -------------------------------------------------------------------------
    for idx in 0..5 {
        let prefer_nt = idx == 0 || idx == 2;
        loop {
            let hands = rng.deal_52();
            let [north, east, south, _west] = hands;
            let ns_hcp = hands_hcp(&north) + hands_hcp(&south);
            if !(26..=32).contains(&ns_hcp) {
                continue;
            }
            let trump = choose_natural_trump(&north, &south, prefer_nt);
            if !prefer_nt && trump.is_none() {
                continue;
            }
            let east_shape = hand_shape(&east);

            let mut problem = DealProblem::full_deal(north, south, trump, Player::West);
            let opp_lens = [
                problem.opp_cards[0].count_ones() as u8,
                problem.opp_cards[1].count_ones() as u8,
                problem.opp_cards[2].count_ones() as u8,
                problem.opp_cards[3].count_ones() as u8,
            ];
            if !no_six_zero_splits(east_shape, opp_lens) {
                continue;
            }

            // Moderate constraints: ±2 per suit, no 6-0 splits.
            problem.allowed_east_shapes = Some(filter_shapes(&problem, |sh| {
                (0..4).all(|i| sh[i].abs_diff(east_shape[i]) <= 2)
                    && no_six_zero_splits(sh, opp_lens)
            }));

            deals.push(SurveyDeal {
                id: next_id,
                group: 'C',
                note: format!("NS={}hcp", ns_hcp),
                problem,
            });
            next_id += 1;
            break;
        }
    }

    // -------------------------------------------------------------------------
    // Group D (5 deals — Midgame 9-card & 11-card positions):
    // Simulate playing 2 tricks (11 cards left, 3 deals) or 4 tricks (9 cards left, 2 deals),
    // then solve remaining tricks with standard constraints.
    // -------------------------------------------------------------------------
    let trick_counts = [2usize, 2, 2, 4, 4];
    for (idx, &played_tricks) in trick_counts.iter().enumerate() {
        let prefer_nt = idx == 0 || idx == 3;
        loop {
            let hands = rng.deal_52();
            let [north0, _east0, south0, _west0] = hands;
            let ns_hcp0 = hands_hcp(&north0) + hands_hcp(&south0);
            if !(22..=29).contains(&ns_hcp0) {
                continue;
            }
            let trump = choose_natural_trump(&north0, &south0, prefer_nt);
            if !prefer_nt && trump.is_none() {
                continue;
            }

            let (rem_hands, next_lead) = simulate_tricks(hands, trump, Player::West, played_tricks);
            let [north, east, south, west] = rem_hands;
            let opp_cards = [
                east[0] | west[0],
                east[1] | west[1],
                east[2] | west[2],
                east[3] | west[3],
            ];
            let east_shape = hand_shape(&east);

            let mut problem = DealProblem {
                north,
                south,
                opp_cards,
                trump,
                lead: next_lead,
                pinned_east: [0; 4],
                pinned_west: [0; 4],
                allowed_east_shapes: None,
            };
            problem.allowed_east_shapes = Some(filter_shapes(&problem, |sh| {
                (0..4).all(|i| sh[i].abs_diff(east_shape[i]) <= 2)
            }));

            deals.push(SurveyDeal {
                id: next_id,
                group: 'D',
                note: format!("after {}t, lead {:?}", played_tricks, next_lead),
                problem,
            });
            next_id += 1;
            break;
        }
    }

    deals
}

fn format_trump(trump: Option<Suit>) -> &'static str {
    match trump {
        None => "NT",
        Some(Suit::Spades) => "♠",
        Some(Suit::Hearts) => "♥",
        Some(Suit::Diamonds) => "♦",
        Some(Suit::Clubs) => "♣",
    }
}

fn format_hit_rate(res: &SolveResult) -> String {
    if res.tt_probes == 0 {
        "n/a".to_string()
    } else {
        let pct = (res.tt_hits as f64 / res.tt_probes as f64) * 100.0;
        format!("{:.1}%", pct)
    }
}

fn format_nps(nps: f64) -> String {
    if nps >= 1_000_000.0 {
        format!("{:.2}M/s", nps / 1_000_000.0)
    } else if nps >= 1_000.0 {
        format!("{:.1}K/s", nps / 1_000.0)
    } else {
        format!("{:.0}/s", nps)
    }
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        Some(values[mid])
    } else {
        Some((values[mid - 1] + values[mid]) * 0.5)
    }
}

struct RowRecord {
    group: char,
    aborted: bool,
    elapsed_ms: f64,
    nps: f64,
}

fn main() {
    let deals = generate_survey_deals();

    println!("=== Sure Tricks 13-Card Benchmark Survey (20 Deals, max_nodes=15M, tt=32MB) ===\n");
    println!(
        "{:>4} | {:>5} | {:>5} | {:>5} | {:>6} | {:>6} | {:>10} | {:>7} | {:>9} | {:>9} | {}",
        "Deal", "Group", "Cards", "Trump", "Shapes", "Tricks", "Nodes", "TT Hit", "Nodes/sec", "Time (ms)", "Notes"
    );
    println!("{}", "-".repeat(118));

    let config = SolveConfig {
        tt_mb: 32,
        max_nodes: Some(15_000_000),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    };

    let mut records: Vec<RowRecord> = Vec::with_capacity(deals.len());

    for deal in &deals {
        let (ctx, state) = RootContext::build(&deal.problem)
            .unwrap_or_else(|e| panic!("Deal #{} failed RootContext::build: {}", deal.id, e));
        let mut solver = Solver::new(config.clone());

        let start = Instant::now();
        let res = solver.solve(&state, &ctx);
        let elapsed_s = start.elapsed().as_secs_f64();
        let elapsed_ms = elapsed_s * 1000.0;
        let nps = if elapsed_s > 0.0 {
            res.nodes as f64 / elapsed_s
        } else {
            0.0
        };

        let tricks_str = if res.aborted {
            "ABORT".to_string()
        } else {
            res.sure_tricks.to_string()
        };

        println!(
            "{:>4} | {:>5} | {:>5} | {:>5} | {:>6} | {:>6} | {:>10} | {:>7} | {:>9} | {:>9.2} | {}",
            deal.id,
            deal.group,
            deal.problem.cards_per_hand(),
            format_trump(deal.problem.trump),
            res.valid_shapes_count,
            tricks_str,
            res.nodes,
            format_hit_rate(&res),
            format_nps(nps),
            elapsed_ms,
            deal.note,
        );

        records.push(RowRecord {
            group: deal.group,
            aborted: res.aborted,
            elapsed_ms,
            nps,
        });
    }

    println!("\n=== Per-Group Summary Statistics ===\n");
    println!(
        "{:<44} | {:>8} | {:>16} | {:>14}",
        "Group", "Solved", "Median Time (ms)", "Avg Nodes/sec"
    );
    println!("{}", "-".repeat(92));

    let group_defs = [
        ('A', "Group A — Tight bidding constraints"),
        ('B', "Group B — Standard bidding constraints"),
        ('C', "Group C — High-card / Slam / 3NT"),
        ('D', "Group D — Midgame (9 & 11 cards)"),
    ];

    for (code, label) in group_defs {
        let grp: Vec<&RowRecord> = records.iter().filter(|r| r.group == code).collect();
        let mut solved_times: Vec<f64> = grp
            .iter()
            .filter(|r| !r.aborted)
            .map(|r| r.elapsed_ms)
            .collect();
        let solved_count = solved_times.len();
        let total_count = grp.len();
        let med_str = match median(&mut solved_times) {
            Some(m) => format!("{:.2}", m),
            None => "n/a".to_string(),
        };
        let avg_nps = if !grp.is_empty() {
            grp.iter().map(|r| r.nps).sum::<f64>() / grp.len() as f64
        } else {
            0.0
        };

        println!(
            "{:<44} | {:>5}/{:<2} | {:>16} | {:>14}",
            label,
            solved_count,
            total_count,
            med_str,
            format_nps(avg_nps),
        );
    }

    let mut all_solved_times: Vec<f64> = records
        .iter()
        .filter(|r| !r.aborted)
        .map(|r| r.elapsed_ms)
        .collect();
    let all_solved = all_solved_times.len();
    let all_med_str = match median(&mut all_solved_times) {
        Some(m) => format!("{:.2}", m),
        None => "n/a".to_string(),
    };
    let all_avg_nps = records.iter().map(|r| r.nps).sum::<f64>() / records.len() as f64;

    println!("{}", "-".repeat(92));
    println!(
        "{:<44} | {:>4}/{:<3} | {:>16} | {:>14}",
        "Overall (All 20 Deals)",
        all_solved,
        records.len(),
        all_med_str,
        format_nps(all_avg_nps),
    );
}
