use std::time::Instant;

use sure_tricks_engine::types::SuitMask;
use sure_tricks_engine::{Card, DealProblem, Player, RootContext, SolveConfig, Solver, Suit};

// ============================================================================
// Self-contained independent brute-force concrete-layout belief-state oracle
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct ConcreteLayout {
    east: [SuitMask; 4],
    west: [SuitMask; 4],
}

#[derive(Copy, Clone, Debug)]
struct OracleState {
    north: [SuitMask; 4],
    south: [SuitMask; 4],
    lead: Player,
    trick_cards: [Card; 4],
    trick_len: u8,
    tricks_ns: u8,
    tricks_played: u8,
}

#[inline]
fn oracle_trick_winner(lead: Player, cards: &[Card; 4], trump: Option<Suit>) -> Player {
    let led_suit = cards[0].suit();
    let mut best_offset = 0usize;
    let mut best_card = cards[0];
    for i in 1..4 {
        let c = cards[i];
        let wins = if Some(c.suit()) == trump {
            if Some(best_card.suit()) == trump {
                c.rank() > best_card.rank()
            } else {
                true
            }
        } else if Some(best_card.suit()) == trump {
            false
        } else {
            c.suit() == led_suit && c.rank() > best_card.rank()
        };
        if wins {
            best_offset = i;
            best_card = c;
        }
    }
    Player::from_usize(lead.index() + best_offset)
}

fn enumerate_concrete_layouts(problem: &DealProblem, limit: Option<usize>) -> Vec<ConcreteLayout> {
    let cards_per_hand = problem.cards_per_hand() as usize;
    let mut floating_cards: Vec<Card> = Vec::new();
    for s in 0..4 {
        let fl = problem.opp_cards[s] & !(problem.pinned_east[s] | problem.pinned_west[s]);
        for r in 0..13u8 {
            if (fl & (1u16 << r)) != 0 {
                floating_cards.push(Card::new(Suit::from_usize(s), r));
            }
        }
    }

    let pinned_e_count: usize = problem
        .pinned_east
        .iter()
        .map(|m| m.count_ones() as usize)
        .sum();
    if pinned_e_count > cards_per_hand {
        return Vec::new();
    }
    let need_from_float = cards_per_hand - pinned_e_count;
    let total_float = floating_cards.len();
    if need_from_float > total_float {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut east = problem.pinned_east;
    let mut west = problem.pinned_west;

    fn dfs(
        idx: usize,
        need_e: usize,
        floating_cards: &[Card],
        east: &mut [SuitMask; 4],
        west: &mut [SuitMask; 4],
        problem: &DealProblem,
        limit: Option<usize>,
        out: &mut Vec<ConcreteLayout>,
    ) {
        if let Some(lim) = limit {
            if out.len() > lim {
                return;
            }
        }
        let rem = floating_cards.len() - idx;
        if need_e > rem {
            return;
        }
        if idx == floating_cards.len() {
            if need_e != 0 {
                return;
            }
            if let Some(ref allowed) = problem.allowed_east_shapes {
                let shape = [
                    east[0].count_ones() as u8,
                    east[1].count_ones() as u8,
                    east[2].count_ones() as u8,
                    east[3].count_ones() as u8,
                ];
                if !allowed.contains(&shape) {
                    return;
                }
            }
            out.push(ConcreteLayout {
                east: *east,
                west: *west,
            });
            return;
        }

        let card = floating_cards[idx];
        let s = card.suit_idx();
        let bit = card.bit();

        if need_e > 0 {
            east[s] |= bit;
            dfs(
                idx + 1,
                need_e - 1,
                floating_cards,
                east,
                west,
                problem,
                limit,
                out,
            );
            east[s] &= !bit;
        }
        if rem > need_e {
            west[s] |= bit;
            dfs(
                idx + 1,
                need_e,
                floating_cards,
                east,
                west,
                problem,
                limit,
                out,
            );
            west[s] &= !bit;
        }
    }

    dfs(
        0,
        need_from_float,
        &floating_cards,
        &mut east,
        &mut west,
        problem,
        limit,
        &mut out,
    );
    out
}

fn oracle_advance_trick(st: &OracleState, card: Card, trump: Option<Suit>) -> OracleState {
    let mut next = *st;
    next.trick_cards[next.trick_len as usize] = card;
    next.trick_len += 1;
    if next.trick_len == 4 {
        let winner = oracle_trick_winner(next.lead, &next.trick_cards, trump);
        next.lead = winner;
        next.trick_len = 0;
        next.tricks_played += 1;
        if winner.is_declarer_side() {
            next.tricks_ns += 1;
        }
    }
    next
}

/// Applies a single card play to `(st, layouts)` in the oracle belief state.
/// Returns `None` if the play is illegal or inconsistent with all layouts.
fn oracle_apply_move(
    st: &OracleState,
    layouts: &[ConcreteLayout],
    card: Card,
    trump: Option<Suit>,
) -> Option<(OracleState, Vec<ConcreteLayout>)> {
    let player = Player::from_usize(st.lead.index() + st.trick_len as usize);
    let led_suit = if st.trick_len == 0 {
        None
    } else {
        Some(st.trick_cards[0].suit())
    };
    let cs = card.suit_idx();
    let cbit = card.bit();

    if player.is_declarer_side() {
        let hand = if player == Player::North {
            st.north
        } else {
            st.south
        };
        if (hand[cs] & cbit) == 0 {
            return None;
        }
        if let Some(ls) = led_suit {
            let lsi = ls.index();
            if cs != lsi && hand[lsi] != 0 {
                return None;
            }
        }
        let mut next_st = oracle_advance_trick(st, card, trump);
        if player == Player::North {
            next_st.north[cs] &= !cbit;
        } else {
            next_st.south[cs] &= !cbit;
        }
        Some((next_st, layouts.to_vec()))
    } else {
        let mut next_layouts = Vec::with_capacity(layouts.len());
        for l in layouts {
            let hand = if player == Player::East {
                &l.east
            } else {
                &l.west
            };
            if (hand[cs] & cbit) == 0 {
                continue;
            }
            if let Some(ls) = led_suit {
                let lsi = ls.index();
                if cs != lsi && hand[lsi] != 0 {
                    continue;
                }
            }
            let mut nl = *l;
            if player == Player::East {
                nl.east[cs] &= !cbit;
            } else {
                nl.west[cs] &= !cbit;
            }
            next_layouts.push(nl);
        }
        if next_layouts.is_empty() {
            return None;
        }
        let next_st = oracle_advance_trick(st, card, trump);
        Some((next_st, next_layouts))
    }
}

fn oracle_minimax(
    st: &OracleState,
    layouts: &[ConcreteLayout],
    trump: Option<Suit>,
    cards_per_hand: u8,
    mut alpha: u8,
    mut beta: u8,
) -> u8 {
    if st.tricks_played == cards_per_hand {
        return st.tricks_ns;
    }
    let rem = cards_per_hand - st.tricks_played;
    if st.tricks_ns >= beta {
        return st.tricks_ns;
    }
    if st.tricks_ns + rem <= alpha {
        return st.tricks_ns + rem;
    }

    let player = Player::from_usize(st.lead.index() + st.trick_len as usize);
    let led_suit = if st.trick_len == 0 {
        None
    } else {
        Some(st.trick_cards[0].suit())
    };

    if player.is_declarer_side() {
        let hand = if player == Player::North {
            st.north
        } else {
            st.south
        };
        let mut moves = Vec::with_capacity(13);
        if let Some(ls) = led_suit {
            let mask = hand[ls.index()];
            if mask != 0 {
                for r in (0..13u8).rev() {
                    if (mask & (1u16 << r)) != 0 {
                        moves.push(Card::new(ls, r));
                    }
                }
            }
        }
        if moves.is_empty() {
            for s in 0..4 {
                let mask = hand[s];
                for r in (0..13u8).rev() {
                    if (mask & (1u16 << r)) != 0 {
                        moves.push(Card::new(Suit::from_usize(s), r));
                    }
                }
            }
        }

        let mut best = 0u8;
        for c in moves {
            let mut next_st = oracle_advance_trick(st, c, trump);
            if player == Player::North {
                next_st.north[c.suit_idx()] &= !c.bit();
            } else {
                next_st.south[c.suit_idx()] &= !c.bit();
            }
            let v = oracle_minimax(&next_st, layouts, trump, cards_per_hand, alpha, beta);
            if v > best {
                best = v;
            }
            if best > alpha {
                alpha = best;
            }
            if alpha >= beta {
                break;
            }
        }
        best
    } else {
        // Defender (MIN node): collect all cards legal in at least one consistent layout.
        let mut legal_mask = [0u16; 4];
        for l in layouts {
            let hand = if player == Player::East {
                &l.east
            } else {
                &l.west
            };
            if let Some(ls) = led_suit {
                let lsi = ls.index();
                if hand[lsi] != 0 {
                    legal_mask[lsi] |= hand[lsi];
                    continue;
                }
            }
            for s in 0..4 {
                legal_mask[s] |= hand[s];
            }
        }

        let mut moves = Vec::with_capacity(26);
        for s in 0..4 {
            let m = legal_mask[s];
            for r in (0..13u8).rev() {
                if (m & (1u16 << r)) != 0 {
                    moves.push(Card::new(Suit::from_usize(s), r));
                }
            }
        }

        let mut best = cards_per_hand;
        let mut next_layouts = Vec::with_capacity(layouts.len());
        for c in moves {
            let cs = c.suit_idx();
            let cbit = c.bit();
            next_layouts.clear();
            for l in layouts {
                let hand = if player == Player::East {
                    &l.east
                } else {
                    &l.west
                };
                if (hand[cs] & cbit) == 0 {
                    continue;
                }
                if let Some(ls) = led_suit {
                    let lsi = ls.index();
                    if cs != lsi && hand[lsi] != 0 {
                        continue;
                    }
                }
                let mut nl = *l;
                if player == Player::East {
                    nl.east[cs] &= !cbit;
                } else {
                    nl.west[cs] &= !cbit;
                }
                next_layouts.push(nl);
            }
            debug_assert!(!next_layouts.is_empty());

            let next_st = oracle_advance_trick(st, c, trump);
            let v = oracle_minimax(&next_st, &next_layouts, trump, cards_per_hand, alpha, beta);
            if v < best {
                best = v;
            }
            if best < beta {
                beta = best;
            }
            if alpha >= beta {
                break;
            }
        }
        best
    }
}

fn oracle_root_state(problem: &DealProblem) -> OracleState {
    OracleState {
        north: problem.north,
        south: problem.south,
        lead: problem.lead,
        trick_cards: [Card(0); 4],
        trick_len: 0,
        tricks_ns: 0,
        tricks_played: 0,
    }
}

// ============================================================================
// Deterministic PRNG & diverse deal generator
// ============================================================================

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

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

struct GeneratedDeal {
    problem: DealProblem,
    true_east: [SuitMask; 4],
    true_west: [SuitMask; 4],
}

fn format_hand(hand: &[SuitMask; 4]) -> String {
    const RANKS: [char; 13] = [
        '2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A',
    ];
    let mut parts = Vec::with_capacity(4);
    for s in 0..4 {
        let mut str_s = String::new();
        for r in (0..13usize).rev() {
            if (hand[s] & (1u16 << r)) != 0 {
                str_s.push(RANKS[r]);
            }
        }
        parts.push(str_s);
    }
    parts.join(".")
}

fn format_deal(d: &DealProblem, true_e: &[SuitMask; 4], true_w: &[SuitMask; 4]) -> String {
    format!(
        "N={} S={} Opp={} (trueE={} trueW={}) trump={:?} lead={:?} pinE={} pinW={} shapes={:?}",
        format_hand(&d.north),
        format_hand(&d.south),
        format_hand(&d.opp_cards),
        format_hand(true_e),
        format_hand(true_w),
        d.trump,
        d.lead,
        format_hand(&d.pinned_east),
        format_hand(&d.pinned_west),
        d.allowed_east_shapes
    )
}

fn hand_shape(hand: &[SuitMask; 4]) -> [u8; 4] {
    [
        hand[0].count_ones() as u8,
        hand[1].count_ones() as u8,
        hand[2].count_ones() as u8,
        hand[3].count_ones() as u8,
    ]
}

fn enumerate_possible_shapes(opp_cards: &[SuitMask; 4], n_cards: u8) -> Vec<[u8; 4]> {
    let c = [
        opp_cards[0].count_ones() as u8,
        opp_cards[1].count_ones() as u8,
        opp_cards[2].count_ones() as u8,
        opp_cards[3].count_ones() as u8,
    ];
    let mut out = Vec::new();
    for l0 in 0..=c[0].min(n_cards) {
        let rem1 = n_cards - l0;
        for l1 in 0..=c[1].min(rem1) {
            let rem2 = rem1 - l1;
            for l2 in 0..=c[2].min(rem2) {
                let l3 = rem2 - l2;
                if l3 <= c[3] {
                    out.push([l0, l1, l2, l3]);
                }
            }
        }
    }
    out
}

/// Generates a rich, diverse randomized `DealProblem` of `n_cards` per hand,
/// together with a guaranteed-valid concrete witness `(true_east, true_west)`.
fn generate_deal(rng: &mut Rng, n_cards: usize, prefer_tight: bool) -> GeneratedDeal {
    // Choose a deck profile to vary suit density, voids, and honor concentration.
    let profile = rng.gen_range(5);
    let mut deck: Vec<Card> = Vec::with_capacity(52);

    match profile {
        0 => {
            // Full 52-card deck
            for s in 0..4 {
                for r in 0..13u8 {
                    deck.push(Card::new(Suit::from_usize(s), r));
                }
            }
        }
        1 => {
            // Honor-heavy 4-suit deck (4 honors + 6 spots per suit = 40 cards)
            for s in 0..4 {
                for r in 3..13u8 {
                    deck.push(Card::new(Suit::from_usize(s), r));
                }
            }
        }
        2 => {
            // 3-suit deck (guaranteed void in 1 random suit -> cross-ruffs!)
            let void_suit = rng.gen_range(4);
            for s in 0..4 {
                if s == void_suit {
                    continue;
                }
                for r in 0..13u8 {
                    deck.push(Card::new(Suit::from_usize(s), r));
                }
            }
        }
        3 if 4 * n_cards <= 26 => {
            // 2-suit deck (void in 2 random suits -> extreme cross-ruff / trump battles!)
            let mut suits = [0usize, 1, 2, 3];
            rng.shuffle(&mut suits);
            for &s in &suits[0..2] {
                for r in 0..13u8 {
                    deck.push(Card::new(Suit::from_usize(s), r));
                }
            }
        }
        _ => {
            // Compact high-honor deck (all 4 suits, top 8-9 ranks)
            let min_r = if 4 * n_cards <= 32 { 5u8 } else { 3u8 };
            for s in 0..4 {
                for r in min_r..13u8 {
                    deck.push(Card::new(Suit::from_usize(s), r));
                }
            }
        }
    }

    // Shuffle prefix of length 4 * n_cards
    for i in 0..(4 * n_cards) {
        let j = i + rng.gen_range(deck.len() - i);
        deck.swap(i, j);
    }

    let mut north = [0u16; 4];
    let mut south = [0u16; 4];
    let mut true_east = [0u16; 4];
    let mut true_west = [0u16; 4];

    for i in 0..n_cards {
        let c = deck[i];
        north[c.suit_idx()] |= c.bit();
    }
    for i in n_cards..(2 * n_cards) {
        let c = deck[i];
        south[c.suit_idx()] |= c.bit();
    }
    for i in (2 * n_cards)..(3 * n_cards) {
        let c = deck[i];
        true_east[c.suit_idx()] |= c.bit();
    }
    for i in (3 * n_cards)..(4 * n_cards) {
        let c = deck[i];
        true_west[c.suit_idx()] |= c.bit();
    }

    let mut opp_cards = [0u16; 4];
    for s in 0..4 {
        opp_cards[s] = true_east[s] | true_west[s];
    }

    // Mix of NT and all 4 trump suits
    let trump = match rng.gen_range(6) {
        0 | 1 => None,
        2 => Some(Suit::Spades),
        3 => Some(Suit::Hearts),
        4 => Some(Suit::Diamonds),
        _ => Some(Suit::Clubs),
    };

    // All 4 opening leads
    let lead = Player::from_usize(rng.gen_range(4));

    // Pinned cards: 0..=4 cards split randomly between East and West
    let mut pinned_east = [0u16; 4];
    let mut pinned_west = [0u16; 4];
    let max_pins = 4.min(2 * n_cards - 1);
    let num_pins = if prefer_tight {
        1 + rng.gen_range(max_pins) // 1..=max_pins
    } else {
        rng.gen_range(max_pins + 1) // 0..=max_pins
    };

    let mut east_cards: Vec<Card> = deck[(2 * n_cards)..(3 * n_cards)].to_vec();
    let mut west_cards: Vec<Card> = deck[(3 * n_cards)..(4 * n_cards)].to_vec();
    rng.shuffle(&mut east_cards);
    rng.shuffle(&mut west_cards);
    let mut ei = 0usize;
    let mut wi = 0usize;
    for _ in 0..num_pins {
        let pick_e = if ei >= east_cards.len() {
            false
        } else if wi >= west_cards.len() {
            true
        } else {
            rng.gen_range(2) == 0
        };
        if pick_e {
            let c = east_cards[ei];
            ei += 1;
            pinned_east[c.suit_idx()] |= c.bit();
        } else {
            let c = west_cards[wi];
            wi += 1;
            pinned_west[c.suit_idx()] |= c.bit();
        }
    }

    // Random shape subset (keeping 1..=N shapes, including void-heavy shapes)
    let true_shape = hand_shape(&true_east);
    let allowed_east_shapes = {
        let mode = rng.gen_range(if prefer_tight { 3 } else { 4 });
        if mode == 0 {
            None
        } else {
            let mut all_shapes = enumerate_possible_shapes(&opp_cards, n_cards as u8);
            // Filter to shapes not trivially conflicting with pins
            let pe_c = hand_shape(&pinned_east);
            let pw_c = hand_shape(&pinned_west);
            let opp_c = hand_shape(&opp_cards);
            all_shapes.retain(|sh| {
                (0..4).all(|s| sh[s] >= pe_c[s] && sh[s] <= opp_c[s] - pw_c[s])
            });
            all_shapes.retain(|sh| *sh != true_shape);
            rng.shuffle(&mut all_shapes);

            // Optionally prioritize void-heavy shapes
            if rng.gen_range(3) == 0 {
                all_shapes.sort_by_key(|sh| {
                    let voids = sh.iter().filter(|&&x| x == 0).count();
                    std::cmp::Reverse(voids)
                });
            }

            let keep_extra = if all_shapes.is_empty() {
                0
            } else if mode == 1 {
                // Tight: 1..=3 shapes total
                rng.gen_range(3.min(all_shapes.len() + 1))
            } else {
                // Broader subset: 1..=N shapes
                let cap = all_shapes.len().min(if prefer_tight { 6 } else { 12 });
                rng.gen_range(cap + 1)
            };

            let mut chosen = Vec::with_capacity(1 + keep_extra);
            chosen.push(true_shape);
            chosen.extend_from_slice(&all_shapes[..keep_extra]);
            Some(chosen)
        }
    };

    let problem = DealProblem {
        north,
        south,
        opp_cards,
        trump,
        lead,
        pinned_east,
        pinned_west,
        allowed_east_shapes,
    };

    GeneratedDeal {
        problem,
        true_east,
        true_west,
    }
}

/// Verifies both `use_quick_tricks = false` and `use_quick_tricks = true` against the
/// exact brute-force oracle from an arbitrary `(state, oracle_st, layouts)` position,
/// AND verifies that returned `best_move`s are sound against the oracle itself!
fn verify_position_against_oracle(
    state: &sure_tricks_engine::State,
    ctx: &RootContext,
    oracle_st: &OracleState,
    layouts: &[ConcreteLayout],
    solver_no_qt: &mut Solver,
    solver_qt: &mut Solver,
    label: &str,
) {
    let cards_per_hand = ctx.cards_per_hand;
    let expected = oracle_minimax(oracle_st, layouts, ctx.trump, cards_per_hand, 0, cards_per_hand);

    // 1. Solver with QuickTricks OFF
    solver_no_qt.clear();
    let res_no_qt = solver_no_qt.solve(state, ctx);
    assert!(!res_no_qt.aborted, "[{}] solver_no_qt aborted", label);
    assert_eq!(
        res_no_qt.sure_tricks, expected,
        "[{}] MISMATCH (use_quick_tricks=false): solver={} (best_move={:?}), oracle={}",
        label, res_no_qt.sure_tricks, res_no_qt.best_move, expected
    );
    let bm_no_qt = res_no_qt
        .best_move
        .unwrap_or_else(|| panic!("[{}] solver_no_qt returned best_move=None", label));

    // 2. Solver with QuickTricks ON
    solver_qt.clear();
    let res_qt = solver_qt.solve(state, ctx);
    assert!(!res_qt.aborted, "[{}] solver_qt aborted", label);
    assert_eq!(
        res_qt.sure_tricks, expected,
        "[{}] MISMATCH (use_quick_tricks=true): solver={} (best_move={:?}), oracle={}",
        label, res_qt.sure_tricks, res_qt.best_move, expected
    );
    let bm_qt = res_qt
        .best_move
        .unwrap_or_else(|| panic!("[{}] solver_qt returned best_move=None", label));

    // 3. Verify best_move soundness directly via the independent oracle AND state.apply_move
    let is_declarer = state.current_player().is_declarer_side();
    for (tag, bm) in [("no_qt", bm_no_qt), ("qt", bm_qt)] {
        assert!(
            state.apply_move(ctx, bm).is_some(),
            "[{}] ({}) returned illegal best_move {} according to state.apply_move",
            label,
            tag,
            bm
        );
        let (next_ost, next_layouts) = oracle_apply_move(oracle_st, layouts, bm, ctx.trump)
            .unwrap_or_else(|| {
                panic!(
                    "[{}] ({}) returned best_move {} illegal in oracle belief state!",
                    label, tag, bm
                )
            });
        let child_val = oracle_minimax(
            &next_ost,
            &next_layouts,
            ctx.trump,
            cards_per_hand,
            0,
            cards_per_hand,
        );
        if is_declarer {
            assert_eq!(
                child_val, expected,
                "[{}] ({}) declarer best_move {} achieves {} != oracle {}",
                label, tag, bm, child_val, expected
            );
        } else {
            assert!(
                child_val <= expected,
                "[{}] ({}) defender best_move {} allows {} > oracle {}",
                label, tag, bm, child_val, expected
            );
        }
    }
}

// ============================================================================
// Test 1: 1,000 diverse deals (400x3, 450x4, 150x5) vs brute-force oracle
// ============================================================================

#[test]
fn fuzz_1000_deals_against_brute_force_oracle() {
    let t0 = Instant::now();
    const SEED: u64 = 0x5045_5246_2026_0001u64;
    let mut rng = Rng(SEED);

    let mut solver_no_qt = Solver::new(SolveConfig {
        tt_mb: 2,
        max_nodes: None,
        use_quick_tricks: false,
        use_dd_upper_bound: true,
    });
    let mut solver_qt = Solver::new(SolveConfig {
        tt_mb: 2,
        max_nodes: None,
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });

    let targets = [(3usize, 400usize), (4usize, 450usize), (5usize, 150usize)];
    let mut total_tested = 0usize;
    let mut total_layouts_sum = 0usize;

    for (n_cards, count) in targets {
        let phase_t0 = Instant::now();
        let mut done = 0usize;
        let mut attempts = 0usize;
        let max_layouts = if n_cards == 5 { Some(150usize) } else { None };

        while done < count {
            attempts += 1;
            let deal = generate_deal(&mut rng, n_cards, n_cards == 5);
            let layouts = enumerate_concrete_layouts(&deal.problem, max_layouts);
            if layouts.is_empty() {
                continue;
            }
            if let Some(lim) = max_layouts {
                if layouts.len() > lim {
                    continue;
                }
            }

            let label = format!(
                "fuzz1000_seed={:#x}_n{}_idx{}_att{} | {}",
                SEED,
                n_cards,
                done,
                attempts,
                format_deal(&deal.problem, &deal.true_east, &deal.true_west)
            );
            let (ctx, state) = RootContext::build(&deal.problem)
                .unwrap_or_else(|e| panic!("[{}] RootContext::build failed: {}", label, e));
            let oracle_st = oracle_root_state(&deal.problem);

            verify_position_against_oracle(
                &state,
                &ctx,
                &oracle_st,
                &layouts,
                &mut solver_no_qt,
                &mut solver_qt,
                &label,
            );

            total_layouts_sum += layouts.len();
            done += 1;
            total_tested += 1;
        }

        println!(
            "[fuzz_1000] finished {} x {}-card deals in {:.2}s (attempts={})",
            count,
            n_cards,
            phase_t0.elapsed().as_secs_f64(),
            attempts
        );
    }

    assert_eq!(total_tested, 1000);
    println!(
        "[fuzz_1000] ALL {} deals PASSED in {:.2}s (avg layouts={:.1})",
        total_tested,
        t0.elapsed().as_secs_f64(),
        total_layouts_sum as f64 / total_tested as f64
    );
}

// ============================================================================
// Test 2: 200 random 4-card deals started mid-trick (after 1, 2, or 3 cards)
// ============================================================================

#[test]
fn fuzz_mid_trick_starts_against_oracle() {
    let t0 = Instant::now();
    const SEED: u64 = 0x5045_5246_2026_0002u64;
    let mut rng = Rng(SEED);

    let mut solver_no_qt = Solver::new(SolveConfig {
        tt_mb: 2,
        max_nodes: None,
        use_quick_tricks: false,
        use_dd_upper_bound: true,
    });
    let mut solver_qt = Solver::new(SolveConfig {
        tt_mb: 2,
        max_nodes: None,
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });

    let mut legal_buf = Vec::with_capacity(26);
    let mut tested = 0usize;

    for idx in 0..200 {
        let deal = generate_deal(&mut rng, 4, false);
        let mut layouts = enumerate_concrete_layouts(&deal.problem, None);
        assert!(!layouts.is_empty());

        let (ctx, mut state) = RootContext::build(&deal.problem).unwrap_or_else(|e| {
            panic!(
                "mid_trick idx={} RootContext::build failed: {} | {}",
                idx,
                e,
                format_deal(&deal.problem, &deal.true_east, &deal.true_west)
            )
        });
        let mut oracle_st = oracle_root_state(&deal.problem);

        // Play 1, 2, or 3 random legal cards to enter mid-trick!
        let plies = 1 + rng.gen_range(3);
        let mut played = Vec::with_capacity(plies);

        for ply in 0..plies {
            state.legal_moves_all(&ctx, &mut legal_buf);
            assert!(
                !legal_buf.is_empty(),
                "mid_trick idx={} ply={} had no legal moves",
                idx,
                ply
            );
            let chosen = legal_buf[rng.gen_range(legal_buf.len())];
            played.push(chosen);

            state = state.apply_move(&ctx, chosen).unwrap_or_else(|| {
                panic!(
                    "mid_trick idx={} ply={} legal_moves_all move {} failed apply_move",
                    idx, ply, chosen
                )
            });

            let (next_ost, next_layouts) = oracle_apply_move(&oracle_st, &layouts, chosen, ctx.trump)
                .unwrap_or_else(|| {
                    panic!(
                        "mid_trick idx={} ply={} solver-legal move {} was ILLEGAL in oracle! | {}",
                        idx,
                        ply,
                        chosen,
                        format_deal(&deal.problem, &deal.true_east, &deal.true_west)
                    )
                });
            oracle_st = next_ost;
            layouts = next_layouts;
        }

        assert_eq!(state.trick_len as usize, plies);
        assert_eq!(oracle_st.trick_len as usize, plies);

        let label = format!(
            "mid_trick_seed={:#x}_idx{}_plies{}_played={:?} | {}",
            SEED,
            idx,
            plies,
            played,
            format_deal(&deal.problem, &deal.true_east, &deal.true_west)
        );

        verify_position_against_oracle(
            &state,
            &ctx,
            &oracle_st,
            &layouts,
            &mut solver_no_qt,
            &mut solver_qt,
            &label,
        );
        tested += 1;
    }

    assert_eq!(tested, 200);
    println!(
        "[fuzz_mid_trick] ALL {} mid-trick 4-card deals PASSED in {:.2}s",
        tested,
        t0.elapsed().as_secs_f64()
    );
}

// ============================================================================
// Test 3: 300 randomized 6-card and 7-card deals — invariant checks
// ============================================================================

#[test]
fn fuzz_300_medium_deals_invariants() {
    let t0 = Instant::now();
    const SEED: u64 = 0x5045_5246_2026_0003u64;
    let mut rng = Rng(SEED);

    let mut solver_no_qt = Solver::new(SolveConfig {
        tt_mb: 8,
        max_nodes: None,
        use_quick_tricks: false,
        use_dd_upper_bound: true,
    });
    let mut solver_qt = Solver::new(SolveConfig {
        tt_mb: 8,
        max_nodes: None,
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });

    // 200 x 6-card deals + 100 x 7-card deals = 300 medium deals
    let plan = [(6usize, 200usize), (7usize, 100usize)];
    let mut total_tested = 0usize;
    let mut pin_tighten_count = 0usize;

    for (n_cards, count) in plan {
        let phase_t0 = Instant::now();

        for idx in 0..count {
            // For 7-card deals, prefer some pins/shapes constraints so solve times stay snappy
            let deal = generate_deal(&mut rng, n_cards, n_cards == 7);
            let label = format!(
                "medium_seed={:#x}_n{}_idx{} | {}",
                SEED,
                n_cards,
                idx,
                format_deal(&deal.problem, &deal.true_east, &deal.true_west)
            );

            let (ctx, state) = RootContext::build(&deal.problem)
                .unwrap_or_else(|e| panic!("[{}] RootContext::build failed: {}", label, e));

            // 1. QuickTricks soundness: QT ON == QT OFF
            solver_no_qt.clear();
            let res_no_qt = solver_no_qt.solve(&state, &ctx);
            assert!(!res_no_qt.aborted, "[{}] solver_no_qt aborted", label);

            solver_qt.clear();
            let res_qt = solver_qt.solve(&state, &ctx);
            assert!(!res_qt.aborted, "[{}] solver_qt aborted", label);

            assert_eq!(
                res_qt.sure_tricks, res_no_qt.sure_tricks,
                "[{}] QuickTricks MISMATCH: qt={} (bm={:?}) vs no_qt={} (bm={:?})",
                label,
                res_qt.sure_tricks,
                res_qt.best_move,
                res_no_qt.sure_tricks,
                res_no_qt.best_move
            );
            let orig_st = res_qt.sure_tricks;

            // 2. Monotonicity under constraint tightening:
            //    Pin one additional floating card from true_east to East.
            let mut tightened = deal.problem.clone();
            let mut floating_in_east = Vec::new();
            for s in 0..4 {
                let fl_e = deal.true_east[s] & !deal.problem.pinned_east[s];
                for r in 0..13u8 {
                    if (fl_e & (1u16 << r)) != 0 {
                        floating_in_east.push(Card::new(Suit::from_usize(s), r));
                    }
                }
            }

            let tighten_desc = if !floating_in_east.is_empty() {
                let c = floating_in_east[rng.gen_range(floating_in_east.len())];
                tightened.pinned_east[c.suit_idx()] |= c.bit();
                pin_tighten_count += 1;
                format!("pin_east({})", c)
            } else {
                "noop".to_string()
            };

            let (t_ctx, t_state) = RootContext::build(&tightened).unwrap_or_else(|e| {
                panic!(
                    "[{}] tightened ({}) RootContext::build failed: {}",
                    label, tighten_desc, e
                )
            });
            solver_qt.clear();
            let res_tight = solver_qt.solve(&t_state, &t_ctx);
            assert!(!res_tight.aborted, "[{}] tightened solver aborted", label);
            assert!(
                res_tight.sure_tricks >= orig_st,
                "[{}] MONOTONICITY VIOLATION ({}): tightened={} < original={}",
                label,
                tighten_desc,
                res_tight.sure_tricks,
                orig_st
            );

            // 3. Double-dummy upper bound: concrete witness (true_east, true_west)
            let mut dd_problem = deal.problem.clone();
            dd_problem.pinned_east = deal.true_east;
            dd_problem.pinned_west = deal.true_west;
            dd_problem.allowed_east_shapes = None;

            let (dd_ctx, dd_state) = RootContext::build(&dd_problem)
                .unwrap_or_else(|e| panic!("[{}] DD RootContext::build failed: {}", label, e));
            solver_qt.clear();
            let res_dd = solver_qt.solve(&dd_state, &dd_ctx);
            assert!(!res_dd.aborted, "[{}] DD solver aborted", label);
            assert!(
                res_dd.sure_tricks >= orig_st,
                "[{}] DD UPPER BOUND VIOLATION: dd_tricks={} < sure_tricks={}",
                label,
                res_dd.sure_tricks,
                orig_st
            );
            assert!(
                res_dd.sure_tricks >= res_tight.sure_tricks,
                "[{}] DD UPPER BOUND VIOLATION vs tightened: dd_tricks={} < tightened={}",
                label,
                res_dd.sure_tricks,
                res_tight.sure_tricks
            );

            total_tested += 1;
        }

        println!(
            "[fuzz_300_medium] finished {} x {}-card deals in {:.2}s",
            count,
            n_cards,
            phase_t0.elapsed().as_secs_f64()
        );
    }

    assert_eq!(total_tested, 300);
    println!(
        "[fuzz_300_medium] ALL {} medium deals PASSED in {:.2}s (pin_tighten={})",
        total_tested,
        t0.elapsed().as_secs_f64(),
        pin_tighten_count
    );
}
