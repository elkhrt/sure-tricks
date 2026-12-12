use crate::solver::{SolveConfig, Solver};
use crate::state::RootContext;
use crate::types::{parse_hand, Card, DealProblem, Player, Suit, SuitMask};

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

fn enumerate_concrete_layouts(problem: &DealProblem) -> Vec<ConcreteLayout> {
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
        out: &mut Vec<ConcreteLayout>,
    ) {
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
            dfs(idx + 1, need_e - 1, floating_cards, east, west, problem, out);
            east[s] &= !bit;
        }
        if rem > need_e {
            west[s] |= bit;
            dfs(idx + 1, need_e, floating_cards, east, west, problem, out);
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
        let mut moves = Vec::new();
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

        let mut moves = Vec::new();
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

/// Independent brute-force belief-state oracle computing exact Sure Tricks directly over
/// the explicit set of all consistent concrete `(east_hand, west_hand)` layouts.
pub fn oracle_sure_tricks(problem: &DealProblem) -> u8 {
    let layouts = enumerate_concrete_layouts(problem);
    assert!(
        !layouts.is_empty(),
        "oracle_sure_tricks called on problem with no valid concrete layouts"
    );
    let cards_per_hand = problem.cards_per_hand();
    let root = OracleState {
        north: problem.north,
        south: problem.south,
        lead: problem.lead,
        trick_cards: [Card(0); 4],
        trick_len: 0,
        tricks_ns: 0,
        tricks_played: 0,
    };
    oracle_minimax(&root, &layouts, problem.trump, cards_per_hand, 0, cards_per_hand)
}

fn assert_matches_oracle(problem: &DealProblem, label: &str) {
    let expected = oracle_sure_tricks(problem);
    let (ctx, state) = RootContext::build(problem)
        .unwrap_or_else(|e| panic!("[{}] RootContext::build failed: {}", label, e));

    // Test with QuickTricks OFF
    let mut solver_no_qt = Solver::new(SolveConfig {
        tt_mb: 1,
        max_nodes: None,
        use_quick_tricks: false,
        use_dd_upper_bound: true,
    });
    let res_no_qt = solver_no_qt.solve(&state, &ctx);
    assert!(!res_no_qt.aborted, "[{}] solver_no_qt aborted", label);
    assert_eq!(
        res_no_qt.sure_tricks, expected,
        "[{}] mismatch (use_quick_tricks=false): solver={} (best_move={:?}) oracle={}",
        label, res_no_qt.sure_tricks, res_no_qt.best_move, expected
    );
    assert!(
        res_no_qt.best_move.is_some(),
        "[{}] best_move should be Some (use_quick_tricks=false)",
        label
    );

    // Test with QuickTricks ON
    let mut solver_qt = Solver::new(SolveConfig {
        tt_mb: 1,
        max_nodes: None,
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let res_qt = solver_qt.solve(&state, &ctx);
    assert!(!res_qt.aborted, "[{}] solver_qt aborted", label);
    assert_eq!(
        res_qt.sure_tricks, expected,
        "[{}] mismatch (use_quick_tricks=true): solver={} oracle={}",
        label, res_qt.sure_tricks, expected
    );
    assert!(
        res_qt.best_move.is_some(),
        "[{}] best_move should be Some (use_quick_tricks=true)",
        label
    );

    // Verify the returned best_move actually achieves the promised bound!
    let bm = res_qt.best_move.unwrap();
    let next_state = state
        .apply_move(&ctx, bm)
        .unwrap_or_else(|| panic!("[{}] returned illegal best_move {}", label, bm));
    let mut verify_solver = Solver::new(SolveConfig {
        tt_mb: 1,
        max_nodes: None,
        use_quick_tricks: true,
        use_dd_upper_bound: false,
    });
    if state.current_player().is_declarer_side() {
        let (ok, _) = verify_solver.can_make(&next_state, &ctx, expected);
        assert!(
            ok,
            "[{}] declarer best_move {} failed to guarantee {}",
            label, bm, expected
        );
    } else if expected < problem.cards_per_hand() {
        let (ok, _) = verify_solver.can_make(&next_state, &ctx, expected + 1);
        assert!(
            !ok,
            "[{}] defender best_move {} failed to hold declarer to <= {}",
            label, bm, expected
        );
    }
}

#[test]
fn test_classic_nt_and_trump_endgames() {
    // 1. 3-card NT: North has AK2 spades, South has Q3 spades + 2 hearts; Opp has JT4 spades + AKQ hearts
    let p1 = DealProblem {
        north: parse_hand("AK2...").unwrap(),
        south: parse_hand("Q3.2..").unwrap(),
        opp_cards: parse_hand("JT4.AKQ..").unwrap(),
        trump: None,
        lead: Player::North,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    assert_matches_oracle(&p1, "3-card NT cashout");
    // North leads ♠2 to ♠Q, South returns ♠3 to ♠K, North cashes ♠A -> 3 sure tricks!
    assert_eq!(oracle_sure_tricks(&p1), 3);

    // 2. 4-card NT finesse vs safety play
    let p2 = DealProblem {
        north: parse_hand("AQ2.A..").unwrap(),
        south: parse_hand("43.K2..").unwrap(),
        opp_cards: parse_hand("KJ98.QJ98..").unwrap(),
        trump: None,
        lead: Player::South,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    assert_matches_oracle(&p2, "4-card NT finesse");

    // 3. 4-card trump endgame with trump control
    let p3 = DealProblem {
        north: parse_hand("AK.A2..").unwrap(),
        south: parse_hand("Q2.K3..").unwrap(),
        opp_cards: parse_hand("JT98.QJ98..").unwrap(),
        trump: Some(Suit::Spades),
        lead: Player::North,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    assert_matches_oracle(&p3, "4-card trump endgame");
}

#[test]
fn test_pinned_cards_change_sure_tricks() {
    // 3-card NT: N: AQ.2.., S: 43.A.., Opp: K9.KQ87..
    // Without pins, SK can be in West -> South leading spade loses to K if N finesses, or cash A = 2 tricks.
    // If SK is pinned to West, South leads spade and finesses Q -> 3 tricks!
    let base = DealProblem {
        north: parse_hand("AQ.2..").unwrap(),
        south: parse_hand("43.A..").unwrap(),
        opp_cards: parse_hand("K9.KQ87..").unwrap(),
        trump: None,
        lead: Player::South,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    assert_matches_oracle(&base, "pinned base");

    let mut pin_w = base.clone();
    pin_w.pinned_west = parse_hand("K...").unwrap();
    assert_matches_oracle(&pin_w, "pinned K in West");
    assert_eq!(oracle_sure_tricks(&pin_w), 3);

    let mut pin_e = base.clone();
    pin_e.pinned_east = parse_hand("K...").unwrap();
    assert_matches_oracle(&pin_e, "pinned K in East");
    assert_eq!(oracle_sure_tricks(&pin_e), 2);
}

#[test]
fn test_shape_constraints() {
    // 4-card trump (Spades): N: AK32..., S: 54.A2.., Opp: QJT9.K3.A2.
    // If East is known to have [2, 1, 1, 0], trumps split 2-2!
    let mut p = DealProblem {
        north: parse_hand("AK32...").unwrap(),
        south: parse_hand("54.A2..").unwrap(),
        opp_cards: parse_hand("QJT9.K3.A2.").unwrap(),
        trump: Some(Suit::Spades),
        lead: Player::North,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    assert_matches_oracle(&p, "shape unconstrained");

    p.allowed_east_shapes = Some(vec![[2, 1, 1, 0]]);
    assert_matches_oracle(&p, "shape 2-2 trumps");
}

#[test]
fn test_defensive_ruffs_and_cross_ruffs() {
    // Defensive ruff: Hearts are trump. N leads SA, East can show out in spades and ruff!
    let p1 = DealProblem {
        north: parse_hand("AK.32..").unwrap(),
        south: parse_hand("43.A4..").unwrap(),
        opp_cards: parse_hand("QJ.KJT9.A2.").unwrap(),
        trump: Some(Suit::Hearts),
        lead: Player::North,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    assert_matches_oracle(&p1, "defensive ruff");

    // Cross-ruff potential: Clubs are trump, East leads!
    let p2 = DealProblem {
        north: parse_hand("A2..A2.").unwrap(),
        south: parse_hand(".A2..AK").unwrap(),
        opp_cards: parse_hand("K3.K3.K3.Q2").unwrap(),
        trump: Some(Suit::Clubs),
        lead: Player::East,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    assert_matches_oracle(&p2, "defensive cross-ruff");
}

/// Deterministic Xorshift64 PRNG for reproducible fuzz testing.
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

#[test]
fn test_fuzz_random_3_and_4_card_deals_against_oracle() {
    let mut rng = Rng(0xC0FF_EE12_3456_789Au64);
    let mut tested = 0usize;

    // Test 80 deterministic random deals (mix of 3-card and 4-card, NT/trump, pins, shapes, HCP).
    for trial in 0..200 {
        if tested >= 80 {
            break;
        }
        let n_cards = if trial % 2 == 0 { 3 } else { 4 };

        // Pick 4 * n_cards distinct cards from a compact deck (2..4 suits, higher chance of honors).
        let mut deck: Vec<Card> = Vec::with_capacity(52);
        let num_suits = if rng.gen_range(4) == 0 { 2 } else if rng.gen_range(2) == 0 { 3 } else { 4 };
        for s in 0..num_suits {
            // Include all 4 honors + 5 spots per active suit so HCP constraints are rich.
            for &r in &[12u8, 11, 10, 9, 8, 7, 6, 5, 4] {
                deck.push(Card::new(Suit::from_usize(s), r));
            }
        }
        if deck.len() < 4 * n_cards {
            continue;
        }

        // Fisher-Yates shuffle prefix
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

        // Random trump (50% NT, 50% one of active suits)
        let trump = if rng.gen_range(2) == 0 {
            None
        } else {
            Some(Suit::from_usize(rng.gen_range(num_suits)))
        };

        // Random lead among all 4 players
        let lead = Player::from_usize(rng.gen_range(4));

        // Optional random pins consistent with (true_east, true_west)
        let mut pinned_east = [0u16; 4];
        let mut pinned_west = [0u16; 4];
        if rng.gen_range(3) == 0 {
            let c = deck[2 * n_cards]; // guaranteed in true_east
            pinned_east[c.suit_idx()] |= c.bit();
        }
        if rng.gen_range(3) == 0 {
            let c = deck[3 * n_cards]; // guaranteed in true_west
            pinned_west[c.suit_idx()] |= c.bit();
        }

        // Optional shape constraint containing true_east's shape (plus maybe 1-2 neighbors)
        let true_shape = [
            true_east[0].count_ones() as u8,
            true_east[1].count_ones() as u8,
            true_east[2].count_ones() as u8,
            true_east[3].count_ones() as u8,
        ];
        let allowed_east_shapes = if rng.gen_range(3) == 0 {
            let mut shapes = vec![true_shape];
            // Add a couple of mutated shapes if valid
            for s1 in 0..4 {
                for s2 in 0..4 {
                    if s1 != s2 && true_shape[s1] > 0 && rng.gen_range(4) == 0 {
                        let mut alt = true_shape;
                        alt[s1] -= 1;
                        alt[s2] += 1;
                        if alt[s2] <= opp_cards[s2].count_ones() as u8 && !shapes.contains(&alt) {
                            shapes.push(alt);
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
            trump,
            lead,
            pinned_east,
            pinned_west,
            allowed_east_shapes,
        };

        let label = format!("fuzz_trial_{}_n{}", trial, n_cards);
        assert_matches_oracle(&problem, &label);
        tested += 1;
    }

    assert_eq!(tested, 80);
}
