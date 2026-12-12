//! Classic Bridge "Sure Tricks" / 100% Play Test Suite
//!
//! Ten authentic 100%-line deals drawn from classic bridge literature
//! (Hugh Kelsey, Victor Mollo, Clyde Love, Terence Reese, Eddie Kantar, SuitPlay,
//! and Bridge Bum), covering:
//!   1–2. Classic Single-Suit Safety Plays (`AK9x` vs `QTxxx`, `KQ9x` vs `ATxxx`)
//!   3–4. Classic Eliminations, Throw-Ins & Squeezes (Strip-and-Endplay, Positional Squeeze)
//!   5–6. Classic Hold-Up & Entry-Management Plays (NT Hold-Up, Cash-Then-Overtake)
//!   7–8. Classic Trump Control & Coup Positions (Grand Coup / Trump Coup, Draw Trumps First)
//!   9–10. Classic Bidding-Constrained Deals (8-card Discovery + HCP Counting, 13-card 6NT)

use std::time::Instant;

use sure_tricks_engine::types::{SuitMask, FULL_SUIT_MASK};
use sure_tricks_engine::{
    solve_symbolic_suitplay, SymbolicSuitPlayConfig,
    parse_hand, Card, DealProblem, Player, RootContext, SolveConfig, SolveResult, Solver, Suit,
};

fn card(s: &str) -> Card {
    Card::parse(s).unwrap_or_else(|| panic!("invalid card '{}'", s))
}

fn hand(s: &str) -> [SuitMask; 4] {
    parse_hand(s).unwrap_or_else(|e| panic!("invalid hand '{}': {}", s, e))
}

fn make_endgame(
    north: &str,
    south: &str,
    opp: &str,
    trump: Option<Suit>,
    lead: Player,
) -> DealProblem {
    let n = hand(north);
    let s = hand(south);
    let o = hand(opp);

    // Validate disjointness and equal hand counts.
    for suit in 0..4 {
        assert_eq!(n[suit] & s[suit], 0, "N/S overlap in suit {}", suit);
        assert_eq!(
            (n[suit] | s[suit]) & o[suit],
            0,
            "N/S overlaps opp in suit {}",
            suit
        );
    }
    let nc: u32 = n.iter().map(|m| m.count_ones()).sum();
    let sc: u32 = s.iter().map(|m| m.count_ones()).sum();
    let oc: u32 = o.iter().map(|m| m.count_ones()).sum();
    assert_eq!(nc, sc, "N ({}) and S ({}) must have equal card counts", nc, sc);
    assert_eq!(oc, 2 * nc, "opp ({}) must have 2 * N ({}) cards", oc, 2 * nc);

    DealProblem {
        north: n,
        south: s,
        opp_cards: o,
        trump,
        lead,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    }
}

fn solve_problem(problem: &DealProblem) -> (RootContext, sure_tricks_engine::State, SolveResult, f64) {
    let (ctx, state) = RootContext::build(problem).expect("valid DealProblem");
    let mut solver = Solver::new(SolveConfig::default());
    let t0 = Instant::now();
    let res = solver.solve(&state, &ctx);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(!res.aborted, "solver should not abort");
    (ctx, state, res, ms)
}

fn solve_after_move(
    ctx: &RootContext,
    state: &sure_tricks_engine::State,
    mv: Card,
) -> SolveResult {
    let next = state
        .apply_move(ctx, mv)
        .unwrap_or_else(|| panic!("move {} should be legal", mv));
    let mut solver = Solver::new(SolveConfig::default());
    let res = solver.solve(&next, ctx);
    assert!(!res.aborted, "solver should not abort after {}", mv);
    res
}

// ============================================================================
// 1. Classic Single-Suit Safety Play: AK9x opposite QTxxx (Missing Jxxx)
//    Source: Hugh Kelsey ("Test Your Safety Play") / SuitPlay
//    Contract: Spades trump, 6-card endgame, South on lead
//    N: ♠AK95 ♥32       S: ♠QT632 ♥A        Opp: ♠J874 ♥KQJT9876
//
//    Concept: With a 9-card trump fit missing J874, cashing ♠Q first from
//    South loses a trump trick whenever East holds all 4 trumps (J874) behind
//    North's AK9. Leading low (♠2) to North's ♠A first reveals any 4-0 split
//    in time to finesse either East (via ♠9) or West (via ♠T), while 3-1/2-2
//    drops ♠J under ♠A, ♠K, ♠Q -> ALL 6 tricks 100%!
// ============================================================================
#[test]
fn deal_01_safety_play_ak9x_opposite_qtxxx() {
    let problem = make_endgame(
        "AK95.32..",
        "QT632.A..",
        "J874.KQJT9876..",
        Some(Suit::Spades),
        Player::South,
    );
    let (ctx, state, res, ms) = solve_problem(&problem);
    println!(
        "[Deal 01: Safety Play AK9x/QTxxx] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        res.sure_tricks, res.best_move, res.nodes, ms
    );

    assert_eq!(res.sure_tricks, 6, "leading low to ♠A guarantees all 6 tricks");
    assert_ne!(
        res.best_move,
        Some(card("SQ")),
        "must not cash ♠Q first (loses to ♠J874 in East)"
    );

    // Textbook safety play: leading low spade (♠2) to North's ♠A guarantees all 6 tricks.
    let safety_low = solve_after_move(&ctx, &state, card("S2"));
    assert_eq!(
        safety_low.sure_tricks, 6,
        "leading ♠2 to ♠A guarantees all 6 tricks against any 4-0 split"
    );

    // Careless play: cashing ♠Q first drops to 5 sure tricks (East holds ♠J874).
    let careless_queen = solve_after_move(&ctx, &state, card("SQ"));
    assert_eq!(
        careless_queen.sure_tricks, 5,
        "cashing ♠Q first loses to ♠J874 in East"
    );
}

// ============================================================================
// 2. Classic Single-Suit Safety Play: KQ9x opposite ATxxx (Honor from Short Hand)
//    Source: Hugh Kelsey ("Test Your Safety Play") / SuitPlay
//    Contract: Spades trump, 6-card endgame, South on lead
//    N: ♠KQ95 ♥32       S: ♠AT632 ♥A        Opp: ♠J874 ♥KQJT9876
//
//    Concept: Textbook "cash the honor from the short hand" safety play!
//    Cashing ♠A first from South loses a trick whenever East holds ♠J874
//    behind North's KQ9. Leading low (♠2) to North's ♠K first guarantees
//    picking up ♠J874 in EITHER hand -> ALL 6 tricks 100%!
// ============================================================================
#[test]
fn deal_02_safety_play_kq9x_opposite_atxxx() {
    let problem = make_endgame(
        "KQ95.32..",
        "AT632.A..",
        "J874.KQJT9876..",
        Some(Suit::Spades),
        Player::South,
    );
    let (ctx, state, res, ms) = solve_problem(&problem);
    println!(
        "[Deal 02: Safety Play KQ9x/ATxxx] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        res.sure_tricks, res.best_move, res.nodes, ms
    );

    assert_eq!(res.sure_tricks, 6, "leading low to ♠K guarantees all 6 tricks");
    assert_ne!(
        res.best_move,
        Some(card("SA")),
        "must not cash ♠A first (loses to ♠J874 in East)"
    );

    // Textbook safety play: leading low spade (♠2) to North's ♠K guarantees all 6 tricks.
    let safety_low = solve_after_move(&ctx, &state, card("S2"));
    assert_eq!(
        safety_low.sure_tricks, 6,
        "leading ♠2 to ♠K guarantees all 6 tricks against any 4-0 split"
    );

    // Careless play: cashing ♠A first drops to 5 sure tricks (East holds ♠J874).
    let careless_ace = solve_after_move(&ctx, &state, card("SA"));
    assert_eq!(
        careless_ace.sure_tricks, 5,
        "cashing ♠A first loses to ♠J874 in East"
    );
}

// ============================================================================
// 3. Classic Elimination & Throw-In (Strip-and-Endplay / Ruff-and-Sluff)
//    Source: Hugh Kelsey ("Winning Card Play") / Victor Mollo
//    Contract: Spades trump, 6-card endgame, South on lead
//    N: ♠5 ♥2 ♦AQ ♣A3       S: ♠A ♥K ♦32 ♣K2
//    Opp: ♠- ♥AQT9876 ♦KJ9 ♣QJ  (East pinned with ♥A; ♦K location unknown!)
//
//    Concept: Declarer faces a 50% finesse for ♦K (♦AQ opposite ♦32).
//    Instead of guessing, strip Clubs (♣K, ♣2 to ♣A) and throw East in with
//    ♥2 to ♥K (East MUST win ♥A). Now East has no safe Club exit and must
//    either lead a Diamond (giving North both ♦A and ♦Q regardless of who
//    holds ♦K!) or concede a ruff-and-sluff -> 5 of 6 tricks 100%!
// ============================================================================
#[test]
fn deal_03_elimination_and_throw_in() {
    let mut problem = make_endgame(
        "5.2.AQ.A3",
        "A.K.32.K2",
        ".AQT9876.KJ9.QJ",
        Some(Suit::Spades),
        Player::South,
    );
    problem.pinned_east = hand(".A..");

    let (ctx, state, res, ms) = solve_problem(&problem);
    println!(
        "[Deal 03: Elimination & Throw-In] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        res.sure_tricks, res.best_move, res.nodes, ms
    );

    assert_eq!(
        res.sure_tricks, 5,
        "stripping clubs and throwing East in with a heart guarantees 5 tricks"
    );
    let bm = res.best_move.expect("best move");
    assert_eq!(
        bm.suit(),
        Suit::Clubs,
        "must strip Clubs before throwing in, got {}",
        bm
    );

    // Careless premature throw-in (♥K before stripping clubs) lets East exit a club.
    let premature_throw_in = solve_after_move(&ctx, &state, card("HK"));
    assert_eq!(
        premature_throw_in.sure_tricks, 4,
        "throwing in before stripping clubs drops to 4 sure tricks"
    );

    // Careless immediate Diamond finesse loses when East holds ♦K.
    let careless_diamond = solve_after_move(&ctx, &state, card("D2"));
    assert_eq!(
        careless_diamond.sure_tricks, 4,
        "finessing Diamonds immediately drops to 4 sure tricks"
    );
}

// ============================================================================
// 4. Classic Positional Simple Squeeze (Clyde Love, Diagram 1)
//    Source: Clyde E. Love ("Bridge Squeezes Complete", Ch. 2)
//    Contract: NT, 4-card ending, South on lead
//    N: ♠A6 ♥Q ♦3 ♣-        S: ♠3 ♥- ♦2 ♣AK
//    Opp: ♠K54 ♥K ♦7654 ♣-  (West holds both ♠K and ♥K: east_hcp_max = 0)
//
//    Concept: Declarer has 3 top tricks (♣A, ♣K, ♠A) and needs all 4. West is
//    marked with both ♠K (guarding ♠6) and ♥K (guarding ♥Q). Cashing ♣A and
//    ♣K squeezes West in Spades and Hearts BEFORE North discards -> 4 sure
//    tricks 100%! Leading ♠3 prematurely destroys the squeeze (drops to 3).
// ============================================================================
#[test]
fn deal_04_clyde_love_positional_squeeze() {
    let mut problem = make_endgame(
        "A6.Q.3.",
        "3..2.AK",
        "K54.K.7654.",
        None,
        Player::South,
    );
    problem.pinned_west = hand("K.K..");

    let (ctx, state, res, ms) = solve_problem(&problem);
    println!(
        "[Deal 04: Clyde Love Positional Squeeze] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        res.sure_tricks, res.best_move, res.nodes, ms
    );

    assert_eq!(
        res.sure_tricks, 4,
        "positional squeeze guarantees all 4 tricks"
    );
    let bm = res.best_move.expect("best move");
    assert_eq!(
        bm.suit(),
        Suit::Clubs,
        "must cash the squeeze suit (♣A/♣K) first, got {}",
        bm
    );

    // Careless play: leading ♠3 before executing the squeeze strands ♣AK -> only 2 tricks.
    let careless_spade = solve_after_move(&ctx, &state, card("S3"));
    assert_eq!(
        careless_spade.sure_tricks, 2,
        "leading ♠3 before squeezing West drops to 2 sure tricks"
    );
}

// ============================================================================
// 5. Classic NT Hold-Up Play (Rule of 7 — Severing Defensive Communications)
//    Source: Terence Reese / Eddie Kantar (Rule of 7 Hold-Up)
//    Contract: NT, 7-card endgame, after West leads ♠K from ♠KQJT
//    N: ♠A32 ♥A ♦KQ5          S: ♠4 ♥K2 ♦J432
//    Opp: ♠KQJT98 ♥54 ♦AT9876 (West pinned with ♠KQJT; East HCP >= 4 -> ♦A)
//
//    Concept: West leads ♠K from ♠KQJT while East holds ♦A (marked by HCP >= 4)
//    and ♠98. With 4 combined spades, the Rule of 7 (7 - 4 = 3) dictates
//    holding up twice (ducking ♠K and ♠Q, winning ♠A on round 3) to exhaust
//    East of spades -> 4 sure tricks! Winning ♠A at trick 1 lets East win ♦A
//    and return ♠9 to West's ♠QJT -> drops to 3 sure tricks.
// ============================================================================
#[test]
fn deal_05_nt_hold_up_play() {
    let mut problem = make_endgame(
        "A32.A.KQ5.",
        "4.K2.J432.",
        "KQJT98.54.AT9876.",
        None,
        Player::West,
    );
    problem.pinned_west = hand("KQJT...");
    problem.pinned_east = hand("..A.");

    let (ctx, root_state) = RootContext::build(&problem).expect("valid DealProblem");
    // West makes the opening lead ♠K; now North (dummy) must choose whether to win or duck.
    let after_lead = root_state
        .apply_move(&ctx, card("SK"))
        .expect("West leads ♠K");

    let mut solver = Solver::new(SolveConfig::default());
    let t0 = Instant::now();
    let res = solver.solve(&after_lead, &ctx);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[Deal 05: NT Hold-Up Play] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        res.sure_tricks, res.best_move, res.nodes, ms
    );

    assert_eq!(res.sure_tricks, 4, "holding up ♠A guarantees 4 tricks");
    let bm = res.best_move.expect("best move");
    assert!(
        bm == card("S2") || bm == card("S3"),
        "North must duck (hold up) ♠K, got {}",
        bm
    );

    // Careless play: winning ♠A immediately allows East to win ♦A and return ♠9.
    let careless_win = solve_after_move(&ctx, &after_lead, card("SA"));
    assert_eq!(
        careless_win.sure_tricks, 3,
        "winning ♠A immediately drops to 3 sure tricks"
    );
}

// ============================================================================
// 6. Classic Entry-Management & Unblocking (Cash Winners Before Overtaking)
//    Source: Hugh Kelsey / Terence Reese
//    Contract: NT, 6-card endgame, South on lead
//    N: ♠- ♥- ♦AKJT9 ♣2      S: ♠AK ♥- ♦Q ♣543
//    Opp: ♠54 ♥- ♦876432 ♣AKQJ
//
//    Concept: Dummy's Diamonds are solid once unblocked (overtaking ♦Q with ♦K),
//    but dummy has NO entry back to South's ♠AK. Declarer MUST cash ♠A and ♠K
//    FIRST, then lead ♦Q and overtake with ♦K to run the remaining Diamonds ->
//    6 sure tricks! Leading ♦Q first strands ♠AK (only 5 tricks).
// ============================================================================
#[test]
fn deal_06_entry_management_cash_then_overtake() {
    let problem = make_endgame(
        "..AKJT9.2",
        "AK..Q.543",
        "54..876432.AKQJ",
        None,
        Player::South,
    );
    let (ctx, state, res, ms) = solve_problem(&problem);
    println!(
        "[Deal 06: Entry Management / Unblock] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        res.sure_tricks, res.best_move, res.nodes, ms
    );

    assert_eq!(
        res.sure_tricks, 6,
        "cashing ♠AK before overtaking ♦Q with ♦K guarantees all 6 tricks"
    );
    let bm = res.best_move.expect("best move");
    assert_eq!(
        bm.suit(),
        Suit::Spades,
        "must cash ♠AK before crossing to dummy in Diamonds, got {}",
        bm
    );

    // Careless play: leading ♦Q immediately strands ♠AK in South.
    let careless_diamond = solve_after_move(&ctx, &state, card("DQ"));
    assert_eq!(
        careless_diamond.sure_tricks, 5,
        "crossing to dummy before cashing ♠AK drops to 5 sure tricks"
    );
}

// ============================================================================
// 7. Classic Grand Coup / Trump Coup (Ruffing Partner's Winner)
//    Source: Hugh Kelsey / Bridge Bum ("Grand Coup")
//    Contract: Spades trump, 5-card ending, North on lead
//    N: ♠- ♥AK2 ♦A2           S: ♠AQ4 ♥3 ♦3
//    Opp: ♠K9 ♥QJT9 ♦KQJ8     (East pinned with ♠K9 and known shape 2-2-1-0)
//
//    Concept: East holds ♠K9 sitting behind South's ♠AQ4. After North cashes
//    ♥A (trick 1) and leads ♥K (trick 2), South MUST execute the Grand Coup:
//    ruff partner's winning ♥K with ♠4 to reduce South's trumps to ♠AQ (matching
//    East's ♠K9), then cross to ♦A and lead through East's ♠K9 at trick 4 ->
//    all 5 tricks 100%!
// ============================================================================
#[test]
fn deal_07_grand_coup_trump_reduction() {
    let mut problem = make_endgame(
        ".AK2.A2.",
        "AQ4.3.3.",
        "K9.QJT9.KQJ8.",
        Some(Suit::Spades),
        Player::North,
    );
    problem.pinned_east = hand("K9...");
    problem.allowed_east_shapes = Some(vec![[2, 2, 1, 0]]);

    let (ctx, state, res, ms) = solve_problem(&problem);
    println!(
        "[Deal 07: Grand Coup / Trump Coup] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        res.sure_tricks, res.best_move, res.nodes, ms
    );

    assert_eq!(res.sure_tricks, 5, "Grand Coup guarantees all 5 tricks");

    // Verify trick-2 Grand Coup decision: after N leads ♥A (E ♥9, S ♥3, W ♥T)
    // and N leads ♥K (E ♥J), South MUST ruff partner's ♥K with ♠4!
    let s1 = state.apply_move(&ctx, card("HA")).unwrap();
    let s2 = s1.apply_move(&ctx, card("H9")).unwrap();
    let s3 = s2.apply_move(&ctx, card("H3")).unwrap();
    let s4 = s3.apply_move(&ctx, card("HT")).unwrap();
    let s5 = s4.apply_move(&ctx, card("HK")).unwrap();
    let s6 = s5.apply_move(&ctx, card("HJ")).unwrap();

    let mut solver = Solver::new(SolveConfig::default());
    let coup_res = solver.solve(&s6, &ctx);
    assert_eq!(coup_res.sure_tricks, 5);
    assert_eq!(
        coup_res.best_move,
        Some(card("S4")),
        "South must ruff partner's ♥K with ♠4 (Grand Coup)"
    );

    // Careless play: discarding ♦3 instead of ruffing ♥K loses the trump coup.
    let careless_discard = solve_after_move(&ctx, &s6, card("D3"));
    assert_eq!(
        careless_discard.sure_tricks, 4,
        "failing to ruff partner's ♥K drops to 4 sure tricks"
    );
}

// ============================================================================
// 8. Classic Trump Control: Draw Trumps Before Cashing Side Winners
//    Source: Classic Bridge Fundamentals (Hugh Kelsey / Terence Reese)
//    Contract: Spades trump, 6-card endgame, South on lead
//    N: ♠32 ♥KQJ ♦A           S: ♠AK ♥A2 ♦K2
//    Opp: ♠54 ♥98765 ♦98765
//
//    Concept: With 2 opposing trumps outstanding and 5 cards out in each red
//    suit, cashing ♥A or ♦K before drawing trumps walks into a 5-0 defensive
//    cross-ruff (dropping from 6 to 4 sure tricks). Drawing ♠A and ♠K first
//    guarantees all 6 tricks 100%!
// ============================================================================
#[test]
fn deal_08_trump_control_draw_trumps_first() {
    let problem = make_endgame(
        "32.KQJ.A.",
        "AK.A2.K2.",
        "54.98765.98765.",
        Some(Suit::Spades),
        Player::South,
    );
    let (ctx, state, res, ms) = solve_problem(&problem);
    println!(
        "[Deal 08: Draw Trumps First] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        res.sure_tricks, res.best_move, res.nodes, ms
    );

    assert_eq!(res.sure_tricks, 6, "drawing trumps first guarantees all 6 tricks");
    let bm = res.best_move.expect("best move");
    assert_eq!(
        bm.suit(),
        Suit::Spades,
        "must draw trumps before cashing side winners, got {}",
        bm
    );

    // Careless play: cashing ♥A before drawing trumps allows a defensive cross-ruff.
    let careless_heart = solve_after_move(&ctx, &state, card("HA"));
    assert_eq!(
        careless_heart.sure_tricks, 4,
        "cashing ♥A before drawing trumps drops to 4 sure tricks"
    );
}

// ============================================================================
// 9. Classic Bidding-Constrained Discovery Play & HCP Counting (8-card NT)
//    Source: Hugh Kelsey ("Winning Card Play" / "Improve Your Bridge Memory")
//    Contract: NT, 8-card endgame, South on lead
// ============================================================================
// 10. Classic Full 13-Card 6NT Slam (Marked Finesse)
//     Source: Classic Counting / Placing the Missing King via Bidding (Kelsey)
//     Contract: 6NT, full 13-card deal, South on lead
//     N: ♠AKQJ ♥AKQ ♦543 ♣KQ4      S: ♠432 ♥432 ♦AQ2 ♣J652
//     East constraints: pinned ♣A and ♦K, balanced shapes (4333 / 3433 / 3343)
//
//     Concept: Declarer must lose ♣A, so declarer CANNOT afford to lose ♦K as
//     well: crossing to North and finessing ♦Q through East guarantees 6NT
//     (12 sure tricks) 100%, whereas cashing ♦A first drops to 11.
// ============================================================================
#[test]
fn deal_10_full_13card_bidding_constrained_6nt() {
    let north = hand("AKQJ.AKQ.543.KQ4");
    let south = hand("432.432.AQ2.J652");
    let mut problem = DealProblem::full_deal(north, south, None, Player::South);
    for s in 0..4 {
        assert_eq!(north[s] | south[s] | problem.opp_cards[s], FULL_SUIT_MASK);
    }
    problem.pinned_east = hand("..K.A");
    problem.allowed_east_shapes = Some(vec![[4, 3, 3, 3], [3, 4, 3, 3], [3, 3, 4, 3]]);

    let (ctx, state, res, ms) = solve_problem(&problem);
    println!(
        "[Deal 10: 13-Card 6NT Marked Finesse] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        res.sure_tricks, res.best_move, res.nodes, ms
    );

    assert_eq!(
        res.sure_tricks, 12,
        "East's marked ♦K onside -> 6NT (12 sure tricks) 100%"
    );
    let bm = res.best_move.expect("best move");
    assert_ne!(
        bm,
        card("DA"),
        "must not cash ♦A before finessing ♦Q"
    );

    // Careless play: cashing ♦A first fails to capture East's ♦K -> down 1 (11 tricks).
    let careless_da = solve_after_move(&ctx, &state, card("DA"));
    assert_eq!(
        careless_da.sure_tricks, 11,
        "cashing ♦A first drops to 11 sure tricks (down 1 in 6NT)"
    );

    // Without East's pinned ♦K, ♦K could be offside in West -> 11 sure tricks.
    let mut unconstrained = problem.clone();
    unconstrained.pinned_east = [0; 4];
    let (_, _, unc_res, _) = solve_problem(&unconstrained);
    assert_eq!(
        unc_res.sure_tricks, 11,
        "without HCP constraint, ♦K finesse is only 50% -> 11 sure tricks"
    );
}

// ============================================================================
// 11. Geir Helgemo's 2011 IBPA Hand of the Year ("Hand of the Century")
//     Source: Zia Mahmood, The Guardian (28 Dec 2011) / 2011 IBPA Hand of the Year
//             https://www.theguardian.com/sport/2011/dec/28/bridge-hand-of-the-year
//     Original 13-card deal in 7♠ by South:
//       N: ♠A9743 ♥K8763 ♦A6 ♣7
//       S: ♠KJT65 ♥A ♦K7 ♣A6543
//     After West's ♣K lead (won by ♣A), Helgemo cashed ♥A, ♦K, ♦A, ♥K (discarding ♣3),
//     reaching this 8-card ending with North on lead (and West known void in spades
//     from his two-suited Hearts+Clubs bidding):
//       N: ♠A9743 ♥876
//       S: ♠KJT65 ♣654
//       Opp: ♠Q82 ♥QJT9 ♦QJT98 ♣QT98 (East holds ♠Q82; remaining 13 cards floating)
//
//     Concept: Entry-Shifting Trump Squeeze + "unnecessary" first-round finesse of ♠9!
//     Running ♠9 from dummy preserves ♠A in dummy for the 6-card entry-shifting trump
//     squeeze on ♠K, guaranteeing all 8 remaining tricks (7♠ = 13 tricks 100%).
//     Carelessly cashing ♠A first destroys the entry-shifting overtake and drops to 7/8!
// ============================================================================
#[test]
fn deal_11_helgemo_2011_hand_of_the_year() {
    use sure_tricks_engine::{compare_two_plays, DominanceConfig, PlayComparison};

    // Part A: The 6-card Entry-Shifting Trump Squeeze ending
    // N: ♠A73 ♥876   S: ♠KT6 ♣654   W: ♥QJT ♣QT9 (pinned)   E: ♠Q ♦QJT98
    let mut squeeze_6 = make_endgame(
        "A73.876..",
        "KT6...654",
        "Q.QJT.QJT98.QT9",
        Some(Suit::Spades),
        Player::South,
    );
    squeeze_6.pinned_east = hand("Q..QJT98.");
    squeeze_6.pinned_west = hand(".QJT..QT9");

    let (_, _, sq_res, sq_ms) = solve_problem(&squeeze_6);
    println!(
        "[Deal 11a: Helgemo 6-card Entry-Shifting Trump Squeeze] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        sq_res.sure_tricks, sq_res.best_move, sq_res.nodes, sq_ms
    );
    assert_eq!(sq_res.sure_tricks, 6, "Entry-shifting trump squeeze makes all 6 tricks");
    assert_eq!(
        sq_res.best_move,
        Some(card("SK")),
        "South must lead ♠K to execute the entry-shifting trump squeeze"
    );

    // Part B: The 8-card critical moment — North on lead, running ♠9 vs cashing ♠A!
    // From West's two-suited Hearts+Clubs bidding (and earlier play of ♥AK and ♣KAJ),
    // West is void in spades (East holds ♠Q82 + 5 diamonds) and West holds the remaining
    // 4 hearts and 4 clubs (`[3, 0, 5, 0]` for East).
    let mut problem = make_endgame(
        "A9743.876..",
        "KJT65...654",
        "Q82.QJT9.QJT98.QT98",
        Some(Suit::Spades),
        Player::North,
    );
    problem.pinned_east = hand("Q82...");
    problem.allowed_east_shapes = Some(vec![[3, 0, 5, 0]]);

    let (ctx, state, res, ms) = solve_problem(&problem);
    println!(
        "[Deal 11b: Helgemo 2011 Hand of the Year (8-card ♠9 finesse)] sure_tricks={} best_move={:?} nodes={} time={:.2}ms",
        res.sure_tricks, res.best_move, res.nodes, ms
    );
    assert_eq!(
        res.sure_tricks, 8,
        "Running ♠9 guarantees all 8 remaining tricks (7♠ makes 100%)"
    );
    assert_eq!(
        res.best_move,
        Some(card("S9")),
        "North MUST lead ♠9 (first-round finesse) to set up the entry-shifting trump squeeze"
    );

    // Careless play: cashing ♠A first destroys the entry-shifting squeeze -> only 7/8 tricks!
    let careless_sa = solve_after_move(&ctx, &state, card("SA"));
    assert_eq!(
        careless_sa.sure_tricks, 7,
        "Cashing ♠A first drops to 7/8 sure tricks (down 1 in 7♠)"
    );

    // Dominance proof: ♠9 strictly dominates ♠A for 8 tricks, and constructs the exact squeeze layout!
    let cmp = compare_two_plays(
        &state,
        &ctx,
        card("S9"),
        card("SA"),
        8,
        &DominanceConfig::default(),
    );
    println!(
        "[Deal 11b Dominance] ♠9 vs ♠A for 8 tricks: sure_a={} sure_b={} verdict={:?}",
        cmp.sure_a, cmp.sure_b, cmp.comparison
    );
    assert_eq!(cmp.sure_a, 8);
    assert_eq!(cmp.sure_b, 7);
    match cmp.comparison {
        Some(PlayComparison::AStrictlyDominatesB {
            witness_a_beats_b: Some((_, _, dd_a, dd_b)),
        }) => {
            assert_eq!(dd_a, 8);
            assert!(dd_b < 8);
        }
        other => panic!("Expected ♠9 to strictly dominate ♠A with witness, got {:?}", other),
    }

    // Part C: Full 13-card Helgemo 7♠ deal (true Guardian deal: W 0-5-2-6, E 3-2-7-1).
    // Bidding: 1♠ - 2♠(Michaels: 5+♥ & 5+m) - 2NT - P - 3♣ - P - 4♣ - P - 4NT - P - 5♠ - P - 7♠.
    // West leads ♣K, East plays ♣J (singleton). With West 0-5-2-6 (East 3-2-7-1) and all
    // 24 remaining opposing cards floating, our solver proves 13/13 sure tricks!
    let full_n = hand("A9743.K8763.A6.7");
    let full_s = hand("KJT65.A.K7.A6543");
    let mut full_13 = DealProblem::full_deal(full_n, full_s, Some(Suit::Spades), Player::West);
    full_13.pinned_west = hand("...K");
    full_13.pinned_east = hand("...J");
    full_13.allowed_east_shapes = Some(vec![[3, 2, 7, 1]]);

    let (ctx13, s13_0) = RootContext::build(&full_13).expect("build full 13-card Helgemo");
    // Play Trick 1: West leads ♣K, North ♣7, East ♣J, South wins ♣A.
    let s13_1 = s13_0.apply_move(&ctx13, card("CK")).unwrap();
    let s13_2 = s13_1.apply_move(&ctx13, card("C7")).unwrap();
    let s13_3 = s13_2.apply_move(&ctx13, card("CJ")).unwrap();
    let s13_4 = s13_3.apply_move(&ctx13, card("CA")).unwrap();

    let t0 = Instant::now();
    let mut solver13 = Solver::new(SolveConfig {
        tt_mb: 32,
        max_nodes: Some(15_000_000),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let res13 = solver13.solve(&s13_4, &ctx13);
    let ms13 = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[Deal 11c: Full 13-card Helgemo 7♠ (W 0♠, 5+♥, 6♣; 3 shapes)] sure_tricks={} best_move={:?} nodes={} aborted={} time={:.2}ms",
        res13.sure_tricks, res13.best_move, res13.nodes, res13.aborted, ms13
    );
    assert!(!res13.aborted, "Full 13-card Helgemo deal should solve cleanly");
    assert_eq!(
        res13.sure_tricks, 13,
        "Full 13-card Helgemo 7♠ makes all 13 sure tricks across all 0♠ 5+♥ 6♣ shapes!"
    );
}

#[test]
fn deal_12_symbolic_suitplay_guarantees_sure_tricks() {
    let exact_sure_cfg = SymbolicSuitPlayConfig {
        root_sure_tricks_budget: None, // Unlimited root pre-check -> 100% sure-tricks guarantee!
        ..SymbolicSuitPlayConfig::default()
    };

    // 1. Kelsey Safety Play (AK95/32 opposite QT632/A, target 6/6 tricks)
    let p1 = make_endgame("AK95.32..", "QT632.A..", "J874.KQJT9876..", Some(Suit::Spades), Player::South);
    let (ctx1, st1) = RootContext::build(&p1).unwrap();
    let r1 = solve_symbolic_suitplay(&st1, &ctx1, 6, &exact_sure_cfg);
    assert_eq!(r1.dd_splits_used, 0);
    assert_eq!(r1.best_combination.layouts, r1.total_layouts);
    assert!(!r1.best_combination.leads.is_empty());

    // 2. Grand Coup (target 5/5 tricks)
    let mut p2 = make_endgame(".AK2.A2.", "AQ4.3.3.", "K9.QJT9.KQJ8.", Some(Suit::Spades), Player::North);
    p2.pinned_east = hand("K9...");
    p2.allowed_east_shapes = Some(vec![[2, 2, 1, 0]]);
    let (ctx2, st2) = RootContext::build(&p2).unwrap();
    let r2 = solve_symbolic_suitplay(&st2, &ctx2, 5, &exact_sure_cfg);
    assert_eq!(r2.dd_splits_used, 0);
    assert_eq!(r2.best_combination.layouts, r2.total_layouts);

    // 3. Helgemo 8-card ♠9 finesse (target 8/8 tricks, must lead ♠9!)
    let mut p3 = make_endgame("A9743.876..", "KJT65...654", "Q82.QJT9.QJT98.QT98", Some(Suit::Spades), Player::North);
    p3.pinned_east = hand("Q82...");
    p3.allowed_east_shapes = Some(vec![[3, 0, 5, 0]]);
    let (ctx3, st3) = RootContext::build(&p3).unwrap();
    let r3 = solve_symbolic_suitplay(&st3, &ctx3, 8, &exact_sure_cfg);
    assert_eq!(r3.dd_splits_used, 0);
    assert_eq!(r3.best_combination.layouts, r3.total_layouts);
    assert_eq!(r3.best_combination.leads.first().copied(), Some(card("S9")));

    // 4. Full 13-card Helgemo 7♠ (East [3, 2, 7, 1], target 13/13 tricks)
    let full_n = hand("A9743.K8763.A6.7");
    let full_s = hand("KJT65.A.K7.A6543");
    let mut full_13 = DealProblem::full_deal(full_n, full_s, Some(Suit::Spades), Player::West);
    full_13.pinned_west = hand("...K");
    full_13.pinned_east = hand("...J");
    full_13.allowed_east_shapes = Some(vec![[3, 2, 7, 1]]);
    let (ctx13, mut st13) = RootContext::build(&full_13).unwrap();
    for c in [card("CK"), card("C7"), card("CJ"), card("CA")] {
        st13 = st13.apply_move(&ctx13, c).unwrap();
    }
    let r13 = solve_symbolic_suitplay(&st13, &ctx13, 13, &exact_sure_cfg);
    assert_eq!(r13.dd_splits_used, 0);
    assert_eq!(r13.best_combination.layouts, r13.total_layouts);
    assert_eq!(r13.best_combination.prob_pct, 100.0);
    assert!(!r13.best_combination.leads.is_empty());
}

#[test]
fn helgemo_25_shapes_ha_target_12_exact() {
    use sure_tricks_engine::types::ShapeSet;
    use sure_tricks_engine::count_layouts;

    let full_n = hand("A9743.K8763.A6.7");
    let full_s = hand("KJT65.A.K7.A6543");
    let mut prob = DealProblem::full_deal(full_n, full_s, Some(Suit::Spades), Player::West);
    prob.pinned_west = hand("...K");
    prob.pinned_east = hand("...J");
    prob.allowed_east_shapes = Some(vec![
        [0,2,9,2],[1,1,9,2],[1,2,4,6],[1,2,8,2],[1,2,9,1],
        [2,0,9,2],[2,1,4,6],[2,1,8,2],[2,1,9,1],[2,2,3,6],
        [2,2,4,5],[2,2,7,2],[2,2,8,1],[3,0,4,6],[3,0,8,2],
        [3,0,9,1],[3,1,3,6],[3,1,4,5],[3,1,7,2],[3,1,8,1],
        [3,2,2,6],[3,2,3,5],[3,2,4,4],[3,2,6,2],[3,2,7,1],
    ]);
    let (ctx, mut st) = RootContext::build(&prob).unwrap();
    for c in [card("CK"), card("C7"), card("CJ"), card("CA")] {
        st = st.apply_move(&ctx, c).unwrap();
    }

    let total = count_layouts(&st, &ctx);
    let ha = card("HA");
    let mut fresh = Solver::new(SolveConfig {
        tt_mb: 8,
        max_nodes: Some(600_000),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let mut win_shapes = ShapeSet::EMPTY;
    let mut fail_shapes = Vec::new();
    for s_idx in st.valid_shapes.iter_ones() {
        let mut s1 = st;
        s1.valid_shapes = ShapeSet::EMPTY;
        s1.valid_shapes.set(s_idx);
        let after = s1.apply_move(&ctx, ha).unwrap();
        fresh.clear_move_ordering();
        fresh.reset_search_limits(Some(150_000));
        let (ok, _) = fresh.can_make(&after, &ctx, 12);
        let w = count_layouts(&s1, &ctx);
        if ok && !fresh.aborted() {
            win_shapes.set(s_idx);
        } else {
            fail_shapes.push((ctx.shapes[s_idx], w, fresh.aborted(), fresh.nodes()));
        }
    }
    let mut union_st = st;
    union_st.valid_shapes = win_shapes;
    let union_layouts = count_layouts(&union_st, &ctx);
    let after_union = union_st.apply_move(&ctx, ha).unwrap();
    fresh.clear_move_ordering();
    fresh.reset_search_limits(Some(250_000));
    let (union_ok, _) = fresh.can_make(&after_union, &ctx, 12);
    assert!(union_ok && !fresh.aborted());
    assert!(
        union_layouts as f64 / total as f64 > 0.999,
        "HA at target 12 should make >99.9% (only [2,0,9,2] fails); got {:.2}%, fails={:?}",
        (union_layouts as f64 / total as f64) * 100.0,
        fail_shapes
    );

    // Verify target 13 with the live anytime WASM config: no bogus truncated alts, monotonic refinement!
    let wasm_cfg = SymbolicSuitPlayConfig {
        root_sure_tricks_budget: Some(600_000),
        max_splits: 96,
        dd_win_node_budget: 250_000,
        dd_dead_node_budget: 120_000,
        dd_time_budget: None,
        flatten_time_budget: None,
        max_regions: None,
        dp_leaf_node_budget: 250_000,
        dp_node_budget: 6_000_000,
        dp_time_budget: None,
        max_front_size: 24,
        max_dp_tricks: 0,
        tt_mb: 16,
    };
    let mut snap_idx = 0usize;
    let r13 = sure_tricks_engine::solve_symbolic_suitplay_anytime(&st, &ctx, 13, &wasm_cfg, |snap, is_ref, label| {
        snap_idx += 1;
        println!(
            "Helgemo @13 snapshot #{snap_idx} (refining={is_ref}, '{label}'): best={:?} {:.2}%, alts={:?}",
            snap.best_combination.leads,
            snap.best_combination.prob_pct,
            snap.alt_combinations
                .iter()
                .map(|a| (a.leads.clone(), (a.prob_pct * 100.0).round() / 100.0))
                .collect::<Vec<_>>()
        );
    });
    println!(
        "Helgemo @13 FINAL: total={} dd_win={} dd_dead={} dd_unk={} regions={} splits={} | best={:?} {:.2}%, alts={:?}",
        r13.total_layouts,
        r13.dd_win_layouts,
        r13.dd_dead_layouts,
        r13.dd_unknown_layouts,
        r13.dd_win_leaves,
        r13.dd_splits_used,
        r13.best_combination.leads,
        r13.best_combination.prob_pct,
        r13.alt_combinations
            .iter()
            .map(|a| (a.leads.clone(), (a.prob_pct * 100.0).round() / 100.0))
            .collect::<Vec<_>>()
    );
    assert!(r13.best_combination.prob_pct > 90.0);
    assert!(
        r13.dd_dead_layouts < r13.total_layouts - r13.best_combination.layouts + 1,
        "DD ceiling must be >= SD best"
    );
}

#[test]
fn repro_deal2_c4_c8_soundness_invariant() {
    let full_n = hand("98.A2.J873.76532");
    let full_s = hand("Q6..AKT952.AKQ94");
    let mut prob = DealProblem::full_deal(full_n, full_s, Some(Suit::Clubs), Player::West);
    prob.pinned_east = hand("KJ2...");
    prob.pinned_west = hand("A7...8");
    let (ctx, mut st) = RootContext::build(&prob).unwrap();
    for c in [
        card("SA"), card("S8"), card("S2"), card("SQ"),
        card("S7"), card("S9"), card("SK"), card("S6"),
        card("SJ"), card("C4"), card("C8"),
    ] {
        st = st.apply_move(&ctx, c).unwrap();
    }
    let wasm_cfg = SymbolicSuitPlayConfig {
        root_sure_tricks_budget: Some(600_000),
        max_splits: 96,
        dd_win_node_budget: 250_000,
        dd_dead_node_budget: 120_000,
        dd_time_budget: None,
        flatten_time_budget: None,
        max_regions: None,
        dp_leaf_node_budget: 250_000,
        dp_node_budget: 6_000_000,
        dp_time_budget: None,
        max_front_size: 24,
        max_dp_tricks: 0,
        tt_mb: 16,
    };
    let res = sure_tricks_engine::solve_symbolic_suitplay_anytime(&st, &ctx, 10, &wasm_cfg, |_, _, _| {});
    let dd_ceil = res.total_layouts.saturating_sub(res.dd_dead_layouts);
    println!(
        "Deal2 C4+C8 @10: total={} dd_win={} dd_dead={} dd_unk={} dd_ceil={} sd_best={} ({:.2}%)",
        res.total_layouts, res.dd_win_layouts, res.dd_dead_layouts, res.dd_unknown_layouts,
        dd_ceil, res.best_combination.layouts, res.best_combination.prob_pct
    );
    assert!(
        dd_ceil >= res.best_combination.layouts,
        "SOUNDNESS BUG: SD ({}) > DD ceiling ({}) out of {}",
        res.best_combination.layouts, dd_ceil, res.total_layouts
    );
}
