use std::time::Instant;
use sure_tricks_engine::{
    cegar_single_dummy, count_layouts, parse_hand, solve_exact_sd, CegarSdConfig, DealProblem,
    ExactSdConfig, Player, RootContext, Suit,
};

fn run_case(label: &str, problem: &DealProblem, target: u8, run_layer1: bool) {
    let (ctx, state) = RootContext::build(problem).expect(label);
    let total = count_layouts(&state, &ctx);
    let cards = problem.cards_per_hand();

    let l1_str = if run_layer1 {
        let t0 = Instant::now();
        let res = solve_exact_sd(
            &state,
            &ctx,
            target,
            &ExactSdConfig {
                max_nodes: Some(2_000_000),
                tt_mb: 8,
            },
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if res.aborted {
            format!("ABORT ({:.0}ms)", ms)
        } else {
            format!(
                "{:5.1}% ({:.1}ms, {}w)",
                res.best_win_prob_pct, ms, res.weighted_worlds_count
            )
        }
    } else {
        "—".to_string()
    };

    let t1 = Instant::now();
    let cres = cegar_single_dummy(
        &state,
        &ctx,
        target,
        &CegarSdConfig {
            max_regions: 16,
            max_iterations: 16,
            max_nodes_per_step: 1_000_000,
            tt_mb: 8,
        },
    );
    let cms = t1.elapsed().as_secs_f64() * 1000.0;
    let c_str = if cres.converged {
        format!(
            "{:5.1}% exact ({:.1}ms, {}reg, {}it)",
            cres.certified_win_prob_pct, cms, cres.regions_used, cres.iterations
        )
    } else {
        format!(
            "[{:5.1}%, {:5.1}%] ({:.1}ms, {}reg, {}it)",
            cres.certified_win_prob_pct,
            cres.upper_bound_prob_pct,
            cms,
            cres.regions_used,
            cres.iterations
        )
    };

    println!(
        "{:<34} | {:2}c | {:>10} | {:>22} | {}",
        label, cards, total, l1_str, c_str
    );
}

fn main() {
    println!(
        "{:<34} | {:>3} | {:>10} | {:>22} | {}",
        "Deal (target)", "Cds", "Layouts", "Layer 1 (Exact)", "Layer 3 (CEGAR)"
    );
    println!("{}", "-".repeat(108));

    // 1. 4-card 2-way finesse (target 4)
    let p1 = DealProblem {
        north: parse_hand("AJ2.A..").unwrap(),
        south: parse_hand("KT3.2..").unwrap(),
        opp_cards: parse_hand("Q987.KQJ9..").unwrap(),
        trump: None,
        lead: Player::South,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: Some(vec![[2, 2, 0, 0]]),
    };
    run_case("1. 4c Two-Way Finesse (T=4)", &p1, 4, true);

    // 2. 6-card Kelsey Safety Play (target 6)
    let p2 = DealProblem {
        north: parse_hand("AK95.32..").unwrap(),
        south: parse_hand("QT632.A..").unwrap(),
        opp_cards: parse_hand("J874.KQJT9876..").unwrap(),
        trump: Some(Suit::Spades),
        lead: Player::South,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    run_case("2. 6c Kelsey Safety Play (T=6)", &p2, 6, true);

    // 3. 6-card Elimination & Throw-in (target 5, ♥A pinned E)
    let p3 = DealProblem {
        north: parse_hand("AK.32.AQ.").unwrap(),
        south: parse_hand("Q2.K.32.K").unwrap(),
        opp_cards: parse_hand("54.AQJT.KJ98.32").unwrap(),
        trump: Some(Suit::Spades),
        lead: Player::South,
        pinned_east: parse_hand(".A..").unwrap(),
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    run_case("3. 6c Elimination & Throw-in (T=5)", &p3, 5, true);

    // 4. 8-card Discovery (target 7)
    let p4 = DealProblem {
        north: parse_hand("KQ2.A2.AJ2.").unwrap(),
        south: parse_hand("43.K3.KT3.A").unwrap(),
        opp_cards: parse_hand("AJT98.QJ98.Q9876.32").unwrap(),
        trump: None,
        lead: Player::South,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    run_case("4. 8c Discovery (T=7)", &p4, 7, false);

    // 5. 8-card Helgemo ♠9 finesse (target 8, W void ♠)
    let p5 = DealProblem {
        north: parse_hand("A9743.876..").unwrap(),
        south: parse_hand("KJT65...654").unwrap(),
        opp_cards: parse_hand("Q82.QJT9.QJT98.QT98").unwrap(),
        trump: Some(Suit::Spades),
        lead: Player::North,
        pinned_east: parse_hand("Q82...").unwrap(),
        pinned_west: [0; 4],
        allowed_east_shapes: Some(vec![[3, 0, 5, 0]]),
    };
    run_case("5. 8c Helgemo ♠9 Finesse (T=8)", &p5, 8, true);

    // 6. 10-card Trump Endgame (target 9)
    let p6 = DealProblem {
        north: parse_hand("KQ43.A52.KJ.A").unwrap(),
        south: parse_hand("AJ97.K43.A5.2").unwrap(),
        opp_cards: parse_hand("T8652.QJT9876.QT9876.43").unwrap(),
        trump: Some(Suit::Spades),
        lead: Player::South,
        pinned_east: parse_hand("..Q.").unwrap(),
        pinned_west: [0; 4],
        allowed_east_shapes: Some(vec![
            [3, 3, 3, 1],
            [3, 3, 4, 0],
            [3, 4, 2, 1],
            [3, 4, 3, 0],
            [2, 4, 3, 1],
            [2, 4, 4, 0],
            [2, 3, 4, 1],
        ]),
    };
    run_case("6. 10c Trump Endgame (T=9)", &p6, 9, false);

    // 7. Full 13-card 6NT (target 12, unconstrained -> ~50% finesse!)
    let mut p7 = DealProblem::full_deal(
        parse_hand("AKQJ.AKQ.543.KQ4").unwrap(),
        parse_hand("432.432.AQ2.J652").unwrap(),
        None,
        Player::South,
    );
    p7.allowed_east_shapes = Some(vec![[4, 3, 3, 3], [3, 4, 3, 3], [3, 3, 4, 3]]);
    run_case("7. 13c 6NT Unconst. Finesse (T=12)", &p7, 12, false);

    // 8. Full 13-card 6NT (target 12, ♦K ♣A pinned East -> 100%)
    let mut p8 = p7.clone();
    p8.pinned_east = parse_hand("..K.A").unwrap();
    run_case("8. 13c 6NT Marked Finesse (T=12)", &p8, 12, false);

    // 9. Full 13-card Helgemo 7♠ — FULLY UNCONSTRAINED after West's ♣K lead!
    println!("\n=== Helgemo 13-card 7♠ — Fully Unconstrained (after W leads ♣K) ===");
    let hn = parse_hand("A9743.K8763.A6.7").unwrap();
    let hs = parse_hand("KJT65.A.K7.A6543").unwrap();
    let mut hp = DealProblem::full_deal(hn, hs, Some(Suit::Spades), Player::West);
    hp.pinned_west = parse_hand("...K").unwrap();
    let (hctx, hs0) = RootContext::build(&hp).unwrap();
    let hs1 = hs0.apply_move(&hctx, sure_tricks_engine::Card::parse("CK").unwrap()).unwrap();
    let h_layouts = count_layouts(&hs1, &hctx);
    println!("After W leads ♣K: {} shapes, {} layouts", hs1.valid_shapes.count_ones(), h_layouts);

    let t0 = Instant::now();
    let mut solver = sure_tricks_engine::Solver::new(sure_tricks_engine::SolveConfig {
        tt_mb: 32,
        max_nodes: Some(20_000_000),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });
    let sres = solver.solve(&hs1, &hctx);
    println!(
        "  Sure Tricks Solver: tricks={} best={:?} nodes={} aborted={} ({:.1}ms)",
        sres.sure_tricks,
        sres.best_move,
        sres.nodes,
        sres.aborted,
        t0.elapsed().as_secs_f64() * 1000.0
    );

    let t1 = Instant::now();
    let cres13 = cegar_single_dummy(
        &hs1,
        &hctx,
        13,
        &CegarSdConfig {
            max_regions: 24,
            max_iterations: 24,
            max_nodes_per_step: 2_000_000,
            tt_mb: 32,
        },
    );
    println!(
        "  CEGAR (T=13): [{:.1}%, {:.1}%] ({:.1}ms, {}reg, {}it, conv={})",
        cres13.certified_win_prob_pct,
        cres13.upper_bound_prob_pct,
        t1.elapsed().as_secs_f64() * 1000.0,
        cres13.regions_used,
        cres13.iterations,
        cres13.converged
    );
    for (i, r) in cres13.win_regions.iter().enumerate() {
        println!(
            "    Win region #{}: {:5.1}% ({} layouts, {} shapes) — {}",
            i + 1,
            r.probability_pct,
            r.layouts,
            r.shapes_count,
            sure_tricks_engine::format_conditions_for_state(&r.conditions, &hs1, &hctx)
        );
    }

    // Also run Root-Move Branch & Bound at Trick 2 (after W:♣K, N:♣7, E:♣J, S:♣A — East followed suit!)
    println!("\n=== Helgemo 13-card 7♠ — Trick 2 Root-Move Branch & Bound (after ♣K–♣7–♣J–♣A) ===");
    let hs_t2 = hs1
        .apply_move(&hctx, sure_tricks_engine::Card::parse("C7").unwrap())
        .unwrap()
        .apply_move(&hctx, sure_tricks_engine::Card::parse("CJ").unwrap())
        .unwrap()
        .apply_move(&hctx, sure_tricks_engine::Card::parse("CA").unwrap())
        .unwrap();
    let t2_start = Instant::now();
    let bm = sure_tricks_engine::solve_best_move_cegar(
        &hs_t2,
        &hctx,
        13,
        &CegarSdConfig {
            max_regions: 24,
            max_iterations: 24,
            max_nodes_per_step: 1_500_000,
            tt_mb: 32,
        },
    );
    println!(
        "  Best move: {:?} | LB={:.1}% | Overall UB={:.1}% | provably_best={} | exact={} ({:.1}ms)",
        bm.best_move,
        bm.best_lb_prob_pct,
        bm.overall_ub_prob_pct,
        bm.provably_best_move,
        bm.exact_value_proven,
        t2_start.elapsed().as_secs_f64() * 1000.0
    );
    for m in &bm.moves {
        println!(
            "    T2 {:>2}: [{:5.1}%, {:5.1}%] ({}reg, {}it, conv={})",
            m.card,
            m.result.certified_win_prob_pct,
            m.result.upper_bound_prob_pct,
            m.result.regions_used,
            m.result.iterations,
            m.result.converged
        );
    }
    if let Some(best_eval) = bm.moves.first() {
        for (i, r) in best_eval.result.win_regions.iter().enumerate() {
            println!(
                "      Best-move win region #{}: {:5.1}% ({} layouts, {} shapes) — {}",
                i + 1,
                r.probability_pct,
                r.layouts,
                r.shapes_count,
                sure_tricks_engine::format_conditions_for_state(&r.conditions, &hs_t2, &hctx)
            );
        }
    }
}
