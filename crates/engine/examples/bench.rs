use std::time::Instant;

use sure_tricks_engine::{
    parse_hand, DealProblem, Player, RootContext, SolveConfig, SolveResult, Solver, Suit,
};

struct BenchCase {
    name: &'static str,
    problem: DealProblem,
    compare_quick_tricks: bool,
    max_nodes: Option<u64>,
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

fn run_solve(problem: &DealProblem, config: SolveConfig) -> (SolveResult, f64) {
    let (ctx, state) = RootContext::build(problem).expect("invalid benchmark deal");
    let mut solver = Solver::new(config);
    let start = Instant::now();
    let res = solver.solve(&state, &ctx);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    (res, elapsed_ms)
}

fn format_hit_rate(res: &SolveResult) -> String {
    if res.tt_probes == 0 {
        "n/a".to_string()
    } else {
        let pct = (res.tt_hits as f64 / res.tt_probes as f64) * 100.0;
        format!("{:.1}%", pct)
    }
}

fn format_move(res: &SolveResult) -> String {
    match res.best_move {
        Some(c) => c.to_string(),
        None => "-".to_string(),
    }
}

fn build_cases() -> Vec<BenchCase> {
    let mut cases = Vec::new();

    // 1. 6-card Safety Play (NT)
    {
        let north = parse_hand("AJ92.A2..").unwrap();
        let south = parse_hand("K843.K3..").unwrap();
        let opp_cards = parse_hand("QT765.QJT9876..").unwrap();
        let problem = DealProblem {
            north,
            south,
            opp_cards,
            trump: None,
            lead: Player::South,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        cases.push(BenchCase {
            name: "1. 6-card Safety Play (NT)",
            problem,
            compare_quick_tricks: true,
            max_nodes: None,
        });
    }

    // 2a & 2b. 8-card Trump Cross-Ruff Danger (Spades): unconstrained vs constrained
    {
        let north = parse_hand("A54.AK.AK7.").unwrap();
        let south = parse_hand("K76.43.543.").unwrap();
        let opp_cards = parse_hand("QJT9.QJT987.QJT986.").unwrap();

        let unconstrained = DealProblem {
            north,
            south,
            opp_cards,
            trump: Some(Suit::Spades),
            lead: Player::West,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };

        let mut constrained = unconstrained.clone();
        constrained.allowed_east_shapes =
            Some(filter_shapes(&constrained, |sh| sh[1] >= 1 && sh[2] >= 1));

        cases.push(BenchCase {
            name: "2a. 8-card Cross-Ruff Danger (♠, unconstrained)",
            problem: unconstrained,
            compare_quick_tricks: true,
            max_nodes: None,
        });
        cases.push(BenchCase {
            name: "2b. 8-card Cross-Ruff Danger (♠, E >=1♥ & >=1♦)",
            problem: constrained,
            compare_quick_tricks: true,
            max_nodes: None,
        });
    }

    // 3. 10-card Trump Endgame (Spades) — pinned honor + shape range
    {
        let north = parse_hand("KQ43.A52.KJ.A").unwrap();
        let south = parse_hand("AJ97.K43.A5.2").unwrap();
        let opp_cards = parse_hand("T8652.QJT9876.QT9876.KQ").unwrap();
        let pinned_east = parse_hand("..Q.").unwrap();

        let mut problem = DealProblem {
            north,
            south,
            opp_cards,
            trump: Some(Suit::Spades),
            lead: Player::South,
            pinned_east,
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        };
        problem.allowed_east_shapes = Some(filter_shapes(&problem, |sh| {
            (2..=3).contains(&sh[0]) && (2..=4).contains(&sh[1]) && (1..=4).contains(&sh[2])
        }));

        cases.push(BenchCase {
            name: "3. 10-card Trump Endgame (♠, ♦Q East + shape)",
            problem,
            compare_quick_tricks: true,
            max_nodes: Some(5_000_000),
        });
    }

    // 4. 13-card 3NT with Bidding Constraints — East 5+ ♠, Lead West
    {
        let north = parse_hand("A42.KQ83.A94.962").unwrap();
        let south = parse_hand("K73.A95.K73.JT74").unwrap();
        let mut problem = DealProblem::full_deal(north, south, None, Player::West);
        problem.allowed_east_shapes = Some(filter_shapes(&problem, |sh| sh[0] >= 5));

        cases.push(BenchCase {
            name: "4. 13-card 3NT (E 5+♠, Lead W)",
            problem,
            compare_quick_tricks: false,
            max_nodes: Some(5_000_000),
        });
    }

    // 5. 13-card 4♠ Full Deal with Bidding Constraints — pinned West honor + shape bounds
    {
        let north = parse_hand("KJ84.A63.KQ5.872").unwrap();
        let south = parse_hand("AQ972.K5.A84.K63").unwrap();
        let mut problem = DealProblem::full_deal(north, south, Some(Suit::Spades), Player::West);
        problem.pinned_west = parse_hand("...A").unwrap();
        problem.allowed_east_shapes = Some(filter_shapes(&problem, |sh| {
            (1..=3).contains(&sh[0])
                && (2..=4).contains(&sh[1])
                && (2..=5).contains(&sh[2])
                && (2..=5).contains(&sh[3])
        }));

        cases.push(BenchCase {
            name: "5. 13-card 4♠ (♣A West, shape bounds)",
            problem,
            compare_quick_tricks: false,
            max_nodes: Some(5_000_000),
        });
    }

    cases
}

fn main() {
    println!("=== Bridge Sure Tricks Analyzer — Benchmark & Stress Test ===\n");
    println!(
        "{:<48} | {:>5} | {:>6} | {:>6} | {:>4} | {:>10} | {:>7} | {:>9}",
        "Deal", "Cards", "Shapes", "Tricks", "Move", "Nodes", "TT Hit", "Time (ms)"
    );
    println!("{}", "-".repeat(115));

    let cases = build_cases();
    let mut qt_comparisons: Vec<(&'static str, SolveResult, f64, SolveResult, f64)> = Vec::new();

    for case in &cases {
        let cfg = SolveConfig {
            tt_mb: 32,
            max_nodes: case.max_nodes,
            use_quick_tricks: true,
            use_dd_upper_bound: true,
        };
        let (res, ms) = run_solve(&case.problem, cfg);
        let aborted_tag = if res.aborted { " (aborted)" } else { "" };

        println!(
            "{:<48} | {:>5} | {:>6} | {:>6} | {:>4} | {:>10} | {:>7} | {:>9.2}{}",
            case.name,
            case.problem.cards_per_hand(),
            res.valid_shapes_count,
            res.sure_tricks,
            format_move(&res),
            res.nodes,
            format_hit_rate(&res),
            ms,
            aborted_tag,
        );

        if case.compare_quick_tricks && !res.aborted {
            let cfg_no_qt = SolveConfig {
                tt_mb: 32,
                max_nodes: case.max_nodes,
                use_quick_tricks: false,
                use_dd_upper_bound: true,
            };
            let (res_no_qt, ms_no_qt) = run_solve(&case.problem, cfg_no_qt);
            if !res_no_qt.aborted {
                assert_eq!(
                    res.sure_tricks, res_no_qt.sure_tricks,
                    "QuickTricks soundness mismatch on '{}': QT={} vs no-QT={}",
                    case.name, res.sure_tricks, res_no_qt.sure_tricks
                );
            }
            qt_comparisons.push((case.name, res, ms, res_no_qt, ms_no_qt));
        }
    }

    println!("\n=== QuickTricks Pruning Comparison (use_quick_tricks: true vs false) ===\n");
    println!(
        "{:<48} | {:>6} | {:>10} | {:>10} | {:>8} | {:>9} | {:>9} | {:>8}",
        "Deal", "Tricks", "Nodes(QT)", "Nodes(No)", "Node x", "ms(QT)", "ms(No)", "Speedup"
    );
    println!("{}", "-".repeat(126));

    for (name, res_qt, ms_qt, res_no, ms_no) in &qt_comparisons {
        let node_ratio = if res_qt.nodes > 0 {
            res_no.nodes as f64 / res_qt.nodes as f64
        } else {
            f64::INFINITY
        };
        let time_ratio = if *ms_qt > 0.0 {
            ms_no / ms_qt
        } else {
            f64::INFINITY
        };
        let aborted_tag = if res_no.aborted { " (no-QT aborted)" } else { "" };
        println!(
            "{:<48} | {:>6} | {:>10} | {:>10} | {:>7.2}x | {:>9.2} | {:>9.2} | {:>7.2}x{}",
            name,
            res_qt.sure_tricks,
            res_qt.nodes,
            res_no.nodes,
            node_ratio,
            ms_qt,
            ms_no,
            time_ratio,
            aborted_tag,
        );
    }

    println!("\nAll QuickTricks soundness assertions passed!");
}
