//! Benchmarks `solve_exact_sd` (exact small-deal Pareto oracle) against `solve_symbolic_suitplay`
//! (`WorklistSymbolicSuitPlay`) across classic single-dummy suit-combination and endplay problems.

use std::time::{Duration, Instant};
use sure_tricks_engine::{
    count_layouts, parse_hand, solve_exact_sd, solve_symbolic_suitplay, AnytimeSuitPlayConfig,
    DealProblem, ExactSdConfig, Player, RootContext, Suit,
};

fn run_case(label: &str, problem: &DealProblem, target: u8, run_oracle: bool) {
    let (ctx, state) = RootContext::build(problem).expect(label);
    let total = count_layouts(&state, &ctx);
    let cards = problem.cards_per_hand();

    let oracle_str = if run_oracle {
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
            format!("ABORT ({ms:.0}ms)")
        } else {
            format!("{:.2}% ({ms:.1}ms)", res.best_win_prob_pct)
        }
    } else {
        "-".to_string()
    };

    let t1 = Instant::now();
    let snap = solve_symbolic_suitplay(
        &state,
        &ctx,
        target,
        &AnytimeSuitPlayConfig {
            time_budget: Some(Duration::from_secs(5)),
            ..AnytimeSuitPlayConfig::default()
        },
    );
    let wl_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let dd_ceil_pct = if total == 0 {
        0.0
    } else {
        (total.saturating_sub(snap.dd_dead_layouts) as f64 / total as f64) * 100.0
    };
    println!(
        "{label:<36} | {cards:>2}c {total:>9} | oracle: {oracle_str:<18} | worklist: [{:>6.2}%, {:>6.2}%] done={:<5} steps={:>3} ({wl_ms:.1}ms)",
        snap.best_combination.prob_pct, dd_ceil_pct, snap.done, snap.steps_completed
    );
}

fn main() {
    let two_way = DealProblem {
        north: parse_hand("AJT..2.").unwrap(),
        south: parse_hand("K98..3.").unwrap(),
        opp_cards: parse_hand("Q432..54.").unwrap(),
        trump: None,
        lead: Player::South,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    run_case("Two-way finesse (AJT / K98)", &two_way, 4, true);

    let combined = DealProblem {
        north: parse_hand("AQ.AK..").unwrap(),
        south: parse_hand("32.43..").unwrap(),
        opp_cards: parse_hand("KJ54.QJ52..").unwrap(),
        trump: None,
        lead: Player::North,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    run_case("Combined H 3-3 or SK(W)", &combined, 4, true);

    let trump_safety = DealProblem {
        north: parse_hand("AK965.2..").unwrap(),
        south: parse_hand("Q432.A3..").unwrap(),
        opp_cards: parse_hand("JT87.KQ65.432.").unwrap(),
        trump: Some(Suit::Spades),
        lead: Player::South,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    run_case("Trump safety play (AK965 / Q432)", &trump_safety, 6, true);
}
