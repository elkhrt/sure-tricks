//! Benchmarks `WorklistSymbolicSuitPlay` on the two full 13-card (2,704,156-layout)
//! reference deals:
//!   1. 4♠ T2 by North (after ♠2-♠3-♠6-♠A, target = 9 more tricks / 10 total, true SD opt ~8.60% ♥K)
//!   2. 6NT T2 by South (after ♠5-♠3-♠4-♠K, target = 11 more tricks / 12 total, true SD opt ~63.7% ♣T/♣7)
//!
//! Usage:
//!   cargo run -p sure-tricks-engine --release --example benchmark_reference_deals -- \
//!     [--seconds 120] [--steps 0] [--deal all|1|2]

use std::env;
use std::time::Instant;

use sure_tricks_engine::exact_sd::AnytimeSuitPlayConfig;
use sure_tricks_engine::state::RootContext;
use sure_tricks_engine::types::{parse_hand, Card, DealProblem, Player, Suit};
use sure_tricks_engine::worklist_sd::WorklistSymbolicSuitPlay;

fn fmt_card(c: Option<Card>) -> String {
    match c {
        Some(card) => format!("{}", card),
        None => "-".to_string(),
    }
}

fn full_opp(n: [u16; 4], s: [u16; 4], played: &[Card]) -> [u16; 4] {
    let mut opp = [0x1FFFu16; 4];
    for su in 0..4 {
        opp[su] &= !(n[su] | s[su]);
    }
    for &c in played {
        let su = c.suit() as usize;
        opp[su] &= !(1u16 << c.rank());
    }
    opp
}

fn run_deal(name: &str, opt_note: &str, prob: DealProblem, target: u8, max_secs: u64, max_steps: u32) {
    let (ctx, root) = RootContext::build(&prob).expect("valid reference deal");
    let mut wl = WorklistSymbolicSuitPlay::new(&root, &ctx, target, AnytimeSuitPlayConfig::default());
    let t0 = Instant::now();
    let mut step = 0u32;
    let mut last_lb = 0u128;
    let mut next_tick = 10u64;

    println!("================================================================");
    println!("{}  (target={} more tricks, {})", name, target, opt_note);
    println!("================================================================");

    while !wl.is_done() {
        if max_secs > 0 && t0.elapsed().as_secs() >= max_secs {
            break;
        }
        if max_steps > 0 && step >= max_steps {
            break;
        }
        wl.step();
        step += 1;

        let elapsed = t0.elapsed().as_secs_f64();
        let snap = wl.snapshot();
        let lb = snap.best_combination.layouts;
        let total = snap.total_layouts;
        let summ = wl.lines_summary();

        if lb > last_lb || (elapsed as u64) >= next_tick || step == 1 {
            if lb > last_lb {
                last_lb = lb;
            }
            while (elapsed as u64) >= next_tick {
                next_tick += 10;
            }
            let top3: Vec<String> = summ
                .iter()
                .take(3)
                .map(|(id, l, u, p, lead)| {
                    format!("#{}({}):[{:.2}%,{:.2}%](s={})", id, fmt_card(*lead), l, u, p)
                })
                .collect();
            println!(
                "  t={:6.1}s  step={:4}  lines={:2}  best={:6.2}% ({:7}/{}) | {}",
                elapsed,
                step,
                summ.len(),
                lb as f64 / total as f64 * 100.0,
                lb,
                total,
                top3.join("  ")
            );
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let snap = wl.snapshot();
    let summ = wl.lines_summary();
    println!(
        "SUMMARY: done={}  t={:.1}s  steps={}  best={:.2}% ({}/{})  lines={}",
        wl.is_done(),
        elapsed,
        step,
        snap.best_combination.layouts as f64 / snap.total_layouts as f64 * 100.0,
        snap.best_combination.layouts,
        snap.total_layouts,
        summ.len()
    );
    for (id, l, u, states, lead) in summ.iter().take(5) {
        println!(
            "  line #{:2} lead={:<3}  LB={:6.2}%  UB={:6.2}%  states={}",
            id,
            fmt_card(*lead),
            l,
            u,
            states
        );
    }
    println!();
}

fn deal_1_4s_t2() -> (DealProblem, u8) {
    // 4♠ T2 by North after ♠2-♠3-♠6-♠A (N won Trick 1, needs 9 more tricks = 10 total).
    let north = parse_hand("KQJ54.KQ.Q43.A2").unwrap();
    let south = parse_hand("T8.T8432.2.J543").unwrap();
    let played = [
        Card::new(Suit::Spades, 12), // ♠A
        Card::new(Suit::Spades, 1),  // ♠3
        Card::new(Suit::Spades, 0),  // ♠2
        Card::new(Suit::Spades, 4),  // ♠6
    ];
    let prob = DealProblem {
        north,
        south,
        opp_cards: full_opp(north, south, &played),
        trump: Some(Suit::Spades),
        lead: Player::North,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    (prob, 9)
}

fn deal_2_6nt_t2() -> (DealProblem, u8) {
    // 6NT T2 by South after ♠5-♠3-♠4-♠K (S won Trick 1, needs 11 more tricks = 12 total).
    let north = parse_hand("A86.J6.Q6.AK986").unwrap();
    let south = parse_hand("9.AKQ52.AJ84.T7").unwrap();
    let played = [
        Card::new(Suit::Spades, 3),  // ♠5
        Card::new(Suit::Spades, 1),  // ♠3
        Card::new(Suit::Spades, 2),  // ♠4
        Card::new(Suit::Spades, 11), // ♠K
    ];
    let prob = DealProblem {
        north,
        south,
        opp_cards: full_opp(north, south, &played),
        trump: None,
        lead: Player::South,
        pinned_east: [0; 4],
        pinned_west: [0; 4],
        allowed_east_shapes: None,
    };
    (prob, 11)
}

fn main() {
    let mut max_secs: u64 = 120;
    let mut max_steps: u32 = 0;
    let mut deal_filter = String::from("all");

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" | "-s" => {
                if let Some(v) = args.get(i + 1) {
                    max_secs = v.parse().expect("valid --seconds u64");
                    i += 1;
                }
            }
            "--steps" | "-n" => {
                if let Some(v) = args.get(i + 1) {
                    max_steps = v.parse().expect("valid --steps u32");
                    i += 1;
                }
            }
            "--deal" | "-d" => {
                if let Some(v) = args.get(i + 1) {
                    deal_filter = v.clone();
                    i += 1;
                }
            }
            "--help" | "-h" => {
                println!(
                    "Usage: benchmark_reference_deals [--seconds N] [--steps N] [--deal all|1|2]"
                );
                return;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    if deal_filter == "all" || deal_filter == "1" {
        let (p1, t1) = deal_1_4s_t2();
        run_deal(
            "Deal 1: 4S T2 (North)",
            "true SD opt ~8.60% HK",
            p1,
            t1,
            max_secs,
            max_steps,
        );
    }
    if deal_filter == "all" || deal_filter == "2" {
        let (p2, t2) = deal_2_6nt_t2();
        run_deal(
            "Deal 2: 6NT T2 (South)",
            "true SD opt ~63.7% CT/C7",
            p2,
            t2,
            max_secs,
            max_steps,
        );
    }
}
