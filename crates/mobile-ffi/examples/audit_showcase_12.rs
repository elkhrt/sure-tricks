use serde_json::Value;
use std::collections::HashSet;
use std::time::Instant;
use sure_tricks_engine::{
    parse_hand, solve_symbolic_suitplay_anytime, Card, DealProblem, Player, RootContext, Suit,
    SymbolicSuitPlayConfig,
};

fn parse_suit(s: &str) -> Option<Suit> {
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

fn main() {
    let raw = std::fs::read_to_string("web/src/data/showcaseDeals.json").unwrap();
    let deals: Vec<Value> = serde_json::from_str(&raw).unwrap();
    println!("Auditing {} showcase deals with live anytime WASM config:\n", deals.len());

    for (idx, d) in deals.iter().enumerate() {
        let title = d["title"].as_str().unwrap_or("?");
        let north = parse_hand(d["north"].as_str().unwrap()).unwrap();
        let south = parse_hand(d["south"].as_str().unwrap()).unwrap();
        let trump = parse_suit(d["trump"].as_str().unwrap());
        let lead = parse_player(d["lead"].as_str().unwrap());
        let target = d["target"].as_u64().unwrap() as u8;

        let mut prob = DealProblem::full_deal(north, south, trump, lead);
        if let Some(arr) = d["pinnedEast"].as_array() {
            for v in arr {
                let c = Card::parse(v.as_str().unwrap()).unwrap();
                prob.pinned_east[c.suit().index()] |= 1u16 << c.rank();
            }
        }
        if let Some(arr) = d["pinnedWest"].as_array() {
            for v in arr {
                let c = Card::parse(v.as_str().unwrap()).unwrap();
                prob.pinned_west[c.suit().index()] |= 1u16 << c.rank();
            }
        }
        if let Some(arr) = d["allowedEastShapes"].as_array() {
            let shapes: Vec<[u8; 4]> = arr
                .iter()
                .map(|sh| {
                    let a = sh.as_array().unwrap();
                    [
                        a[0].as_u64().unwrap() as u8,
                        a[1].as_u64().unwrap() as u8,
                        a[2].as_u64().unwrap() as u8,
                        a[3].as_u64().unwrap() as u8,
                    ]
                })
                .collect();
            prob.allowed_east_shapes = Some(shapes);
        }

        let (ctx, mut state) = RootContext::build(&prob).unwrap();
        if let Some(arr) = d["playedCards"].as_array() {
            for v in arr {
                let c = Card::parse(v.as_str().unwrap()).unwrap();
                state = state.apply_move(&ctx, c).unwrap();
            }
        }

        let cards_left = ctx.cards_per_hand.saturating_sub(state.tricks_played);
        let is_large = cards_left >= 9;
        let cfg = SymbolicSuitPlayConfig {
            root_sure_tricks_budget: Some(if is_large { 600_000 } else { 400_000 }),
            max_splits: if cards_left >= 10 { 96 } else { 256 },
            dd_win_node_budget: 250_000,
            dd_dead_node_budget: 120_000,
            dd_time_budget: None,
            flatten_time_budget: None,
            max_regions: None,
            dp_leaf_node_budget: 250_000,
            dp_node_budget: 6_000_000,
            dp_time_budget: None,
            max_front_size: 24,
            max_dp_tricks: if cards_left <= 8 { u8::MAX } else { 0 },
            tt_mb: 16,
        };

        let t0 = Instant::now();
        let res = solve_symbolic_suitplay_anytime(&state, &ctx, target, &cfg, |_, _, _| {});
        let ms = t0.elapsed().as_millis();

        let total = res.total_layouts.max(1) as f64;
        let dd_ceil = res.total_layouts.saturating_sub(res.dd_dead_layouts);
        let dd_pct = ((dd_ceil as f64 / total) * 10000.0).round() / 100.0;
        let dd_unk_pct = ((res.dd_unknown_layouts as f64 / total) * 10000.0).round() / 100.0;
        let best_pct = (res.best_combination.prob_pct * 100.0).round() / 100.0;
        assert!(
            dd_ceil >= res.best_combination.layouts,
            "SOUNDNESS VIOLATION on deal {}: SD {} > DD {}",
            title,
            res.best_combination.layouts,
            dd_ceil
        );

        let best_leads: Vec<String> = res.best_combination.leads.iter().map(|&c| fmt_card(c)).collect();
        let mut seen: HashSet<(String, String)> = HashSet::new();
        if let Some(l0) = best_leads.first() {
            seen.insert((l0.clone(), best_leads.get(1).cloned().unwrap_or_default()));
        }
        let mut alts_str = Vec::new();
        for a in &res.alt_combinations {
            let p = (a.prob_pct * 100.0).round() / 100.0;
            if p < 2.0 {
                continue;
            }
            let ls: Vec<String> = a.leads.iter().map(|&c| fmt_card(c)).collect();
            if let Some(l0) = ls.first() {
                let k = (l0.clone(), ls.get(1).cloned().unwrap_or_default());
                if !seen.insert(k) {
                    continue;
                }
            }
            alts_str.push(format!("{} {:.1}%", ls.iter().take(3).cloned().collect::<Vec<_>>().join("→"), p));
            if alts_str.len() >= 3 {
                break;
            }
        }

        println!(
            "#{:02} ({:2}c, T={:2}, {:5}ms) | SD {:5.1}% / DD {:5.1}% (unk {:4.1}%) | Best: {} | Alts: [{}] | {}",
            idx + 1,
            cards_left,
            target,
            ms,
            best_pct,
            dd_pct,
            dd_unk_pct,
            best_leads.iter().take(3).cloned().collect::<Vec<_>>().join("→"),
            alts_str.join(", "),
            title
        );
    }
}
