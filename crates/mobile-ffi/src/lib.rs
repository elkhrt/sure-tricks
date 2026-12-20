use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;
use sure_tricks_engine::{
    compare_two_plays, count_layouts, format_conditions, parse_hand, specify_play_regions,
    types::{ShapeSet, SuitMask},
    Card, DealProblem, DominanceConfig, DominanceResult, PlayComparison, Player, RegionSummary,
    RootContext, SolveConfig, Solver, SpecConfig, State, Suit, WitnessLayout,
};

const FULL_SUIT_MASK: u16 = 0x1FFF;
const RANK_CHARS: [char; 13] = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A'];

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SolveRequest {
    pub north: String,
    pub south: String,
    pub opp_cards: Option<String>,
    pub trump: String, // "NT" | "S" | "H" | "D" | "C"
    pub lead: String,  // "N" | "E" | "S" | "W"
    pub pinned_east: Vec<String>,
    pub pinned_west: Vec<String>,
    pub east_suit_min: [u8; 4],
    pub east_suit_max: [u8; 4],
    #[serde(default)]
    pub allowed_east_shapes: Option<Vec<[u8; 4]>>,
    pub played_cards: Option<Vec<String>>,
    #[serde(default)]
    pub include_move_scores: Option<bool>,
    #[serde(default)]
    pub max_nodes: Option<u64>,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct SolveResponse {
    pub sure_tricks: u8,
    pub tricks_won_so_far: u8,
    pub current_player: String, // "N" | "E" | "S" | "W"
    pub valid_shapes_count: u32,
    pub valid_layouts_count: String,
    pub nodes: u64,
    pub elapsed_ms: f64,
    pub best_move: Option<String>, // e.g. "SA", "HT", "C2"
    pub legal_moves: Vec<String>,
    pub move_scores: BTreeMap<String, u8>,
    pub error: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ComparePlaysRequest {
    pub north: String,
    pub south: String,
    pub opp_cards: Option<String>,
    pub trump: String, // "NT" | "S" | "H" | "D" | "C"
    pub lead: String,  // "N" | "E" | "S" | "W"
    pub pinned_east: Vec<String>,
    pub pinned_west: Vec<String>,
    pub east_suit_min: [u8; 4],
    pub east_suit_max: [u8; 4],
    #[serde(default)]
    pub allowed_east_shapes: Option<Vec<[u8; 4]>>,
    pub played_cards: Option<Vec<String>>,
    #[serde(default)]
    pub max_nodes: Option<u64>,
    pub play_a: String,
    pub play_b: String,
    pub target: u8,
    #[serde(default)]
    pub max_splits: Option<u32>,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct WitnessJson {
    pub east: String, // PBN format "J874.KQ.."
    pub west: String,
    pub dd_a: u8,
    pub dd_b: u8,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ComparePlaysResponse {
    pub verdict: String, // "a_dominates_b" | "b_dominates_a" | "incomparable" | "dd_equivalent" | "aborted"
    pub play_a: String,
    pub play_b: String,
    pub target: u8,
    pub sure_a: u8,
    pub sure_b: u8,
    pub a_beats_b: Option<WitnessJson>,
    pub b_beats_a: Option<WitnessJson>,
    pub elapsed_ms: f64,
    pub error: Option<String>,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct InspectResponse {
    pub valid_shapes_count: u32,
    pub current_player: String, // "N" | "E" | "S" | "W"
    pub tricks_won_so_far: u8,
    pub legal_moves: Vec<String>,
    pub error: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShapeMatrixRequest {
    pub north: String,
    pub south: String,
    pub opp_cards: Option<String>,
    pub trump: String,
    pub lead: String,
    pub pinned_east: Vec<String>,
    pub pinned_west: Vec<String>,
    pub east_suit_min: [u8; 4],
    pub east_suit_max: [u8; 4],
    #[serde(default)]
    pub allowed_east_shapes: Option<Vec<[u8; 4]>>,
    pub played_cards: Option<Vec<String>>,
    pub target: u8,
    #[serde(default)]
    pub max_shapes: Option<usize>,
    #[serde(default)]
    pub max_nodes_per_cell: Option<u64>,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ShapeRowJson {
    pub west_shape: [u8; 4],
    pub east_shape: [u8; 4],
    pub weight: String,
    pub probability_pct: f64,
    pub scores: Vec<Option<u8>>,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ShapeMatrixResponse {
    pub moves: Vec<String>,
    pub rows: Vec<ShapeRowJson>,
    pub target: u8,
    pub total_weight: String,
    pub total_shapes: usize,
    pub elapsed_ms: f64,
    pub error: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpecifyPlayRequest {
    pub north: String,
    pub south: String,
    pub opp_cards: Option<String>,
    pub trump: String,
    pub lead: String,
    pub pinned_east: Vec<String>,
    pub pinned_west: Vec<String>,
    pub east_suit_min: [u8; 4],
    pub east_suit_max: [u8; 4],
    #[serde(default)]
    pub allowed_east_shapes: Option<Vec<[u8; 4]>>,
    pub played_cards: Option<Vec<String>>,
    pub play: String,
    pub target: u8,
    #[serde(default)]
    pub max_splits: Option<u32>,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct RegionSummaryJson {
    pub condition_text: String,
    pub layouts: String,
    pub probability_pct: f64,
    pub shapes_count: u32,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct SpecifyPlayResponse {
    pub play: String,
    pub target: u8,
    pub total_layouts: String,
    pub win_layouts: String,
    pub lose_layouts: String,
    pub unknown_layouts: String,
    pub win_prob_min_pct: f64,
    pub win_prob_max_pct: f64,
    pub win_regions: Vec<RegionSummaryJson>,
    pub lose_regions: Vec<RegionSummaryJson>,
    pub unknown_regions: Vec<RegionSummaryJson>,
    pub splits_used: u32,
    pub elapsed_ms: f64,
    pub error: Option<String>,
}

fn solve_error_response(err: String, elapsed_ms: f64) -> SolveResponse {
    SolveResponse {
        sure_tricks: 0,
        tricks_won_so_far: 0,
        current_player: String::new(),
        valid_shapes_count: 0,
        valid_layouts_count: "0".to_string(),
        nodes: 0,
        elapsed_ms,
        best_move: None,
        legal_moves: Vec::new(),
        move_scores: BTreeMap::new(),
        error: Some(err),
    }
}

fn compare_error_response(
    play_a: String,
    play_b: String,
    target: u8,
    elapsed_ms: f64,
    err: String,
) -> ComparePlaysResponse {
    ComparePlaysResponse {
        verdict: "aborted".to_string(),
        play_a,
        play_b,
        target,
        sure_a: 0,
        sure_b: 0,
        a_beats_b: None,
        b_beats_a: None,
        elapsed_ms,
        error: Some(err),
    }
}

fn inspect_error_response(err: String) -> InspectResponse {
    InspectResponse {
        valid_shapes_count: 0,
        current_player: String::new(),
        tricks_won_so_far: 0,
        legal_moves: Vec::new(),
        error: Some(err),
    }
}

fn shape_matrix_error_response(target: u8, elapsed_ms: f64, err: String) -> ShapeMatrixResponse {
    ShapeMatrixResponse {
        moves: Vec::new(),
        rows: Vec::new(),
        target,
        total_weight: "0".to_string(),
        total_shapes: 0,
        elapsed_ms,
        error: Some(err),
    }
}

fn region_to_json(r: &RegionSummary) -> RegionSummaryJson {
    RegionSummaryJson {
        condition_text: format_conditions(&r.conditions),
        layouts: r.layouts.to_string(),
        probability_pct: r.probability_pct,
        shapes_count: r.shapes_count,
    }
}

fn specify_error_response(
    play: String,
    target: u8,
    elapsed_ms: f64,
    err: String,
) -> SpecifyPlayResponse {
    SpecifyPlayResponse {
        play,
        target,
        total_layouts: "0".to_string(),
        win_layouts: "0".to_string(),
        lose_layouts: "0".to_string(),
        unknown_layouts: "0".to_string(),
        win_prob_min_pct: 0.0,
        win_prob_max_pct: 0.0,
        win_regions: Vec::new(),
        lose_regions: Vec::new(),
        unknown_regions: Vec::new(),
        splits_used: 0,
        elapsed_ms,
        error: Some(err),
    }
}

fn format_card(card: Card) -> String {
    let suit_ch = match card.suit() {
        Suit::Spades => 'S',
        Suit::Hearts => 'H',
        Suit::Diamonds => 'D',
        Suit::Clubs => 'C',
    };
    let rank_ch = RANK_CHARS[card.rank() as usize];
    let mut s = String::with_capacity(2);
    s.push(suit_ch);
    s.push(rank_ch);
    s
}

fn format_hand_pbn(hand: &[SuitMask; 4]) -> String {
    let mut out = String::with_capacity(16);
    for (s, &mask) in hand.iter().enumerate() {
        if s > 0 {
            out.push('.');
        }
        for r in (0..13).rev() {
            if (mask & (1u16 << r)) != 0 {
                out.push(RANK_CHARS[r]);
            }
        }
    }
    out
}

fn witness_to_json((east, west, dd_a, dd_b): WitnessLayout) -> WitnessJson {
    WitnessJson {
        east: format_hand_pbn(&east),
        west: format_hand_pbn(&west),
        dd_a,
        dd_b,
    }
}

fn format_player(player: Player) -> &'static str {
    match player {
        Player::North => "N",
        Player::East => "E",
        Player::South => "S",
        Player::West => "W",
    }
}

fn parse_trump(s: &str) -> Result<Option<Suit>, String> {
    match s.trim().to_ascii_uppercase().as_str() {
        "NT" | "NOTRUMP" => Ok(None),
        "S" | "♠" => Ok(Some(Suit::Spades)),
        "H" | "♥" => Ok(Some(Suit::Hearts)),
        "D" | "♦" => Ok(Some(Suit::Diamonds)),
        "C" | "♣" => Ok(Some(Suit::Clubs)),
        _ => Err(format!(
            "Invalid trump '{}': expected NT, S, H, D, or C",
            s
        )),
    }
}

fn parse_player(s: &str) -> Result<Player, String> {
    match s.trim().to_ascii_uppercase().as_str() {
        "N" | "NORTH" => Ok(Player::North),
        "E" | "EAST" => Ok(Player::East),
        "S" | "SOUTH" => Ok(Player::South),
        "W" | "WEST" => Ok(Player::West),
        _ => Err(format!(
            "Invalid lead player '{}': expected N, E, S, or W",
            s
        )),
    }
}

fn parse_pinned_cards(cards: &[String], label: &str) -> Result<[u16; 4], String> {
    let mut masks = [0u16; 4];
    for card_str in cards {
        let card = Card::parse(card_str)
            .ok_or_else(|| format!("Invalid card '{}' in {}", card_str, label))?;
        masks[card.suit_idx()] |= card.bit();
    }
    Ok(masks)
}

fn build_state(req: &SolveRequest) -> Result<(RootContext, State), String> {
    let north = parse_hand(&req.north).map_err(|e| format!("Invalid North hand: {}", e))?;
    let south = parse_hand(&req.south).map_err(|e| format!("Invalid South hand: {}", e))?;

    let n_count: u8 = north.iter().map(|m| m.count_ones() as u8).sum();
    let s_count: u8 = south.iter().map(|m| m.count_ones() as u8).sum();

    let opp_cards = match req
        .opp_cards
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(opp_str) => {
            parse_hand(opp_str).map_err(|e| format!("Invalid oppCards hand: {}", e))?
        }
        None => {
            if n_count != 13 || s_count != 13 {
                return Err(format!(
                    "oppCards must be provided for partial deals (North has {} cards, South has {}; expected 13 each when oppCards is omitted)",
                    n_count, s_count
                ));
            }
            let mut complement = [0u16; 4];
            for i in 0..4 {
                complement[i] = FULL_SUIT_MASK & !(north[i] | south[i]);
            }
            complement
        }
    };

    let trump = parse_trump(&req.trump)?;
    let lead = parse_player(&req.lead)?;
    let pinned_east = parse_pinned_cards(&req.pinned_east, "pinnedEast")?;
    let pinned_west = parse_pinned_cards(&req.pinned_west, "pinnedWest")?;

    let cards_per_hand = n_count;
    let opp_count = [
        opp_cards[0].count_ones() as u8,
        opp_cards[1].count_ones() as u8,
        opp_cards[2].count_ones() as u8,
        opp_cards[3].count_ones() as u8,
    ];

    let allowed_shapes = if let Some(ref explicit) = req.allowed_east_shapes {
        explicit
            .iter()
            .copied()
            .filter(|s| {
                let sum: u16 = s.iter().map(|&x| x as u16).sum();
                sum == cards_per_hand as u16 && (0..4).all(|i| s[i] <= opp_count[i])
            })
            .collect()
    } else {
        for i in 0..4 {
            if req.east_suit_min[i] > req.east_suit_max[i] {
                return Err(format!(
                    "Invalid East suit length bounds for suit {}: min ({}) > max ({})",
                    i, req.east_suit_min[i], req.east_suit_max[i]
                ));
            }
        }

        let mut allowed_shapes = Vec::new();
        let lo0 = req.east_suit_min[0];
        let hi0 = req.east_suit_max[0].min(opp_count[0]).min(cards_per_hand);
        if lo0 <= hi0 {
            for l0 in lo0..=hi0 {
                let rem1 = cards_per_hand - l0;
                let lo1 = req.east_suit_min[1];
                let hi1 = req.east_suit_max[1].min(opp_count[1]).min(rem1);
                if lo1 > hi1 {
                    continue;
                }
                for l1 in lo1..=hi1 {
                    let rem2 = rem1 - l1;
                    let lo2 = req.east_suit_min[2];
                    let hi2 = req.east_suit_max[2].min(opp_count[2]).min(rem2);
                    if lo2 > hi2 {
                        continue;
                    }
                    for l2 in lo2..=hi2 {
                        let l3 = rem2 - l2;
                        if l3 >= req.east_suit_min[3]
                            && l3 <= req.east_suit_max[3].min(opp_count[3])
                        {
                            allowed_shapes.push([l0, l1, l2, l3]);
                        }
                    }
                }
            }
        }
        allowed_shapes
    };

    let problem = DealProblem {
        north,
        south,
        opp_cards,
        trump,
        lead,
        pinned_east,
        pinned_west,
        allowed_east_shapes: Some(allowed_shapes),
    };

    let (ctx, mut state) = RootContext::build(&problem)?;

    if let Some(ref played) = req.played_cards {
        for (idx, card_str) in played.iter().enumerate() {
            let card = Card::parse(card_str).ok_or_else(|| {
                format!("Invalid card '{}' at playedCards[{}]", card_str, idx)
            })?;
            let player = state.current_player();
            state = state.apply_move(&ctx, card).ok_or_else(|| {
                format!(
                    "Illegal move '{}' by {} at playedCards[{}]",
                    card_str,
                    format_player(player),
                    idx
                )
            })?;
        }
    }

    Ok((ctx, state))
}

fn solve_deal_inner(req_str: &str) -> SolveResponse {
    let start = Instant::now();

    let req: SolveRequest = match serde_json::from_str(req_str) {
        Ok(r) => r,
        Err(e) => {
            return solve_error_response(
                format!("Invalid SolveRequest: {}", e),
                start.elapsed().as_secs_f64() * 1000.0,
            );
        }
    };

    let (ctx, state) = match build_state(&req) {
        Ok(pair) => pair,
        Err(err) => {
            return solve_error_response(err, start.elapsed().as_secs_f64() * 1000.0);
        }
    };

    let mut legal_cards = Vec::with_capacity(13);
    state.legal_moves_all(&ctx, &mut legal_cards);
    let legal_moves: Vec<String> = legal_cards.into_iter().map(format_card).collect();

    let config = SolveConfig {
        max_nodes: req.max_nodes,
        ..SolveConfig::default()
    };
    let mut solver = Solver::new(config);
    let result = solver.solve_with_progress(&state, &ctx, |_, _| {});

    let mut move_scores = BTreeMap::new();
    let mut total_nodes = result.nodes;
    if !result.aborted && req.include_move_scores.unwrap_or(true) && state.remaining_tricks() > 0 {
        let score_cap = req.max_nodes.or(Some(3_000_000));
        solver.set_max_nodes(score_cap);
        let (scores, _aborted) = solver.score_legal_moves(&state, &ctx, |_, _| {});
        total_nodes += solver.nodes();
        for (card, score) in scores {
            move_scores.insert(format_card(card), score);
        }
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    SolveResponse {
        sure_tricks: result.sure_tricks,
        tricks_won_so_far: state.tricks_ns,
        current_player: format_player(state.current_player()).to_string(),
        valid_shapes_count: state.valid_shapes.count_ones(),
        valid_layouts_count: count_layouts(&state, &ctx).to_string(),
        nodes: total_nodes,
        elapsed_ms,
        best_move: result.best_move.map(format_card),
        legal_moves,
        move_scores,
        error: None,
    }
}

fn compare_plays_inner(req_str: &str) -> ComparePlaysResponse {
    let start = Instant::now();

    let req: ComparePlaysRequest = match serde_json::from_str(req_str) {
        Ok(r) => r,
        Err(e) => {
            return compare_error_response(
                String::new(),
                String::new(),
                0,
                start.elapsed().as_secs_f64() * 1000.0,
                format!("Invalid ComparePlaysRequest: {}", e),
            );
        }
    };

    let deal_req = SolveRequest {
        north: req.north,
        south: req.south,
        opp_cards: req.opp_cards,
        trump: req.trump,
        lead: req.lead,
        pinned_east: req.pinned_east,
        pinned_west: req.pinned_west,
        east_suit_min: req.east_suit_min,
        east_suit_max: req.east_suit_max,
        allowed_east_shapes: req.allowed_east_shapes,
        played_cards: req.played_cards,
        include_move_scores: None,
        max_nodes: req.max_nodes,
    };

    let (ctx, state) = match build_state(&deal_req) {
        Ok(pair) => pair,
        Err(err) => {
            return compare_error_response(
                req.play_a,
                req.play_b,
                req.target,
                start.elapsed().as_secs_f64() * 1000.0,
                err,
            );
        }
    };

    if !state.current_player().is_declarer_side() {
        return compare_error_response(
            req.play_a,
            req.play_b,
            req.target,
            start.elapsed().as_secs_f64() * 1000.0,
            format!(
                "Cannot compare plays on defender turn ({})",
                format_player(state.current_player())
            ),
        );
    }

    let play_a = match Card::parse(&req.play_a) {
        Some(c) => c,
        None => {
            return compare_error_response(
                req.play_a.clone(),
                req.play_b,
                req.target,
                start.elapsed().as_secs_f64() * 1000.0,
                format!("Invalid card '{}' in playA", req.play_a),
            );
        }
    };

    let play_b = match Card::parse(&req.play_b) {
        Some(c) => c,
        None => {
            return compare_error_response(
                req.play_a,
                req.play_b.clone(),
                req.target,
                start.elapsed().as_secs_f64() * 1000.0,
                format!("Invalid card '{}' in playB", req.play_b),
            );
        }
    };

    if state.apply_move(&ctx, play_a).is_none() {
        return compare_error_response(
            req.play_a.clone(),
            req.play_b,
            req.target,
            start.elapsed().as_secs_f64() * 1000.0,
            format!("Illegal move '{}' in playA", req.play_a),
        );
    }

    if state.apply_move(&ctx, play_b).is_none() {
        return compare_error_response(
            req.play_a,
            req.play_b.clone(),
            req.target,
            start.elapsed().as_secs_f64() * 1000.0,
            format!("Illegal move '{}' in playB", req.play_b),
        );
    }

    let mut cfg = DominanceConfig::default();
    if let Some(ms) = req.max_splits {
        cfg.max_splits = ms;
    }
    if let Some(mn) = req.max_nodes {
        cfg.max_nodes_per_check = Some(mn);
    }

    let report = compare_two_plays(&state, &ctx, play_a, play_b, req.target, &cfg);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    let (verdict, a_beats_b, b_beats_a) = match report.comparison {
        Some(PlayComparison::AStrictlyDominatesB { witness_a_beats_b }) => (
            "a_dominates_b".to_string(),
            witness_a_beats_b.map(witness_to_json),
            None,
        ),
        Some(PlayComparison::BStrictlyDominatesA { witness_b_beats_a }) => (
            "b_dominates_a".to_string(),
            None,
            witness_b_beats_a.map(witness_to_json),
        ),
        Some(PlayComparison::Incomparable {
            a_beats_b,
            b_beats_a,
        }) => (
            "incomparable".to_string(),
            Some(witness_to_json(a_beats_b)),
            Some(witness_to_json(b_beats_a)),
        ),
        Some(PlayComparison::DdEquivalent) => ("dd_equivalent".to_string(), None, None),
        None => {
            let w_ab = match report.b_dom_a {
                DominanceResult::Counterexample {
                    east,
                    west,
                    dd_a: dd_of_b,
                    dd_b: dd_of_a,
                    ..
                } => Some(witness_to_json((east, west, dd_of_a, dd_of_b))),
                _ => None,
            };
            let w_ba = match report.a_dom_b {
                DominanceResult::Counterexample {
                    east,
                    west,
                    dd_a,
                    dd_b,
                    ..
                } => Some(witness_to_json((east, west, dd_a, dd_b))),
                _ => None,
            };
            ("aborted".to_string(), w_ab, w_ba)
        }
    };

    ComparePlaysResponse {
        verdict,
        play_a: format_card(report.play_a),
        play_b: format_card(report.play_b),
        target: report.target,
        sure_a: report.sure_a,
        sure_b: report.sure_b,
        a_beats_b,
        b_beats_a,
        elapsed_ms,
        error: None,
    }
}

fn validate_and_inspect_inner(req_str: &str) -> InspectResponse {
    let req: SolveRequest = match serde_json::from_str(req_str) {
        Ok(r) => r,
        Err(e) => {
            return inspect_error_response(format!("Invalid SolveRequest: {}", e));
        }
    };

    match build_state(&req) {
        Ok((ctx, state)) => {
            let mut legal_cards = Vec::with_capacity(13);
            state.legal_moves_all(&ctx, &mut legal_cards);
            let legal_moves: Vec<String> = legal_cards.into_iter().map(format_card).collect();

            InspectResponse {
                valid_shapes_count: state.valid_shapes.count_ones(),
                current_player: format_player(state.current_player()).to_string(),
                tricks_won_so_far: state.tricks_ns,
                legal_moves,
                error: None,
            }
        }
        Err(err) => inspect_error_response(err),
    }
}

fn shape_matrix_inner(req_str: &str) -> ShapeMatrixResponse {
    let start = Instant::now();

    let req: ShapeMatrixRequest = match serde_json::from_str(req_str) {
        Ok(r) => r,
        Err(e) => {
            return shape_matrix_error_response(
                0,
                start.elapsed().as_secs_f64() * 1000.0,
                format!("Invalid ShapeMatrixRequest: {}", e),
            );
        }
    };

    let deal_req = SolveRequest {
        north: req.north,
        south: req.south,
        opp_cards: req.opp_cards,
        trump: req.trump,
        lead: req.lead,
        pinned_east: req.pinned_east,
        pinned_west: req.pinned_west,
        east_suit_min: req.east_suit_min,
        east_suit_max: req.east_suit_max,
        allowed_east_shapes: req.allowed_east_shapes,
        played_cards: req.played_cards,
        include_move_scores: None,
        max_nodes: None,
    };

    let (ctx, state) = match build_state(&deal_req) {
        Ok(pair) => pair,
        Err(err) => {
            return shape_matrix_error_response(
                req.target,
                start.elapsed().as_secs_f64() * 1000.0,
                err,
            );
        }
    };

    let mut move_cards = Vec::with_capacity(13);
    state.legal_moves_equiv(&ctx, &mut move_cards);
    move_cards.sort_by_key(|c| (c.suit_idx(), std::cmp::Reverse(c.rank())));
    move_cards.dedup();
    let moves: Vec<String> = move_cards.iter().copied().map(format_card).collect();

    let mut candidates: Vec<(usize, State, u128)> = Vec::new();
    let mut total_weight: u128 = 0;

    for idx in state.valid_shapes.iter_ones() {
        let mut sub_state = state;
        sub_state.valid_shapes = ShapeSet::EMPTY;
        sub_state.valid_shapes.set(idx);
        sub_state.propagate_forced_pins(&ctx);
        if sub_state.valid_shapes.is_empty() {
            continue;
        }
        let w = count_layouts(&sub_state, &ctx);
        if w == 0 {
            continue;
        }
        total_weight += w;
        candidates.push((idx, sub_state, w));
    }

    candidates.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    let total_shapes = candidates.len();
    let max_shapes = req.max_shapes.unwrap_or(24);
    candidates.truncate(max_shapes);

    let max_nodes_per_cell = req.max_nodes_per_cell.unwrap_or(2_000_000);
    let mut rows = Vec::with_capacity(candidates.len());

    let mut solver = Solver::new(SolveConfig {
        tt_mb: 8,
        max_nodes: Some(max_nodes_per_cell),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });

    for (idx, sub_state, w) in candidates {
        solver.clear();

        let mut scores = Vec::with_capacity(move_cards.len());
        for &mv in &move_cards {
            if let Some(next) = sub_state.apply_move(&ctx, mv) {
                let res = solver.solve(&next, &ctx);
                scores.push(if res.aborted {
                    None
                } else {
                    Some(res.sure_tricks)
                });
            } else {
                scores.push(None);
            }
        }

        let e = ctx.shapes[idx];
        let west_shape = [
            ctx.opp_counts[0] - e[0],
            ctx.opp_counts[1] - e[1],
            ctx.opp_counts[2] - e[2],
            ctx.opp_counts[3] - e[3],
        ];
        let probability_pct = if total_weight > 0 {
            (w as f64 / total_weight as f64) * 100.0
        } else {
            0.0
        };

        rows.push(ShapeRowJson {
            west_shape,
            east_shape: e,
            weight: w.to_string(),
            probability_pct,
            scores,
        });
    }

    ShapeMatrixResponse {
        moves,
        rows,
        target: req.target,
        total_weight: total_weight.to_string(),
        total_shapes,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        error: None,
    }
}

fn specify_play_inner(req_str: &str) -> SpecifyPlayResponse {
    let start = Instant::now();

    let req: SpecifyPlayRequest = match serde_json::from_str(req_str) {
        Ok(r) => r,
        Err(e) => {
            return specify_error_response(
                String::new(),
                0,
                start.elapsed().as_secs_f64() * 1000.0,
                format!("Invalid SpecifyPlayRequest: {}", e),
            );
        }
    };

    let deal_req = SolveRequest {
        north: req.north,
        south: req.south,
        opp_cards: req.opp_cards,
        trump: req.trump,
        lead: req.lead,
        pinned_east: req.pinned_east,
        pinned_west: req.pinned_west,
        east_suit_min: req.east_suit_min,
        east_suit_max: req.east_suit_max,
        allowed_east_shapes: req.allowed_east_shapes,
        played_cards: req.played_cards,
        include_move_scores: None,
        max_nodes: None,
    };

    let (ctx, state) = match build_state(&deal_req) {
        Ok(pair) => pair,
        Err(err) => {
            return specify_error_response(
                req.play,
                req.target,
                start.elapsed().as_secs_f64() * 1000.0,
                err,
            );
        }
    };

    if !state.current_player().is_declarer_side() {
        return specify_error_response(
            req.play,
            req.target,
            start.elapsed().as_secs_f64() * 1000.0,
            format!(
                "Cannot specify play on defender turn ({})",
                format_player(state.current_player())
            ),
        );
    }

    let play_card = match Card::parse(&req.play) {
        Some(c) => c,
        None => {
            return specify_error_response(
                req.play.clone(),
                req.target,
                start.elapsed().as_secs_f64() * 1000.0,
                format!("Invalid card '{}' in play", req.play),
            );
        }
    };

    if state.apply_move(&ctx, play_card).is_none() {
        return specify_error_response(
            req.play.clone(),
            req.target,
            start.elapsed().as_secs_f64() * 1000.0,
            format!("Illegal move '{}' in play", req.play),
        );
    }

    let mut cfg = SpecConfig::default();
    cfg.max_splits = req.max_splits.unwrap_or(24);

    let spec = specify_play_regions(&state, &ctx, play_card, req.target, &cfg);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    SpecifyPlayResponse {
        play: format_card(spec.play),
        target: spec.target,
        total_layouts: spec.total_layouts.to_string(),
        win_layouts: spec.win_layouts.to_string(),
        lose_layouts: spec.lose_layouts.to_string(),
        unknown_layouts: spec.unknown_layouts.to_string(),
        win_prob_min_pct: spec.win_prob_min_pct,
        win_prob_max_pct: spec.win_prob_max_pct,
        win_regions: spec.win_regions.iter().map(region_to_json).collect(),
        lose_regions: spec.lose_regions.iter().map(region_to_json).collect(),
        unknown_regions: spec.unknown_regions.iter().map(region_to_json).collect(),
        splits_used: spec.splits_used,
        elapsed_ms,
        error: None,
    }
}

fn into_raw_c_string(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(cs) => cs.into_raw(),
        Err(err) => {
            let sanitized: Vec<u8> = err
                .into_vec()
                .into_iter()
                .filter(|&b| b != 0)
                .collect();
            // Safe because all NUL bytes were stripped above.
            CString::new(sanitized)
                .expect("sanitized string contains no NUL bytes")
                .into_raw()
        }
    }
}

fn serialize_to_c_string<T: Serialize>(val: &T) -> *mut c_char {
    let json = serde_json::to_string(val)
        .unwrap_or_else(|e| format!("{{\"error\":\"Serialization error: {}\"}}", e));
    into_raw_c_string(json)
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("Internal solver panic: {}", s)
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("Internal solver panic: {}", s)
    } else {
        "Internal solver panic".to_string()
    }
}

/// Solves a Sure Tricks deal described by a UTF-8 JSON `SolveRequest`.
///
/// Returns a newly allocated NUL-terminated UTF-8 JSON `SolveResponse` string.
/// The caller must release the returned pointer by calling `sure_tricks_free_string`.
///
/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_solve_json(req_json: *const c_char) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if req_json.is_null() {
            return solve_error_response("Null request pointer".to_string(), 0.0);
        }
        let req_str = match CStr::from_ptr(req_json).to_str() {
            Ok(s) => s,
            Err(e) => {
                return solve_error_response(format!("Invalid UTF-8 in request: {}", e), 0.0);
            }
        };
        solve_deal_inner(req_str)
    }));

    match result {
        Ok(resp) => serialize_to_c_string(&resp),
        Err(payload) => serialize_to_c_string(&solve_error_response(panic_message(payload), 0.0)),
    }
}

/// Validates and inspects a Sure Tricks deal described by a UTF-8 JSON `SolveRequest`.
///
/// Returns a newly allocated NUL-terminated UTF-8 JSON `InspectResponse` string.
/// The caller must release the returned pointer by calling `sure_tricks_free_string`.
///
/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_validate_json(req_json: *const c_char) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if req_json.is_null() {
            return inspect_error_response("Null request pointer".to_string());
        }
        let req_str = match CStr::from_ptr(req_json).to_str() {
            Ok(s) => s,
            Err(e) => {
                return inspect_error_response(format!("Invalid UTF-8 in request: {}", e));
            }
        };
        validate_and_inspect_inner(req_str)
    }));

    match result {
        Ok(resp) => serialize_to_c_string(&resp),
        Err(payload) => serialize_to_c_string(&inspect_error_response(panic_message(payload))),
    }
}

/// Compares two legal declarer plays for double-dummy dominance and single-dummy Sure Tricks,
/// described by a UTF-8 JSON `ComparePlaysRequest`.
///
/// Returns a newly allocated NUL-terminated UTF-8 JSON `ComparePlaysResponse` string.
/// The caller must release the returned pointer by calling `sure_tricks_free_string`.
///
/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_compare_json(req_json: *const c_char) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if req_json.is_null() {
            return compare_error_response(
                String::new(),
                String::new(),
                0,
                0.0,
                "Null request pointer".to_string(),
            );
        }
        let req_str = match CStr::from_ptr(req_json).to_str() {
            Ok(s) => s,
            Err(e) => {
                return compare_error_response(
                    String::new(),
                    String::new(),
                    0,
                    0.0,
                    format!("Invalid UTF-8 in request: {}", e),
                );
            }
        };
        compare_plays_inner(req_str)
    }));

    match result {
        Ok(resp) => serialize_to_c_string(&resp),
        Err(payload) => serialize_to_c_string(&compare_error_response(
            String::new(),
            String::new(),
            0,
            0.0,
            panic_message(payload),
        )),
    }
}

/// Analyzes legal moves across each opponent shape with exact combinatorial probabilities,
/// described by a UTF-8 JSON `ShapeMatrixRequest`.
///
/// Returns a newly allocated NUL-terminated UTF-8 JSON `ShapeMatrixResponse` string.
/// The caller must release the returned pointer by calling `sure_tricks_free_string`.
///
/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_shape_matrix_json(req_json: *const c_char) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if req_json.is_null() {
            return shape_matrix_error_response(0, 0.0, "Null request pointer".to_string());
        }
        let req_str = match CStr::from_ptr(req_json).to_str() {
            Ok(s) => s,
            Err(e) => {
                return shape_matrix_error_response(
                    0,
                    0.0,
                    format!("Invalid UTF-8 in request: {}", e),
                );
            }
        };
        shape_matrix_inner(req_str)
    }));

    match result {
        Ok(resp) => serialize_to_c_string(&resp),
        Err(payload) => {
            serialize_to_c_string(&shape_matrix_error_response(0, 0.0, panic_message(payload)))
        }
    }
}

/// Computes an exact winning-region specification for a declarer play and target trick count,
/// described by a UTF-8 JSON `SpecifyPlayRequest`.
///
/// Returns a newly allocated NUL-terminated UTF-8 JSON `SpecifyPlayResponse` string.
/// The caller must release the returned pointer by calling `sure_tricks_free_string`.
///
/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_specify_json(req_json: *const c_char) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if req_json.is_null() {
            return specify_error_response(
                String::new(),
                0,
                0.0,
                "Null request pointer".to_string(),
            );
        }
        let req_str = match CStr::from_ptr(req_json).to_str() {
            Ok(s) => s,
            Err(e) => {
                return specify_error_response(
                    String::new(),
                    0,
                    0.0,
                    format!("Invalid UTF-8 in request: {}", e),
                );
            }
        };
        specify_play_inner(req_str)
    }));

    match result {
        Ok(resp) => serialize_to_c_string(&resp),
        Err(payload) => serialize_to_c_string(&specify_error_response(
            String::new(),
            0,
            0.0,
            panic_message(payload),
        )),
    }
}

/// Frees a C string previously returned by `sure_tricks_solve_json`, `sure_tricks_validate_json`,
/// `sure_tricks_compare_json`, `sure_tricks_shape_matrix_json`, or `sure_tricks_specify_json`.
///
/// Passing a null pointer is a safe no-op.
///
/// # Safety
/// `ptr` must be either null or a pointer previously returned by this library that has not
/// already been freed.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_free_string(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    let _ = CString::from_raw(ptr);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn ffi_solve_round_trip_with_move_scores() {
        // Classic 4-card suit-combination / endgame position:
        // North: S: AK43, South: S: Q52 + H: 2, Opponents: S: JT9876 + H: AK
        // Actually let's use a crisp 3-card-per-hand NT deal:
        // North: S: AK2 (3 cards), South: S: Q3 H: A (3 cards),
        // Opponents: S: JT987 H: K (6 cards).
        // South to lead in NT: leading SQ or S3 or HA — all 3 tricks are guaranteed!
        // Let's also include a deal where one move is strictly better than another:
        // North: S: AK H: 2 (3 cards)
        // South: S: 3 H: A3 (3 cards)
        // Opponents: S: QJT9 H: KQ (6 cards)
        // South on lead in NT:
        // - Lead S3 -> North wins SK/SA (1), North cashes SA/SK (2), North leads H2 -> South wins HA (3)! Sure tricks = 3.
        // - Lead HA -> wins (1), then South leads S3 -> North wins SA (2), North cashes SK (3)! Wait: both give 3.
        // - Lead H3 -> Opp wins HQ/HK (0), opp leads HK/HQ (0), then NS only gets 2 (SA, SK)!
        // So H3 scores 2 while S3 and HA score 3!
        let req_json = r#"{
            "north": "AK.2..",
            "south": "3.A3..",
            "oppCards": "QJT9.KQ..",
            "trump": "NT",
            "lead": "S",
            "pinnedEast": [],
            "pinnedWest": [],
            "eastSuitMin": [0, 0, 0, 0],
            "eastSuitMax": [3, 3, 0, 0],
            "eastHcpMin": 0,
            "eastHcpMax": 40,
            "includeMoveScores": true
        }"#;

        let c_req = CString::new(req_json).unwrap();
        let resp_ptr = unsafe { sure_tricks_solve_json(c_req.as_ptr()) };
        assert!(!resp_ptr.is_null());

        let resp_str = unsafe { CStr::from_ptr(resp_ptr) }
            .to_str()
            .expect("response should be valid UTF-8")
            .to_owned();
        unsafe { sure_tricks_free_string(resp_ptr) };

        let resp: SolveResponse =
            serde_json::from_str(&resp_str).expect("response should deserialize as SolveResponse");

        assert_eq!(resp.error, None);
        assert_eq!(resp.sure_tricks, 3);
        assert_eq!(resp.tricks_won_so_far, 0);
        assert_eq!(resp.current_player, "S");
        assert!(resp.valid_shapes_count > 0);
        assert_eq!(resp.valid_layouts_count, "20"); // C(6, 3) = 20
        assert!(resp.elapsed_ms >= 0.0);
        assert!(resp.best_move.is_some());
        assert_eq!(resp.legal_moves.len(), 3);
        assert_eq!(resp.move_scores.len(), 3);
        assert_eq!(resp.move_scores.get("S3"), Some(&3));
        assert_eq!(resp.move_scores.get("HA"), Some(&3));
        assert_eq!(resp.move_scores.get("H3"), Some(&2));
    }

    #[test]
    fn ffi_compare_plays_round_trip() {
        let req_json = r#"{
            "north": "AK.2..",
            "south": "3.A3..",
            "oppCards": "QJT9.KQ..",
            "trump": "NT",
            "lead": "S",
            "pinnedEast": [],
            "pinnedWest": [],
            "eastSuitMin": [0, 0, 0, 0],
            "eastSuitMax": [3, 3, 0, 0],
            "eastHcpMin": 0,
            "eastHcpMax": 40,
            "playA": "HA",
            "playB": "H3",
            "target": 3
        }"#;

        let c_req = CString::new(req_json).unwrap();
        let resp_ptr = unsafe { sure_tricks_compare_json(c_req.as_ptr()) };
        assert!(!resp_ptr.is_null());

        let resp_str = unsafe { CStr::from_ptr(resp_ptr) }
            .to_str()
            .expect("response should be valid UTF-8")
            .to_owned();
        unsafe { sure_tricks_free_string(resp_ptr) };

        let resp: ComparePlaysResponse = serde_json::from_str(&resp_str)
            .expect("response should deserialize as ComparePlaysResponse");

        assert_eq!(resp.error, None);
        assert_eq!(resp.verdict, "a_dominates_b");
        assert_eq!(resp.play_a, "HA");
        assert_eq!(resp.play_b, "H3");
        assert_eq!(resp.target, 3);
        assert_eq!(resp.sure_a, 3);
        assert_eq!(resp.sure_b, 2);
        let witness = resp.a_beats_b.expect("should include a_beats_b witness");
        assert_eq!(witness.dd_a, 3);
        assert!(witness.dd_b < 3);
        assert!(witness.east.contains('.'));
        assert!(witness.west.contains('.'));
        assert!(resp.b_beats_a.is_none());
    }

    #[test]
    fn ffi_validate_round_trip() {
        let req_json = r#"{
            "north": "AK.2..",
            "south": "3.A3..",
            "oppCards": "QJT9.KQ..",
            "trump": "NT",
            "lead": "S",
            "pinnedEast": [],
            "pinnedWest": [],
            "eastSuitMin": [0, 0, 0, 0],
            "eastSuitMax": [3, 3, 0, 0],
            "eastHcpMin": 0,
            "eastHcpMax": 40
        }"#;

        let c_req = CString::new(req_json).unwrap();
        let resp_ptr = unsafe { sure_tricks_validate_json(c_req.as_ptr()) };
        assert!(!resp_ptr.is_null());

        let resp_str = unsafe { CStr::from_ptr(resp_ptr) }
            .to_str()
            .expect("response should be valid UTF-8")
            .to_owned();
        unsafe { sure_tricks_free_string(resp_ptr) };

        let resp: InspectResponse = serde_json::from_str(&resp_str)
            .expect("response should deserialize as InspectResponse");
        assert_eq!(resp.error, None);
        assert_eq!(resp.current_player, "S");
        assert_eq!(resp.tricks_won_so_far, 0);
        assert!(resp.valid_shapes_count > 0);
        assert_eq!(resp.legal_moves.len(), 3);
    }

    #[test]
    fn ffi_handles_null_and_invalid_json() {
        // Freeing null must be a safe no-op
        unsafe { sure_tricks_free_string(ptr::null_mut()) };

        // Null request returns an error JSON rather than crashing
        let resp_ptr = unsafe { sure_tricks_solve_json(ptr::null()) };
        assert!(!resp_ptr.is_null());
        let resp_str = unsafe { CStr::from_ptr(resp_ptr) }
            .to_str()
            .unwrap()
            .to_owned();
        unsafe { sure_tricks_free_string(resp_ptr) };
        let resp: SolveResponse = serde_json::from_str(&resp_str).unwrap();
        assert!(resp.error.is_some());

        // Invalid JSON returns an error JSON
        let bad = CString::new("{not valid json").unwrap();
        let resp_ptr = unsafe { sure_tricks_validate_json(bad.as_ptr()) };
        assert!(!resp_ptr.is_null());
        let resp_str = unsafe { CStr::from_ptr(resp_ptr) }
            .to_str()
            .unwrap()
            .to_owned();
        unsafe { sure_tricks_free_string(resp_ptr) };
        let resp: InspectResponse = serde_json::from_str(&resp_str).unwrap();
        assert!(resp.error.is_some());
    }

    #[test]
    fn ffi_shape_matrix_round_trip() {
        let req_json = r#"{
            "north": "AK.2..",
            "south": "3.A3..",
            "oppCards": "QJT9.KQ..",
            "trump": "NT",
            "lead": "S",
            "pinnedEast": [],
            "pinnedWest": [],
            "eastSuitMin": [0, 0, 0, 0],
            "eastSuitMax": [3, 3, 0, 0],
            "eastHcpMin": 0,
            "eastHcpMax": 40,
            "target": 3
        }"#;

        let c_req = CString::new(req_json).unwrap();
        let resp_ptr = unsafe { sure_tricks_shape_matrix_json(c_req.as_ptr()) };
        assert!(!resp_ptr.is_null());

        let resp_str = unsafe { CStr::from_ptr(resp_ptr) }
            .to_str()
            .expect("response should be valid UTF-8")
            .to_owned();
        unsafe { sure_tricks_free_string(resp_ptr) };

        let resp: ShapeMatrixResponse = serde_json::from_str(&resp_str)
            .expect("response should deserialize as ShapeMatrixResponse");

        assert_eq!(resp.error, None);
        assert_eq!(resp.target, 3);
        assert_eq!(resp.total_weight, "20"); // C(6, 3) = 20
        // Possible East shapes from oppCards [4, 2, 0, 0] with 3 cards:
        // [3,0,0,0] (w=C(4,3)*C(2,0)=4), [2,1,0,0] (w=C(4,2)*C(2,1)=12), [1,2,0,0] (w=C(4,1)*C(2,2)=4)
        assert_eq!(resp.total_shapes, 3);
        assert_eq!(resp.rows.len(), 3);
        assert_eq!(resp.moves, vec!["S3", "HA", "H3"]);

        // Rows sorted descending by weight: 12 first, then 4 and 4
        assert_eq!(resp.rows[0].east_shape, [2, 1, 0, 0]);
        assert_eq!(resp.rows[0].west_shape, [2, 1, 0, 0]);
        assert_eq!(resp.rows[0].weight, "12");
        assert!((resp.rows[0].probability_pct - 60.0).abs() < 1e-6);

        let pct_sum: f64 = resp.rows.iter().map(|r| r.probability_pct).sum();
        assert!((pct_sum - 100.0).abs() < 1e-6);

        for row in &resp.rows {
            assert_eq!(row.scores.len(), resp.moves.len());
            // S3 and HA guarantee 3 tricks on every shape; H3 gives 2 tricks
            assert_eq!(row.scores[0], Some(3));
            assert_eq!(row.scores[1], Some(3));
            assert_eq!(row.scores[2], Some(2));
            for s in 0..4 {
                let expected = if s == 0 {
                    4
                } else if s == 1 {
                    2
                } else {
                    0
                };
                assert_eq!(row.west_shape[s] + row.east_shape[s], expected);
            }
        }
    }

    #[test]
    fn ffi_allowed_east_shapes_filters_and_restricts() {
        // oppCards has [4, 2, 0, 0], cards_per_hand = 3.
        // Valid shapes passed: [2, 1, 0, 0] (w=12) and [3, 0, 0, 0] (w=4).
        // Invalid shapes passed: [2, 2, 0, 0] (sum=4 != 3), [0, 3, 0, 0] (hearts=3 > opp_count[1]=2).
        let req_json = r#"{
            "north": "AK.2..",
            "south": "3.A3..",
            "oppCards": "QJT9.KQ..",
            "trump": "NT",
            "lead": "S",
            "pinnedEast": [],
            "pinnedWest": [],
            "eastSuitMin": [0, 0, 0, 0],
            "eastSuitMax": [3, 3, 0, 0],
            "allowedEastShapes": [[2, 1, 0, 0], [3, 0, 0, 0], [2, 2, 0, 0], [0, 3, 0, 0]],
            "eastHcpMin": 0,
            "eastHcpMax": 40,
            "target": 3
        }"#;

        let c_req = CString::new(req_json).unwrap();
        let solve_ptr = unsafe { sure_tricks_solve_json(c_req.as_ptr()) };
        assert!(!solve_ptr.is_null());
        let solve_str = unsafe { CStr::from_ptr(solve_ptr) }.to_str().unwrap().to_owned();
        unsafe { sure_tricks_free_string(solve_ptr) };
        let solve_resp: SolveResponse = serde_json::from_str(&solve_str).unwrap();
        assert_eq!(solve_resp.error, None);
        assert_eq!(solve_resp.valid_shapes_count, 2);
        assert_eq!(solve_resp.valid_layouts_count, "16"); // 12 + 4

        let matrix_ptr = unsafe { sure_tricks_shape_matrix_json(c_req.as_ptr()) };
        assert!(!matrix_ptr.is_null());
        let matrix_str = unsafe { CStr::from_ptr(matrix_ptr) }.to_str().unwrap().to_owned();
        unsafe { sure_tricks_free_string(matrix_ptr) };
        let matrix_resp: ShapeMatrixResponse = serde_json::from_str(&matrix_str).unwrap();
        assert_eq!(matrix_resp.error, None);
        assert_eq!(matrix_resp.total_shapes, 2);
        assert_eq!(matrix_resp.total_weight, "16");
        assert_eq!(matrix_resp.rows.len(), 2);
        assert_eq!(matrix_resp.rows[0].east_shape, [2, 1, 0, 0]);
        assert_eq!(matrix_resp.rows[1].east_shape, [3, 0, 0, 0]);
    }

    #[test]
    fn ffi_specify_play_50_percent_finesse() {
        // Pure 50% finesse: North ♠AQ, South ♠32, Opp ♠K654 (C(4,2) = 6 layouts).
        // South leads ♠2 for target = 2: 3/6 = 50% WIN (♠K in West), 3/6 = 50% LOSE (♠K in East).
        let req_json = r#"{
            "north": "AQ...",
            "south": "32...",
            "oppCards": "K654...",
            "trump": "NT",
            "lead": "S",
            "pinnedEast": [],
            "pinnedWest": [],
            "eastSuitMin": [0, 0, 0, 0],
            "eastSuitMax": [4, 0, 0, 0],
            "eastHcpMin": 0,
            "eastHcpMax": 40,
            "play": "S2",
            "target": 2
        }"#;

        let c_req = CString::new(req_json).unwrap();
        let resp_ptr = unsafe { sure_tricks_specify_json(c_req.as_ptr()) };
        assert!(!resp_ptr.is_null());

        let resp_str = unsafe { CStr::from_ptr(resp_ptr) }
            .to_str()
            .expect("response should be valid UTF-8")
            .to_owned();
        unsafe { sure_tricks_free_string(resp_ptr) };

        let resp: SpecifyPlayResponse = serde_json::from_str(&resp_str)
            .expect("response should deserialize as SpecifyPlayResponse");

        assert_eq!(resp.error, None);
        assert_eq!(resp.play, "S2");
        assert_eq!(resp.target, 2);
        assert_eq!(resp.total_layouts, "6");
        assert_eq!(resp.win_layouts, "3");
        assert_eq!(resp.lose_layouts, "3");
        assert_eq!(resp.unknown_layouts, "0");
        assert_eq!(resp.win_prob_min_pct, 50.0);
        assert_eq!(resp.win_prob_max_pct, 50.0);
        assert_eq!(resp.win_regions.len(), 1);
        assert!(!resp.lose_regions.is_empty());
        assert!(resp.unknown_regions.is_empty());
        assert_eq!(resp.win_regions[0].condition_text, "♠K in West");
        assert!(resp
            .lose_regions
            .iter()
            .all(|r| r.condition_text.contains("♠K in East")));
    }
}
