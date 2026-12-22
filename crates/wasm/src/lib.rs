use js_sys::{Date, Function};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use sure_tricks_engine::{
    compare_two_plays, compute_fail_clauses, count_layouts,
    exact_sd::{extract_strategy_tree, StrategyTreeNode},
    format_conditions, parse_hand, solve_symbolic_suitplay, solve_symbolic_suitplay_anytime,
    specify_play_regions,
    types::{ShapeSet, SuitMask},
    Card, DealProblem, DominanceConfig, DominanceResult, PlayComparison, Player, RegionSummary,
    RootContext, SolveConfig, Solver, SpecConfig, State, Suit, SymbolicSuitPlayConfig,
    SymbolicSuitPlayResult, WitnessLayout,
};
use wasm_bindgen::prelude::*;

const FULL_SUIT_MASK: u16 = 0x1FFF;
const RANK_CHARS: [char; 13] = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A'];

fn to_js_value<T: Serialize>(val: &T) -> Result<JsValue, JsValue> {
    let serializer = serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true);
    val.serialize(&serializer)
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {}", e)))
}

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

#[derive(Serialize)]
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
    pub aborted: bool,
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

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WitnessJson {
    pub east: String, // PBN format "J874.KQ.."
    pub west: String,
    pub dd_a: u8,
    pub dd_b: u8,
}

#[derive(Serialize)]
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

#[derive(Serialize)]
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

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShapeRowJson {
    pub west_shape: [u8; 4],
    pub east_shape: [u8; 4],
    pub weight: String,
    pub probability_pct: f64,
    pub scores: Vec<Option<u8>>,
}

#[derive(Serialize)]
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

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RegionSummaryJson {
    pub condition_text: String,
    pub layouts: String,
    pub probability_pct: f64,
    pub shapes_count: u32,
}

#[derive(Serialize)]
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

fn card_beats(c: Card, best: Card, led_suit: Suit, trump: Option<Suit>) -> bool {
    if Some(c.suit()) == trump {
        if Some(best.suit()) == trump {
            c.rank() > best.rank()
        } else {
            true
        }
    } else if Some(best.suit()) == trump {
        false
    } else {
        c.suit() == led_suit && c.rank() > best.rank()
    }
}

/// Among all 100%-optimal tied defensive moves (`score == min_score`), pick the most natural
/// human bridge card (follow suit when tied, win cheaply, duck/discard lowest non-trump spot).
fn pick_natural_defense_move(
    state: &State,
    ctx: &RootContext,
    scores: &[(Card, u8)],
) -> Option<Card> {
    let min_score = scores.iter().map(|&(_, s)| s).min()?;
    let player = state.current_player();
    let trump = ctx.trump;

    let trick_info = if state.trick_len > 0 {
        let led_suit = state.trick_cards[0].suit();
        let mut best_offset = 0usize;
        let mut best_card = state.trick_cards[0];
        for i in 1..state.trick_len as usize {
            let tc = state.trick_cards[i];
            if card_beats(tc, best_card, led_suit, trump) {
                best_offset = i;
                best_card = tc;
            }
        }
        let winner = Player::from_usize(state.lead.index() + best_offset);
        let partner_winning = winner == player.partner();
        Some((led_suit, best_card, partner_winning))
    } else {
        None
    };

    // Lower key = more natural human bridge play.
    scores
        .iter()
        .filter(|&&(_, s)| s == min_score)
        .map(|&(c, _)| c)
        .min_by_key(|&c| {
            let is_trump = Some(c.suit()) == trump;
            if let Some((led_suit, best_card, partner_winning)) = trick_info {
                let follows = c.suit() == led_suit;
                let beats = card_beats(c, best_card, led_suit, trump);
                if follows {
                    if !partner_winning && beats {
                        // Category 0: Follow suit & win as cheaply as possible
                        (0u8, 0u8, c.rank(), c.suit_idx() as u8)
                    } else {
                        // Category 1: Follow suit & play lowest card
                        (1u8, 0u8, c.rank(), c.suit_idx() as u8)
                    }
                } else if !partner_winning && beats {
                    // Category 2: Winning ruff (lowest trump that wins)
                    (2u8, 0u8, c.rank(), c.suit_idx() as u8)
                } else {
                    // Category 3: Discard (avoid trumps, play lowest card)
                    (3u8, is_trump as u8, c.rank(), c.suit_idx() as u8)
                }
            } else {
                // Leading to a new trick: prefer non-trump, lowest card
                (0u8, is_trump as u8, c.rank(), c.suit_idx() as u8)
            }
        })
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

#[wasm_bindgen]
pub fn solve_deal(req_js: JsValue, on_progress: Option<Function>) -> Result<JsValue, JsValue> {
    let req: SolveRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid SolveRequest: {}", e)))?;

    let start_ms = Date::now();

    let (ctx, state) = match build_state(&req) {
        Ok(pair) => pair,
        Err(err) => {
            let resp = SolveResponse {
                sure_tricks: 0,
                tricks_won_so_far: 0,
                current_player: String::new(),
                valid_shapes_count: 0,
                valid_layouts_count: "0".to_string(),
                nodes: 0,
                elapsed_ms: Date::now() - start_ms,
                best_move: None,
                legal_moves: Vec::new(),
                move_scores: BTreeMap::new(),
                aborted: false,
                error: Some(err),
            };
            return to_js_value(&resp);
        }
    };

    let mut legal_cards = Vec::with_capacity(13);
    state.legal_moves_all(&ctx, &mut legal_cards);
    let legal_moves: Vec<String> = legal_cards.into_iter().map(format_card).collect();

    let cards_left = ctx.cards_per_hand.saturating_sub(state.tricks_played);
    let default_max_nodes = if cards_left >= 10 {
        Some(2_500_000)
    } else if cards_left == 9 {
        Some(4_500_000)
    } else {
        None
    };
    let config = SolveConfig {
        max_nodes: req.max_nodes.or(default_max_nodes),
        ..SolveConfig::default()
    };
    let mut solver = Solver::new(config);
    let result = solver.solve_with_progress(&state, &ctx, |target, nodes| {
        if let Some(ref cb) = on_progress {
            let _ = cb.call2(
                &JsValue::NULL,
                &JsValue::from(target),
                &JsValue::from(nodes as f64),
            );
        }
    });

    let mut move_scores = BTreeMap::new();
    let mut total_nodes = result.nodes;
    let mut chosen_best_move = result.best_move;
    if !result.aborted && req.include_move_scores.unwrap_or(true) && state.remaining_tricks() > 0 {
        let score_cap = req.max_nodes.or(Some(4_500_000));
        solver.set_max_nodes(score_cap);
        let decl_upper = if state.current_player().is_declarer_side() {
            Some(result.sure_tricks)
        } else {
            None
        };
        let (scores, _aborted) = solver.score_legal_moves_bounded(&state, &ctx, decl_upper, |_, _| {});
        total_nodes += solver.nodes();
        if state.current_player().is_defender() && !scores.is_empty() {
            if let Some(natural) = pick_natural_defense_move(&state, &ctx, &scores) {
                chosen_best_move = Some(natural);
            }
        }
        for (card, score) in scores {
            move_scores.insert(format_card(card), score);
        }
    }

    let elapsed_ms = Date::now() - start_ms;

    let resp = SolveResponse {
        sure_tricks: result.sure_tricks,
        tricks_won_so_far: state.tricks_ns,
        current_player: format_player(state.current_player()).to_string(),
        valid_shapes_count: state.valid_shapes.count_ones(),
        valid_layouts_count: count_layouts(&state, &ctx).to_string(),
        nodes: total_nodes,
        elapsed_ms,
        best_move: chosen_best_move.map(format_card),
        legal_moves,
        move_scores,
        aborted: result.aborted,
        error: None,
    };

    to_js_value(&resp)
}

#[wasm_bindgen]
pub fn compare_plays(req_js: JsValue) -> Result<JsValue, JsValue> {
    let req: ComparePlaysRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid ComparePlaysRequest: {}", e)))?;

    let start_ms = Date::now();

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
            let resp = compare_error_response(
                req.play_a,
                req.play_b,
                req.target,
                Date::now() - start_ms,
                err,
            );
            return to_js_value(&resp);
        }
    };

    if !state.current_player().is_declarer_side() {
        let resp = compare_error_response(
            req.play_a,
            req.play_b,
            req.target,
            Date::now() - start_ms,
            format!(
                "Cannot compare plays on defender turn ({})",
                format_player(state.current_player())
            ),
        );
        return to_js_value(&resp);
    }

    let play_a = match Card::parse(&req.play_a) {
        Some(c) => c,
        None => {
            let resp = compare_error_response(
                req.play_a.clone(),
                req.play_b,
                req.target,
                Date::now() - start_ms,
                format!("Invalid card '{}' in playA", req.play_a),
            );
            return to_js_value(&resp);
        }
    };

    let play_b = match Card::parse(&req.play_b) {
        Some(c) => c,
        None => {
            let resp = compare_error_response(
                req.play_a,
                req.play_b.clone(),
                req.target,
                Date::now() - start_ms,
                format!("Invalid card '{}' in playB", req.play_b),
            );
            return to_js_value(&resp);
        }
    };

    if state.apply_move(&ctx, play_a).is_none() {
        let resp = compare_error_response(
            req.play_a.clone(),
            req.play_b,
            req.target,
            Date::now() - start_ms,
            format!("Illegal move '{}' in playA", req.play_a),
        );
        return to_js_value(&resp);
    }

    if state.apply_move(&ctx, play_b).is_none() {
        let resp = compare_error_response(
            req.play_a,
            req.play_b.clone(),
            req.target,
            Date::now() - start_ms,
            format!("Illegal move '{}' in playB", req.play_b),
        );
        return to_js_value(&resp);
    }

    let mut cfg = DominanceConfig::default();
    if let Some(ms) = req.max_splits {
        cfg.max_splits = ms;
    }
    if let Some(mn) = req.max_nodes {
        cfg.max_nodes_per_check = Some(mn);
    }

    let report = compare_two_plays(&state, &ctx, play_a, play_b, req.target, &cfg);
    let elapsed_ms = Date::now() - start_ms;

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

    let resp = ComparePlaysResponse {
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
    };

    to_js_value(&resp)
}

#[wasm_bindgen]
pub fn validate_and_inspect(req_js: JsValue) -> Result<JsValue, JsValue> {
    let req: SolveRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid SolveRequest: {}", e)))?;

    let resp = match build_state(&req) {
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
        Err(err) => InspectResponse {
            valid_shapes_count: 0,
            current_player: String::new(),
            tricks_won_so_far: 0,
            legal_moves: Vec::new(),
            error: Some(err),
        },
    };

    serde_wasm_bindgen::to_value(&resp)
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {}", e)))
}

#[wasm_bindgen]
pub fn analyze_by_shape(
    req_js: JsValue,
    on_progress: Option<Function>,
) -> Result<JsValue, JsValue> {
    let req: ShapeMatrixRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid ShapeMatrixRequest: {}", e)))?;

    let start_ms = Date::now();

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
            let resp = ShapeMatrixResponse {
                moves: Vec::new(),
                rows: Vec::new(),
                target: req.target,
                total_weight: "0".to_string(),
                total_shapes: 0,
                elapsed_ms: Date::now() - start_ms,
                error: Some(err),
            };
            return to_js_value(&resp);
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
    let rows_count = candidates.len();
    let mut rows = Vec::with_capacity(rows_count);
    let mut solver = Solver::new(SolveConfig {
        tt_mb: 8,
        max_nodes: Some(max_nodes_per_cell),
        use_quick_tricks: true,
        use_dd_upper_bound: true,
    });

    for (row_i, (idx, sub_state, w)) in candidates.into_iter().enumerate() {
        if let Some(ref cb) = on_progress {
            let _ = cb.call2(
                &JsValue::NULL,
                &JsValue::from(row_i as u32),
                &JsValue::from(rows_count as u32),
            );
        }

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

    let resp = ShapeMatrixResponse {
        moves,
        rows,
        target: req.target,
        total_weight: total_weight.to_string(),
        total_shapes,
        elapsed_ms: Date::now() - start_ms,
        error: None,
    };

    to_js_value(&resp)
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

#[wasm_bindgen]
pub fn specify_play(req_js: JsValue) -> Result<JsValue, JsValue> {
    let req: SpecifyPlayRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid SpecifyPlayRequest: {}", e)))?;

    let start_ms = Date::now();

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
            let resp = specify_error_response(req.play, req.target, Date::now() - start_ms, err);
            return to_js_value(&resp);
        }
    };

    if !state.current_player().is_declarer_side() {
        let resp = specify_error_response(
            req.play,
            req.target,
            Date::now() - start_ms,
            format!(
                "Cannot specify play on defender turn ({})",
                format_player(state.current_player())
            ),
        );
        return to_js_value(&resp);
    }

    let play_card = match Card::parse(&req.play) {
        Some(c) => c,
        None => {
            let resp = specify_error_response(
                req.play.clone(),
                req.target,
                Date::now() - start_ms,
                format!("Invalid card '{}' in play", req.play),
            );
            return to_js_value(&resp);
        }
    };

    if state.apply_move(&ctx, play_card).is_none() {
        let resp = specify_error_response(
            req.play.clone(),
            req.target,
            Date::now() - start_ms,
            format!("Illegal move '{}' in play", req.play),
        );
        return to_js_value(&resp);
    }

    let mut cfg = SpecConfig::default();
    cfg.max_splits = req.max_splits.unwrap_or(24);

    let spec = specify_play_regions(&state, &ctx, play_card, req.target, &cfg);
    let elapsed_ms = Date::now() - start_ms;

    let resp = SpecifyPlayResponse {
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
    };

    to_js_value(&resp)
}


#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MaxProbRequest {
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
    pub max_splits: Option<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LineTreeBranchJson {
    pub defense: String,
    pub next: LineTreeNodeJson,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LineTreeNodeJson {
    pub player: String,
    pub card: String,
    pub branches: Vec<LineTreeBranchJson>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MaxProbLineJson {
    pub prob_pct: f64,
    pub leads: Vec<String>,
    pub first_move: Option<String>,
    pub clauses: Vec<String>,
    pub fail_clauses: Vec<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub shape_wins: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gains_over_best_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gives_up_vs_best_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tree: Option<LineTreeNodeJson>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MaxProbResponse {
    pub target: u8,
    pub total_layouts: String,
    pub dd_win_pct: f64,
    pub dd_dead_pct: f64,
    pub dd_unknown_pct: f64,
    pub best_prob_pct: f64,
    pub best_move: Option<String>,
    pub best_line: MaxProbLineJson,
    pub alt_lines: Vec<MaxProbLineJson>,
    pub move_probs: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub shape_totals: BTreeMap<String, f64>,
    pub elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_refining: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refining_label: Option<String>,
    pub error: Option<String>,
}

fn format_card_pretty(c: Card) -> String {
    let s = match c.suit() {
        Suit::Spades => "♠",
        Suit::Hearts => "♥",
        Suit::Diamonds => "♦",
        Suit::Clubs => "♣",
    };
    format!("{}{}", s, RANK_CHARS[c.rank() as usize])
}

#[wasm_bindgen]
pub fn solve_max_prob(req_js: JsValue) -> Result<JsValue, JsValue> {
    solve_max_prob_inner(req_js, None)
}

#[wasm_bindgen]
pub fn solve_max_prob_with_progress(
    req_js: JsValue,
    on_progress: Option<Function>,
) -> Result<JsValue, JsValue> {
    solve_max_prob_inner(req_js, on_progress)
}

fn solve_max_prob_inner(
    req_js: JsValue,
    on_progress: Option<Function>,
) -> Result<JsValue, JsValue> {
    let req: MaxProbRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid MaxProbRequest: {}", e)))?;
    let start_ms = Date::now();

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
            let resp = MaxProbResponse {
                target: req.target,
                total_layouts: "0".to_string(),
                dd_win_pct: 0.0,
                dd_dead_pct: 0.0,
                dd_unknown_pct: 0.0,
                best_prob_pct: 0.0,
                best_move: None,
                best_line: MaxProbLineJson {
                    prob_pct: 0.0,
                    leads: Vec::new(),
                    first_move: None,
                    clauses: Vec::new(),
                    fail_clauses: Vec::new(),
                    shape_wins: BTreeMap::new(),
                    gains_over_best_pct: None,
                    gives_up_vs_best_pct: None,
                    tree: None,
                },
                alt_lines: Vec::new(),
                move_probs: BTreeMap::new(),
                shape_totals: BTreeMap::new(),
                elapsed_ms: Date::now() - start_ms,
                is_refining: Some(false),
                refining_label: None,
                error: Some(err),
            };
            return to_js_value(&resp);
        }
    };

    let cards_left = ctx.cards_per_hand.saturating_sub(state.tricks_played);
    let is_large = cards_left >= 9;
    // Anytime progressive configuration:
    //   - <=8 cards: single exact full-depth Pareto DP pass
    //   - >=9 cards: streams fast Round 1 immediately, then refines with higher budget & 1-trick DP
    let cfg = SymbolicSuitPlayConfig {
        root_sure_tricks_budget: Some(if is_large { 600_000 } else { 400_000 }),
        max_splits: req.max_splits.unwrap_or(if cards_left >= 10 { 192 } else { 256 }),
        dd_win_node_budget: if cards_left >= 10 { 500_000 } else { 400_000 },
        dd_dead_node_budget: 80_000,
        dd_time_budget: None,
        flatten_time_budget: None,
        max_regions: None,
        dp_leaf_node_budget: 150_000,
        dp_node_budget: if is_large { 6_000_000 } else { 6_000_000 },
        dp_time_budget: None,
        max_front_size: 24,
        max_dp_tricks: if cards_left <= 8 { u8::MAX } else { 0 },
        tt_mb: 32,
    };

    // Canonicalize the first lead of each line to the highest touching equivalent card in the
    // active declarer-side hand (e.g. ♣K / ♣Q from ♣AKQ -> ♣A) so equivalent cards never split lines.
    let canonicalize_first = |card: Card| -> Card {
        if !state.current_player().is_declarer_side() {
            return card;
        }
        let p_idx = if state.current_player() == Player::North { 0 } else { 1 };
        let s_idx = card.suit().index();
        let hand_mask = state.ns_cards[p_idx][s_idx];
        if (hand_mask & (1u16 << card.rank())) == 0 {
            return card;
        }
        let other_mask = state.ns_cards[1 - p_idx][s_idx]
            | state.pinned_e[s_idx]
            | state.pinned_w[s_idx]
            | state.floating[s_idx];
        let mut top = card.rank();
        for r in (card.rank() + 1)..13 {
            let bit = 1u16 << r;
            if (other_mask & bit) != 0 {
                break;
            }
            if (hand_mask & bit) != 0 {
                top = r;
            }
        }
        Card::new(card.suit(), top)
    };

    let mut shape_totals_vec = vec![0.0f64; ctx.shapes.len()];
    let shape_totals: BTreeMap<String, f64> = {
        let mut map = BTreeMap::new();
        for s_idx in state.valid_shapes.iter_ones() {
            let mut one = state;
            one.valid_shapes = ShapeSet::EMPTY;
            one.valid_shapes.set(s_idx);
            let w = count_layouts(&one, &ctx) as f64;
            if w > 0.0 {
                shape_totals_vec[s_idx] = w;
                let sh = ctx.shapes[s_idx];
                map.insert(format!("{}-{}-{}-{}", sh[0], sh[1], sh[2], sh[3]), w);
            }
        }
        map
    };

    let build_response = |res: &SymbolicSuitPlayResult,
                          is_refining: bool,
                          refining_label: Option<String>|
     -> MaxProbResponse {
        let total = res.total_layouts.max(1) as f64;
        let dd_dead_pct = ((res.dd_dead_layouts as f64 / total) * 10000.0).round() / 100.0;
        let dd_unknown_pct = ((res.dd_unknown_layouts as f64 / total) * 10000.0).round() / 100.0;

        // Format declarer-side cards into natural bridge notation: one entry per trick
        // (just the lead / significant play), with partner's same-trick card in brackets
        // ONLY when interesting (honor discard, ruff, or overtaking/winning with an honor).
        let format_significant_leads = |raw_leads: &[Card]| -> Vec<String> {
            let mut out: Vec<String> = Vec::new();
            let mut cur = state;
            let mut idx = 0usize;
            let mut cur_trick_id = cur.tricks_played;
            let mut cur_trick_first: Option<Card> = None;
            let mut def_moves = Vec::with_capacity(16);

            for _step in 0..16 {
                if idx >= raw_leads.len() || out.len() >= 3 {
                    break;
                }
                if cur.current_player().is_declarer_side() {
                    let raw_c = raw_leads[idx];
                    let mv = if idx == 0 { canonicalize_first(raw_c) } else { raw_c };
                    let led_suit = cur.led_suit().unwrap_or(mv.suit());
                    if cur.tricks_played != cur_trick_id || cur_trick_first.is_none() {
                        // First declarer-side card on this trick
                        cur_trick_id = cur.tricks_played;
                        cur_trick_first = Some(mv);
                        out.push(format_card_pretty(mv));
                    } else if let Some(first_c) = cur_trick_first {
                        // Partner's card on the SAME trick — only annotate in brackets if interesting!
                        let is_discard = mv.suit() != led_suit && Some(mv.suit()) != ctx.trump;
                        let is_ruff = mv.suit() != led_suit && Some(mv.suit()) == ctx.trump;
                        let is_overtake =
                            mv.suit() == first_c.suit() && mv.rank() > first_c.rank() && mv.rank() >= 8;
                        if let Some(last) = out.last_mut() {
                            if is_discard && mv.rank() >= 8 {
                                *last = format!("{} (discarding {})", last, format_card_pretty(mv));
                            } else if is_ruff {
                                *last = format!("{} (ruffing {})", last, format_card_pretty(mv));
                            } else if is_overtake {
                                *last = format!("{} ({})", last, format_card_pretty(mv));
                            }
                        }
                    }
                    idx += 1;
                    // Advance state using the raw card so legality matches exact hand masks
                    let Some(next) = cur.apply_move(&ctx, raw_c) else {
                        break;
                    };
                    cur = next;
                } else {
                    def_moves.clear();
                    cur.legal_moves_equiv(&ctx, &mut def_moves);
                    let chosen = def_moves.iter().copied().min_by_key(|c| {
                        let off_suit = cur.led_suit().is_some_and(|ls| c.suit() != ls) as u8;
                        (off_suit, c.rank())
                    });
                    let Some(d) = chosen else {
                        break;
                    };
                    let Some(next) = cur.apply_move(&ctx, d) else {
                        break;
                    };
                    cur = next;
                }
            }
            if out.is_empty() && !raw_leads.is_empty() {
                out.push(format_card_pretty(canonicalize_first(raw_leads[0])));
            }
            out
        };

        let to_line = |c: &sure_tricks_engine::SingleDummyCombination| -> MaxProbLineJson {
            let mut clauses: Vec<String> = c.clauses.iter().map(|cl| cl.format(&ctx)).collect();
            if clauses.is_empty() && c.layouts == res.total_layouts && c.layouts > 0 {
                clauses.push("All valid opponent layouts (100% Sure Tricks)".to_string());
            }
            let fail_clauses: Vec<String> =
                if c.layouts > 0 && c.layouts < res.total_layouts {
                compute_fail_clauses(&state, &ctx, c)
                    .iter()
                    .map(|cl| cl.format(&ctx))
                    .collect()
            } else {
                Vec::new()
            };
            let first_card = c.leads.first().map(|&card| canonicalize_first(card));
            let formatted_leads = format_significant_leads(&c.leads);
            let mut win_by_shape = vec![0.0f64; ctx.shapes.len()];
            for st in &c.states {
                for s_idx in st.valid_shapes.iter_ones() {
                    let mut one = *st;
                    one.valid_shapes = ShapeSet::EMPTY;
                    one.valid_shapes.set(s_idx);
                    let w = count_layouts(&one, &ctx) as f64;
                    if w > 0.0 {
                        let cap = shape_totals_vec[s_idx];
                        win_by_shape[s_idx] =
                            (win_by_shape[s_idx] + w).min(if cap > 0.0 { cap } else { w });
                    }
                }
            }
            let mut shape_wins: BTreeMap<String, f64> = BTreeMap::new();
            for (s_idx, &w) in win_by_shape.iter().enumerate() {
                if w > 0.0 {
                    let sh = ctx.shapes[s_idx];
                    shape_wins.insert(format!("{}-{}-{}-{}", sh[0], sh[1], sh[2], sh[3]), w);
                }
            }
            MaxProbLineJson {
                prob_pct: (c.prob_pct * 100.0).round() / 100.0,
                leads: formatted_leads,
                first_move: first_card.map(format_card),
                clauses,
                fail_clauses,
                shape_wins,
                gains_over_best_pct: None,
                gives_up_vs_best_pct: None,
                tree: None,
            }
        };

        fn convert_tree_node(
            node: &StrategyTreeNode,
            root_card_override: Option<Card>,
        ) -> LineTreeNodeJson {
            let card = root_card_override.unwrap_or(node.card);
            LineTreeNodeJson {
                player: match node.player {
                    Player::North => "North".to_string(),
                    Player::South => "South".to_string(),
                    Player::East => "East".to_string(),
                    Player::West => "West".to_string(),
                },
                card: format_card_pretty(card),
                branches: node
                    .branches
                    .iter()
                    .map(|b| LineTreeBranchJson {
                        defense: b.defense.clone(),
                        next: convert_tree_node(&b.next, None),
                    })
                    .collect(),
            }
        }

        let tree_budget = if cards_left >= 10 { 60_000 } else { 30_000 };
        let mut best_line = to_line(&res.best_combination);
        if !is_refining {
            if let Some(t) = extract_strategy_tree(
                &state,
                &res.best_combination,
                &ctx,
                req.target,
                3,
                tree_budget,
            ) {
                let canon_root = res.best_combination.leads.first().map(|&c| canonicalize_first(c));
                best_line.tree = Some(convert_tree_node(&t, canon_root));
            }
        }
        let best_move = best_line.first_move.clone();
        let best_prob_pct = best_line.prob_pct;

        // True Double-Dummy ceiling (upper bound): total minus proven DD-dead layouts.
        // Never clamp against best_prob_pct — if SD ever exceeded DD ceiling, surface the bug loudly.
        let dd_ceiling_layouts = res.total_layouts.saturating_sub(res.dd_dead_layouts);
        let dd_win_pct = ((dd_ceiling_layouts as f64 / total) * 10000.0).round() / 100.0;
        let invariant_err = if dd_ceiling_layouts < res.best_combination.layouts {
            Some(format!(
                "Internal soundness invariant violated: SD ({}) > DD ceiling ({}) out of {}",
                res.best_combination.layouts, dd_ceiling_layouts, res.total_layouts
            ))
        } else {
            None
        };

        let mut move_probs = BTreeMap::new();
        if let Some(ref fm) = best_line.first_move {
            move_probs.insert(fm.clone(), best_line.prob_pct);
        }

        let mut alt_lines = Vec::new();
        let mut seen_prefixes: std::collections::HashSet<(String, String)> =
            std::collections::HashSet::new();
        if let Some(ref fm) = best_line.first_move {
            seen_prefixes.insert((
                fm.clone(),
                best_line.leads.get(1).cloned().unwrap_or_default(),
            ));
        }
        let intersect_root_states_count = |a: &State, b: &State| -> u128 {
            let valid_shapes = a.valid_shapes.and(b.valid_shapes);
            if valid_shapes.is_empty() {
                return 0;
            }
            let mut inter = *a;
            inter.valid_shapes = valid_shapes;
            for s in 0..4 {
                let pe = a.pinned_e[s] | b.pinned_e[s];
                let pw = a.pinned_w[s] | b.pinned_w[s];
                if (pe & pw) != 0 {
                    return 0;
                }
                let all_opp = a.floating[s] | a.pinned_e[s] | a.pinned_w[s];
                inter.pinned_e[s] = pe;
                inter.pinned_w[s] = pw;
                inter.floating[s] = all_opp & !(pe | pw);
            }
            count_layouts(&inter, &ctx)
        };

        for c in &res.alt_combinations {
            let rounded_pct = (c.prob_pct * 100.0).round() / 100.0;
            if let Some(&raw_first) = c.leads.first() {
                let fm = format_card(canonicalize_first(raw_first));
                let entry = move_probs.entry(fm).or_insert(0.0);
                if rounded_pct > *entry {
                    *entry = rounded_pct;
                }
            }
            if alt_lines.len() >= 3 || rounded_pct < 2.0 {
                continue;
            }
            // Compute exact symmetric difference vs Best line (gains & gives-up %) via symbolic state intersection
            let mut overlap: u128 = 0;
            for sa in &c.states {
                for sb in &res.best_combination.states {
                    overlap = overlap.saturating_add(intersect_root_states_count(sa, sb));
                }
            }
            let overlap = overlap.min(c.layouts).min(res.best_combination.layouts);
            let gains_layouts = c.layouts.saturating_sub(overlap);
            if gains_layouts == 0 {
                continue;
            }
            let mut ln = to_line(c);
            let gives_up_layouts = res.best_combination.layouts.saturating_sub(overlap);
            ln.gains_over_best_pct = Some(((gains_layouts as f64 / total) * 1000.0).round() / 10.0);
            ln.gives_up_vs_best_pct =
                Some(((gives_up_layouts as f64 / total) * 1000.0).round() / 10.0);
            if let Some(ref fm) = ln.first_move {
                let key = (fm.clone(), ln.leads.get(1).cloned().unwrap_or_default());
                if seen_prefixes.contains(&key) {
                    continue;
                }
                seen_prefixes.insert(key);
            }
            if !is_refining {
                if let Some(t) = extract_strategy_tree(&state, c, &ctx, req.target, 3, tree_budget) {
                    let canon_root = c.leads.first().map(|&card| canonicalize_first(card));
                    ln.tree = Some(convert_tree_node(&t, canon_root));
                }
            }
            alt_lines.push(ln);
        }

        MaxProbResponse {
            target: req.target,
            total_layouts: res.total_layouts.to_string(),
            dd_win_pct,
            dd_dead_pct,
            dd_unknown_pct,
            best_prob_pct,
            best_move,
            best_line,
            alt_lines,
            move_probs,
            shape_totals: shape_totals.clone(),
            elapsed_ms: Date::now() - start_ms,
            is_refining: Some(is_refining),
            refining_label,
            error: invariant_err,
        }
    };

    let res = if let Some(ref cb) = on_progress {
        let mut last_emit_ms = start_ms;
        let mut last_emit_layouts = 0u128;
        solve_symbolic_suitplay_anytime(&state, &ctx, req.target, &cfg, |snap, is_ref, label| {
            let now_ms = Date::now();
            let improved = snap.best_combination.layouts > last_emit_layouts;
            if is_ref && !improved && now_ms - last_emit_ms < 450.0 {
                return;
            }
            last_emit_ms = now_ms;
            last_emit_layouts = snap.best_combination.layouts;
            let snap_resp = build_response(snap, is_ref, Some(label.to_string()));
            if let Ok(js_snap) = to_js_value(&snap_resp) {
                let _ = cb.call1(&JsValue::NULL, &js_snap);
            }
        })
    } else {
        solve_symbolic_suitplay(&state, &ctx, req.target, &cfg)
    };

    let resp = build_response(&res, false, None);
    to_js_value(&resp)
}
