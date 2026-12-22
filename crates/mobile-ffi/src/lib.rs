//! Thin C-ABI JSON bridge for iOS/Android forwarding to `sure_tricks_engine::api`.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use serde::de::DeserializeOwned;
use serde::Serialize;
pub use sure_tricks_engine::api::{
    ComparePlaysRequest, ComparePlaysResponse, InspectResponse, LineTreeBranchJson,
    LineTreeNodeJson, MaxProbLineJson, MaxProbRequest, MaxProbResponse, RegionSummaryJson,
    ShapeMatrixRequest, ShapeMatrixResponse, ShapeRowJson, SolveRequest, SolveResponse,
    SpecifyPlayRequest, SpecifyPlayResponse, WitnessJson,
};
use sure_tricks_engine::api;

fn into_raw_c_string(s: String) -> *mut c_char {
    match CString::new(s) {
        Ok(cs) => cs.into_raw(),
        Err(err) => {
            let sanitized: Vec<u8> = err.into_vec().into_iter().filter(|&b| b != 0).collect();
            CString::new(sanitized)
                .expect("sanitized string contains no NUL bytes")
                .into_raw()
        }
    }
}

fn serialize_to_c_string<T: Serialize>(val: &T) -> *mut c_char {
    let json = serde_json::to_string(val)
        .unwrap_or_else(|e| format!("{{\"error\":\"Serialization error: {e}\"}}"));
    into_raw_c_string(json)
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("Internal solver panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("Internal solver panic: {s}")
    } else {
        "Internal solver panic".to_string()
    }
}

unsafe fn run_ffi_endpoint<Req, Resp>(
    req_json: *const c_char,
    req_name: &'static str,
    on_err: impl Fn(String, f64) -> Resp,
    handler: impl FnOnce(Req, &dyn Fn() -> f64) -> Resp,
) -> *mut c_char
where
    Req: DeserializeOwned,
    Resp: Serialize,
{
    let result = catch_unwind(AssertUnwindSafe(|| {
        let start = Instant::now();
        let now_ms = || start.elapsed().as_secs_f64() * 1000.0;
        if req_json.is_null() {
            return on_err("Null request pointer".to_string(), 0.0);
        }
        let req_str = match CStr::from_ptr(req_json).to_str() {
            Ok(s) => s,
            Err(e) => return on_err(format!("Invalid UTF-8 in request: {e}"), now_ms()),
        };
        let req: Req = match serde_json::from_str(req_str) {
            Ok(r) => r,
            Err(e) => return on_err(format!("Invalid {req_name}: {e}"), now_ms()),
        };
        handler(req, &now_ms)
    }));
    match result {
        Ok(resp) => serialize_to_c_string(&resp),
        Err(payload) => serialize_to_c_string(&on_err(panic_message(payload), 0.0)),
    }
}

/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_solve_json(req_json: *const c_char) -> *mut c_char {
    run_ffi_endpoint(
        req_json,
        "SolveRequest",
        api::solve_error_response,
        |req, now| api::solve_deal(req, now, |_, _| {}),
    )
}

/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_validate_json(req_json: *const c_char) -> *mut c_char {
    run_ffi_endpoint(
        req_json,
        "SolveRequest",
        |err, _| api::inspect_error_response(err),
        |req, _| api::validate_and_inspect(req),
    )
}

/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_compare_json(req_json: *const c_char) -> *mut c_char {
    run_ffi_endpoint(
        req_json,
        "ComparePlaysRequest",
        |err, ms| api::compare_error_response(String::new(), String::new(), 0, ms, err),
        |req, now| api::compare_plays(req, now),
    )
}

/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_shape_matrix_json(req_json: *const c_char) -> *mut c_char {
    run_ffi_endpoint(
        req_json,
        "ShapeMatrixRequest",
        |err, ms| api::shape_matrix_error_response(0, ms, err),
        |req, now| api::analyze_by_shape(req, now, |_, _| {}),
    )
}

/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_specify_json(req_json: *const c_char) -> *mut c_char {
    run_ffi_endpoint(
        req_json,
        "SpecifyPlayRequest",
        |err, ms| api::specify_error_response(String::new(), 0, ms, err),
        |req, now| api::specify_play(req, now),
    )
}

/// # Safety
/// `req_json` must be either null or a valid pointer to a NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_max_prob_json(req_json: *const c_char) -> *mut c_char {
    run_ffi_endpoint(
        req_json,
        "MaxProbRequest",
        |err, ms| api::max_prob_error_response(0, ms, err),
        |req, now| api::solve_max_prob(req, now, false, |_| {}),
    )
}

/// # Safety
/// `ptr` must be either null or a pointer returned by one of the `sure_tricks_*_json` functions
/// that has not yet been freed.
#[no_mangle]
pub unsafe extern "C" fn sure_tricks_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        let _ = CString::from_raw(ptr);
    }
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

    #[test]
    fn test_max_prob_json_and_midtrick_touching_canonicalization() {
        // Mid-trick: West led SQ into North's SKJ (South S2 + HAK, opp SAQT + H654).
        // SK makes 3 tricks iff SA is in West (4/10 = 40%), while SJ (ducking SQ) is distinct
        // from SK because SQ sits between them in `trick_cards[0]`.
        let req = r#"{
            "north": "KJ.3..",
            "south": "2.AK..",
            "oppCards": "AQT.654..",
            "trump": "NT",
            "lead": "W",
            "pinnedEast": [],
            "pinnedWest": ["SQ"],
            "eastSuitMin": [0, 0, 0, 0],
            "eastSuitMax": [3, 3, 0, 0],
            "playedCards": ["SQ"],
            "target": 3
        }"#;
        let c_req = CString::new(req).unwrap();
        let raw = unsafe {
            let ptr = sure_tricks_max_prob_json(c_req.as_ptr());
            assert!(!ptr.is_null());
            let s = CStr::from_ptr(ptr).to_str().unwrap().to_owned();
            sure_tricks_free_string(ptr);
            s
        };
        let resp: MaxProbResponse = serde_json::from_str(&raw).unwrap();
        assert!(resp.error.is_none(), "unexpected error: {:?}", resp.error);
        assert_eq!(resp.best_move.as_deref(), Some("SK"));
        assert!((resp.best_prob_pct - 40.0).abs() < 1e-6, "got {}", resp.best_prob_pct);

        // Mid-trick avoidance/endplay where `SJ` (duck!) and `SK` (cover!) are strictly distinct
        // non-dominated lines across the in-trick `SQ` (West led SQ into North's SKJ, South S3+HAQ,
        // opp SAQT+HK98, target 2): ducking `SJ` keeps West on lead to lead into `HAQ` (or forces
        // East to overtake with `SA`, establishing `SK`), strictly beating `SK` when `SA∈E, HK∈W`!
        // Under the pre-fix `canonicalize_first` (which omitted `trick_cards`), `SJ` was wrongly
        // rewritten to `SK`.
        let both_req = r#"{
            "north": "KJ.2..",
            "south": "3.AQ..",
            "oppCards": "AQT.K98..",
            "trump": "NT",
            "lead": "W",
            "pinnedEast": [],
            "pinnedWest": ["SQ"],
            "eastSuitMin": [0, 0, 0, 0],
            "eastSuitMax": [3, 3, 0, 0],
            "playedCards": ["SQ"],
            "target": 2
        }"#;
        let c_dd = CString::new(both_req).unwrap();
        let dd_raw = unsafe {
            let ptr = sure_tricks_max_prob_json(c_dd.as_ptr());
            let s = CStr::from_ptr(ptr).to_str().unwrap().to_owned();
            sure_tricks_free_string(ptr);
            s
        };
        let dd_resp: MaxProbResponse = serde_json::from_str(&dd_raw).unwrap();
        assert!(dd_resp.error.is_none(), "{:?}", dd_resp.error);
        assert_eq!(dd_resp.move_probs.get("SK").copied(), Some(70.0));
        assert_eq!(dd_resp.move_probs.get("SJ").copied(), Some(30.0));

        // Verify direct State::canonicalize_touching_card keeps SJ distinct from SK when SQ is on table,
        // while collapsing KQ -> K when nothing sits between them.
        use sure_tricks_engine::{parse_hand, Card, DealProblem, Player, RootContext};
        let (ctx, st0) = RootContext::build(&DealProblem {
            north: parse_hand("KJ.KQ..").unwrap(),
            south: parse_hand("32.32..").unwrap(),
            opp_cards: parse_hand("AQT9.A654..").unwrap(),
            trump: None,
            lead: Player::West,
            pinned_east: [0; 4],
            pinned_west: parse_hand("Q...").unwrap(),
            allowed_east_shapes: None,
        })
        .unwrap();
        let mid = st0.apply_move(&ctx, Card::parse("SQ").unwrap()).unwrap();
        assert_eq!(mid.canonicalize_touching_card(Card::parse("SJ").unwrap()), Card::parse("SJ").unwrap());
        assert_eq!(mid.canonicalize_touching_card(Card::parse("SK").unwrap()), Card::parse("SK").unwrap());
        let (ctx2, st2) = RootContext::build(&DealProblem {
            north: parse_hand("KJ.KQ..").unwrap(),
            south: parse_hand("32.32..").unwrap(),
            opp_cards: parse_hand("AQT9.A654..").unwrap(),
            trump: None,
            lead: Player::North,
            pinned_east: [0; 4],
            pinned_west: [0; 4],
            allowed_east_shapes: None,
        })
        .unwrap();
        let _ = ctx2;
        assert_eq!(st2.canonicalize_touching_card(Card::parse("HQ").unwrap()), Card::parse("HK").unwrap());
    }
}
