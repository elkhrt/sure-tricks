//! Thin WebAssembly (`wasm-bindgen`) bindings forwarding to `sure_tricks_engine::api`.

use js_sys::{Date, Function};
use serde::Serialize;
use sure_tricks_engine::api::{
    self, ComparePlaysRequest, MaxProbRequest, ShapeMatrixRequest, SolveRequest,
    SpecifyPlayRequest,
};
use wasm_bindgen::prelude::*;

fn to_js_value<T: Serialize>(val: &T) -> Result<JsValue, JsValue> {
    let serializer = serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true);
    val.serialize(&serializer)
        .map_err(|e| JsValue::from_str(&format!("Serialization error: {e}")))
}

#[wasm_bindgen]
pub fn solve_deal(req_js: JsValue, on_progress: Option<Function>) -> Result<JsValue, JsValue> {
    let req: SolveRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid SolveRequest: {e}")))?;
    let resp = api::solve_deal(req, Date::now, |target, nodes| {
        if let Some(ref cb) = on_progress {
            let _ = cb.call2(
                &JsValue::NULL,
                &JsValue::from_f64(target as f64),
                &JsValue::from_f64(nodes as f64),
            );
        }
    });
    to_js_value(&resp)
}

#[wasm_bindgen]
pub fn compare_plays(req_js: JsValue) -> Result<JsValue, JsValue> {
    let req: ComparePlaysRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid ComparePlaysRequest: {e}")))?;
    to_js_value(&api::compare_plays(req, Date::now))
}

#[wasm_bindgen]
pub fn validate_and_inspect(req_js: JsValue) -> Result<JsValue, JsValue> {
    let req: SolveRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid SolveRequest: {e}")))?;
    to_js_value(&api::validate_and_inspect(req))
}

#[wasm_bindgen]
pub fn analyze_by_shape(
    req_js: JsValue,
    on_progress: Option<Function>,
) -> Result<JsValue, JsValue> {
    let req: ShapeMatrixRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid ShapeMatrixRequest: {e}")))?;
    let resp = api::analyze_by_shape(req, Date::now, |done, total| {
        if let Some(ref cb) = on_progress {
            let _ = cb.call2(
                &JsValue::NULL,
                &JsValue::from_f64(done as f64),
                &JsValue::from_f64(total as f64),
            );
        }
    });
    to_js_value(&resp)
}

#[wasm_bindgen]
pub fn specify_play(req_js: JsValue) -> Result<JsValue, JsValue> {
    let req: SpecifyPlayRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid SpecifyPlayRequest: {e}")))?;
    to_js_value(&api::specify_play(req, Date::now))
}

#[wasm_bindgen]
pub fn solve_max_prob(req_js: JsValue) -> Result<JsValue, JsValue> {
    solve_max_prob_with_progress(req_js, None)
}

#[wasm_bindgen]
pub fn solve_max_prob_with_progress(
    req_js: JsValue,
    on_progress: Option<Function>,
) -> Result<JsValue, JsValue> {
    let req: MaxProbRequest = serde_wasm_bindgen::from_value(req_js)
        .map_err(|e| JsValue::from_str(&format!("Invalid MaxProbRequest: {e}")))?;
    let stream = on_progress.is_some();
    let resp = api::solve_max_prob(req, Date::now, stream, |partial| {
        if let Some(ref cb) = on_progress {
            if let Ok(val) = to_js_value(partial) {
                let _ = cb.call1(&JsValue::NULL, &val);
            }
        }
    });
    to_js_value(&resp)
}
