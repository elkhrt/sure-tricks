#[cfg(feature = "serde")]
pub mod api;
pub mod count;
pub mod dd;
pub mod dominance;
pub mod exact_oracle;
pub mod exact_sd;
pub mod hash;
pub mod quick_tricks;
pub mod region_algebra;
pub mod solver;
pub mod spec;
pub mod state;
mod strict_profile;
pub mod tt;
pub mod types;
pub mod union_solver;
pub mod worklist_sd;

#[cfg(test)]
mod oracle;

pub use count::count_layouts;
pub use dd::{DdSolver, DdState};
pub use dominance::{
    can_ever_make, can_ever_make_fast, coalesce_flat_clauses, compare_two_plays, CompareReport, DdSplitPred,
    DominanceConfig, DominanceResult, FlatClause, PlayComparison, WitnessLayout,
};
pub use exact_oracle::{
    enumerate_weighted_worlds, solve_exact_sd, strategy_wins_concrete, ExactSdConfig,
    ExactSdResult, Strategy, WeightedWorld, WorldBitSet,
};
pub use exact_sd::{
    extract_strategy_tree, solve_symbolic_suitplay, solve_symbolic_suitplay_anytime,
    AnytimeSuitPlayConfig, AnytimeSuitPlayPhase, AnytimeSuitPlaySnapshot, SingleDummyCombination,
    StrategyTreeBranch, StrategyTreeNode,
};
pub use hash::{FastHashMap, FastHashSet, FastHasher};
pub use region_algebra::{add_state_shape_counts, compute_fail_clauses, intersect_states_count};
pub use solver::{SolveConfig, SolveResult, Solver};
pub use spec::{
    format_conditions, format_conditions_for_state, specify_play_regions, LineSpecification, RegionSummary,
    SpecConfig, SplitCondition,
};
pub use state::{RootContext, State};
pub use types::{parse_hand, Card, DealProblem, Player, Suit};
#[cfg(not(target_arch = "wasm32"))]
pub use union_solver::{
    certify_following_hints_combo_top, certify_following_hints_profile,
    certify_following_hints_profile_bounds,
};
pub use union_solver::{can_make_union, can_make_union_following_hints};
pub use worklist_sd::WorklistSymbolicSuitPlay;
