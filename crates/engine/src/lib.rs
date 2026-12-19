pub mod count;
pub mod dd;
pub mod dominance;
pub mod exact_sd;
pub mod quick_tricks;
pub mod solver;
pub mod spec;
pub mod state;
pub mod tt;
pub mod types;
pub mod worklist_sd;

#[cfg(test)]
mod oracle;

pub use count::count_layouts;
pub use dd::{DdSolver, DdState};
pub use dominance::{
    can_ever_make, can_ever_make_fast, check_dd_dominance, coalesce_flat_clauses,
    compare_two_plays, solve_symbolic_dd_partition, CompareReport, DdDecisionTree, DdFormula,
    DdSplitPred, DominanceConfig, DominanceResult, FlatClause, PlayComparison, SymbolicDdConfig,
    SymbolicDdPartition, WitnessLayout,
};
pub use exact_sd::{
    can_strategy_ever_win, cegar_single_dummy, compute_fail_clauses, count_weighted_layouts,
    defense_can_beat,
    defense_can_beat_causal, enumerate_weighted_worlds, evaluate_strategy,
    extend_combination_over_uncovered, grow_best_move_union_lb, re_solve_suitplay_with_weights, run_symbolic_suitplay_dp,
    score_combination_weighted, solve_best_move_cegar, solve_core_sieve, solve_exact_sd,
    solve_symbolic_core_sieve, solve_symbolic_suitplay, solve_symbolic_suitplay_anytime,
    solve_top_down_sd_coalesce,
    strategy_wins_concrete, transport_win_sets, AnytimeBestMoveReport, AnytimeBestMoveSolver,
    AnytimeMoveEval, AnytimeStepAction, AnytimeSuitPlayConfig, AnytimeSuitPlayPhase,
    AnytimeSuitPlaySnapshot, AnytimeSymbolicSuitPlay, BestMoveCegarResult, CausalRefutation, CegarSdConfig,
    CegarSdResult, CoalescedSdBlock, CoreSieveConfig, CoreSieveResult, CoreSieveState,
    ExactSdConfig, ExactSdResult, FailureLeafCapture, MoveCegarEval, SingleDummyCombination,
    Strategy, StrategyEvalConfig, StrategyEvalResult, SymbolicCoreSieveState,
    SymbolicSuitPlayConfig, SymbolicSuitPlayResult, TopDownSdConfig, TopDownSdResult,
    WeightedWorld, WinSetRegion, WinSetTemplate, WorldBitSet,
};
pub use solver::{SolveConfig, SolveResult, Solver};
pub use worklist_sd::WorklistSymbolicSuitPlay;
pub use spec::{
    format_conditions, format_conditions_for_state, specify_play_regions, LineSpecification,
    RegionSummary, SpecConfig,
    SplitCondition,
};
pub use state::{RootContext, State};
pub use types::{parse_hand, Card, DealProblem, Player, Suit};
