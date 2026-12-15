pub mod gpu_charts;
pub mod optimizer;

pub use gpu_charts::{render_roc_pr_card, render_shap_bars, render_threshold_curve_canvas};
pub use optimizer::{
    ConfusionMatrix, CurvePoint, EvaluationMetrics, OptimizeObjective, PresortedThresholdEngine,
    ScoreDataOrigin, ThresholdCurve101, ThresholdEvaluation, generate_synthetic_scores_100k,
    metrics_from_matrix,
};
