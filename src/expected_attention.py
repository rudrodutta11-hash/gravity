"""Interpretable expected defensive-attention baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import ExpectedGravityConfig


EXPECTED_FEATURE_COLUMNS = (
    "attacker_x",
    "attacker_y",
    "distance_to_goal_m",
    "distance_to_touchline_m",
    "centrality",
    "on_ball",
    "attacker_ball_distance_m",
    "ball_x",
    "ball_y",
    "defenders_within_8m",
    "attacking_third",
    "penalty_area",
    "transition_proxy",
    "attacker_speed_mps",
    "team_possession_proxy",
    "defensive_block_speed_mps",
    "ball_in_attacking_position",
    "attacking_transition",
)


@dataclass
class _NumpyRidgeRegressor:
    """Small deterministic Ridge implementation for the default baseline.

    Keeping the interpretable default on NumPy avoids making the core model
    depend on scikit-learn. The optional tree baselines still use sklearn.
    """

    alpha: float = 1.0
    medians: np.ndarray | None = None
    means: np.ndarray | None = None
    scales: np.ndarray | None = None
    coefficients: np.ndarray | None = None

    def fit(self, features: pd.DataFrame, target: pd.Series) -> "_NumpyRidgeRegressor":
        matrix = features.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        medians = np.nanmedian(matrix, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        missing = ~np.isfinite(matrix)
        matrix[missing] = np.take(medians, np.where(missing)[1])
        means = matrix.mean(axis=0)
        scales = matrix.std(axis=0)
        scales = np.where(scales > 1e-12, scales, 1.0)
        standardized = (matrix - means) / scales
        design = np.column_stack([np.ones(len(standardized)), standardized])
        penalty = np.eye(design.shape[1]) * self.alpha
        penalty[0, 0] = 0.0
        outcome = pd.to_numeric(target, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        self.coefficients = np.linalg.solve(
            design.T @ design + penalty,
            design.T @ outcome,
        )
        self.medians = medians
        self.means = means
        self.scales = scales
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if any(value is None for value in (self.medians, self.means, self.scales, self.coefficients)):
            raise RuntimeError("ridge model has not been fitted")
        matrix = features.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        missing = ~np.isfinite(matrix)
        matrix[missing] = np.take(self.medians, np.where(missing)[1])
        standardized = (matrix - self.means) / self.scales
        design = np.column_stack([np.ones(len(standardized)), standardized])
        return design @ self.coefficients


def rule_based_expected_gravity(
    frames: pd.DataFrame,
    config: ExpectedGravityConfig | None = None,
) -> pd.DataFrame:
    """Estimate ordinary contextual pressure with visible rule components."""

    config = config or ExpectedGravityConfig()
    pitch_length = frames.get(
        "pitch_length_m", pd.Series(105.0, index=frames.index)
    )
    goal_proximity = np.clip(
        1.0 - frames["distance_to_goal_m"] / pitch_length, 0.0, 1.0
    )
    centrality = np.clip(frames["centrality"], 0.0, 1.0)
    on_ball = frames["on_ball"].astype(float)
    ball_proximity = np.exp(
        -np.maximum(frames["attacker_ball_distance_m"].fillna(30.0), 0.0) / 8.0
    )
    nearby_density = np.clip(frames["defenders_within_8m"] / 4.0, 0.0, 1.0)
    attacking_third = frames["attacking_third"].astype(float)
    penalty_area = frames["penalty_area"].astype(float)
    transition = np.clip(
        frames.get("attacking_transition", frames["transition_proxy"])
        .fillna(0.0)
        .astype(float),
        0.0,
        1.0,
    )
    player_speed = np.clip(frames["attacker_speed_mps"].fillna(0.0) / 8.0, 0.0, 1.0)
    possession = np.clip(frames["team_possession_proxy"].fillna(0.5), 0.0, 1.0)
    block_motion = np.clip(
        frames["defensive_block_speed_mps"].fillna(0.0) / 6.0, 0.0, 1.0
    )
    components = pd.DataFrame(
        {
            "expected_base_component": config.base_attention,
            "expected_goal_proximity_component": config.goal_proximity_weight
            * goal_proximity,
            "expected_centrality_component": config.centrality_weight * centrality,
            "expected_on_ball_component": config.on_ball_weight * on_ball,
            "expected_ball_proximity_component": config.ball_proximity_weight
            * ball_proximity,
            "expected_nearby_density_component": config.nearby_density_weight
            * nearby_density,
            "expected_attacking_third_component": config.attacking_third_weight
            * attacking_third,
            "expected_penalty_area_component": config.penalty_area_weight
            * penalty_area,
            "expected_transition_component": config.transition_weight * transition,
            "expected_player_speed_component": config.player_speed_weight * player_speed,
            "expected_team_possession_component": config.team_possession_weight
            * possession,
            "expected_block_motion_component": config.block_motion_weight
            * block_motion,
        },
        index=frames.index,
    )
    components["expected_gravity"] = np.clip(
        components.sum(axis=1), 0.0, config.max_expected_gravity
    )
    return components


@dataclass
class LearnedExpectedGravityModel:
    """Optional context-only Expected Gravity model.

    Player identity is used only to exclude the target from training; it is
    never included as a predictor.
    """

    model_type: str = "ridge"
    model: Any | None = None
    feature_columns: tuple[str, ...] = EXPECTED_FEATURE_COLUMNS

    def fit(
        self,
        training_frames: pd.DataFrame,
        target_player: str | None = None,
    ) -> "LearnedExpectedGravityModel":
        """Fit on multiple-player frame data, excluding target where possible."""

        missing = [
            column
            for column in (*self.feature_columns, "raw_gravity")
            if column not in training_frames
        ]
        if missing:
            raise ValueError(f"training data is missing columns: {missing}")
        training = training_frames.copy()
        if target_player is not None and "player_id" in training:
            without_target = training.loc[training["player_id"] != target_player]
            if len(without_target) >= max(20, len(self.feature_columns) + 2):
                training = without_target
        if len(training) < len(self.feature_columns) + 2:
            raise ValueError("not enough comparison frames to fit expected attention")

        model_type = self.model_type.lower().replace("-", "_")
        if model_type == "ridge":
            estimator = _NumpyRidgeRegressor(alpha=1.0)
        elif model_type in {"random_forest", "gradient_boosting"}:
            try:
                from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
                from sklearn.impute import SimpleImputer
                from sklearn.pipeline import make_pipeline
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError(
                    "tree-based expected attention requires scikit-learn; install requirements.txt"
                ) from exc
            if model_type == "random_forest":
                estimator = make_pipeline(
                    SimpleImputer(),
                    RandomForestRegressor(
                        n_estimators=200,
                        min_samples_leaf=10,
                        random_state=42,
                        n_jobs=-1,
                    ),
                )
            else:
                estimator = make_pipeline(
                    SimpleImputer(),
                    GradientBoostingRegressor(
                        n_estimators=150,
                        max_depth=2,
                        min_samples_leaf=10,
                        random_state=42,
                    ),
                )
        else:
            raise ValueError("model_type must be ridge, random_forest, or gradient_boosting")
        estimator.fit(training[list(self.feature_columns)], training["raw_gravity"])
        self.model = estimator
        return self

    def predict(self, frames: pd.DataFrame) -> np.ndarray:
        """Predict non-negative expected attention for compatible context rows."""

        if self.model is None:
            raise RuntimeError("expected-attention model has not been fitted")
        missing = [column for column in self.feature_columns if column not in frames]
        if missing:
            raise ValueError(f"prediction data is missing columns: {missing}")
        return np.maximum(
            np.asarray(self.model.predict(frames[list(self.feature_columns)]), dtype=float),
            0.0,
        )
