"""Configuration for the interpretable Phase 1 attention model."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PitchConfig:
    """Pitch dimensions and coordinate parsing settings."""

    length_m: float = 105.0
    width_m: float = 68.0
    normalized_coordinates: bool | None = None


@dataclass(frozen=True)
class VelocityConfig:
    """Settings for central-difference velocity estimation."""

    smoothing_window: int = 5
    max_speed_mps: float = 12.0
    acceleration_smoothing_window: int = 5
    max_acceleration_mps2: float = 15.0
    max_time_gap_s: float = 0.2


@dataclass(frozen=True)
class ReactionConfig:
    """Weights and scales for estimated player-directed reaction."""

    lookback_seconds: float = 0.4
    closing_scale_mps: float = 4.0
    distance_decrease_scale_m: float = 1.5
    comparison_scale_mps: float = 3.0
    engagement_window_s: float = 1.0
    follow_after_release_window_s: float = 1.2
    carry_speed_threshold_mps: float = 1.0
    closing_weight: float = 0.20
    distance_decrease_weight: float = 0.15
    player_vs_ball_weight: float = 0.15
    ball_engagement_weight: float = 0.10
    displacement_weight: float = 0.15
    attacker_has_ball_weight: float = 0.10
    follow_after_release_weight: float = 0.10
    zone_entry_weight: float = 0.05


@dataclass(frozen=True)
class AttentionConfig:
    """Settings for proximity and defender-attention calculations."""

    sigma_m: float = 5.0
    alpha: float = 0.18
    beta: float = 0.50
    max_closing_velocity_mps: float = 8.0
    max_velocity_multiplier: float = 2.25
    max_displacement_multiplier: float = 1.75
    max_attention_per_defender: float = 3.50
    actively_closing_threshold_mps: float = 0.5
    nearby_distances_m: tuple[float, ...] = (3.0, 5.0, 8.0, 12.0)


@dataclass(frozen=True)
class DisplacementConfig:
    """Block-relative defender displacement settings."""

    local_lookback_seconds: float = 1.0
    structural_baseline_seconds: float = 3.0
    local_normalization_scale_m: float = 3.0
    structural_normalization_scale_m: float = 4.0


@dataclass(frozen=True)
class ExpectedGravityConfig:
    """Rule-based baseline weights in non-negative Raw Gravity units."""

    base_attention: float = 0.04
    goal_proximity_weight: float = 0.18
    centrality_weight: float = 0.10
    on_ball_weight: float = 0.18
    ball_proximity_weight: float = 0.10
    nearby_density_weight: float = 0.24
    attacking_third_weight: float = 0.10
    penalty_area_weight: float = 0.22
    transition_weight: float = 0.06
    player_speed_weight: float = 0.04
    team_possession_weight: float = 0.04
    block_motion_weight: float = 0.04
    max_expected_gravity: float = 2.50


@dataclass(frozen=True)
class InvolvementWindowConfig:
    """Rules for grouping frame samples into football involvements."""

    attention_threshold: float = 0.35
    max_gap_seconds: float = 0.35
    ball_progress_lookahead_seconds: float = 2.0
    ball_progress_threshold_m: float = 3.0


@dataclass(frozen=True)
class SpaceCreatedConfig:
    """Settings for the separate teammate-space proxy."""

    lookback_seconds: float = 1.0
    meaningful_gain_m: float = 0.5
    gain_normalization_m: float = 3.0
    compactness_normalization_m: float = 3.0


@dataclass(frozen=True)
class DataConfidenceConfig:
    """Reliability weighting for detected, extrapolated, and missing positions."""

    extrapolated_position_weight: float = 0.65
    minimum_high_confidence_score: float = 0.70
    minimum_direct_detection_percentage: float = 50.0
    maximum_missing_defender_fraction: float = 0.30
    relevant_defender_radius_m: float = 12.0


@dataclass(frozen=True)
class AttackingPhaseConfig:
    """Eligibility rules for evaluating an attacker's defensive gravity."""

    attacking_half_start_fraction: float = 0.50
    transition_min_ball_x_fraction: float = 0.25
    transition_window_s: float = 8.0
    transition_min_progress_m: float = 5.0
    transition_forward_speed_mps: float = 1.5
    active_zone_distance_m: float = 25.0
    defender_attachment_radius_m: float = 12.0
    advanced_lane_backtrack_m: float = 15.0
    threatening_run_speed_mps: float = 1.5
    threatening_run_forward_speed_mps: float = 0.5


@dataclass(frozen=True)
class InvolvementConfig:
    """Ball-proximity approximations and analysis filters."""

    on_ball_distance_m: float = 1.5
    near_ball_distance_m: float = 8.0


@dataclass(frozen=True)
class AnalysisConfig:
    """Complete configuration for one Phase 1 analysis."""

    pitch: PitchConfig = field(default_factory=PitchConfig)
    velocity: VelocityConfig = field(default_factory=VelocityConfig)
    reaction: ReactionConfig = field(default_factory=ReactionConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    displacement: DisplacementConfig = field(default_factory=DisplacementConfig)
    expected_gravity: ExpectedGravityConfig = field(
        default_factory=ExpectedGravityConfig
    )
    involvement: InvolvementConfig = field(default_factory=InvolvementConfig)
    involvement_windows: InvolvementWindowConfig = field(
        default_factory=InvolvementWindowConfig
    )
    space_created: SpaceCreatedConfig = field(default_factory=SpaceCreatedConfig)
    data_confidence: DataConfidenceConfig = field(
        default_factory=DataConfidenceConfig
    )
    attacking_phase: AttackingPhaseConfig = field(
        default_factory=AttackingPhaseConfig
    )
