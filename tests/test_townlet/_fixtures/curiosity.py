"""Declarations used by provider tests that do not exercise a production pack."""

from townlet.config.drive_as_code import INTRINSIC_CONFIG_ADAPTER, IntrinsicStrategyConfig


def declare_intrinsic(
    strategy: str,
    *,
    scope: str,
    base_weight: float = 0.1,
    apply_modifiers: tuple[str, ...] = (),
    initial_weight: float = 0.4,
    feature_dim: int = 4,
    learning_rate: float = 0.001,
    predictor_batch_size: int = 2,
    threshold: float = 100.0,
    decay_rate: float = 0.9,
    min_weight: float = 0.01,
    min_survival_fraction: float = 0.1,
    survival_window: int = 10,
    hidden_dim: int = 8,
    inverse_weight: float = 0.8,
    forward_weight: float = 0.2,
    quantization_width: float = 0.125,
    max_entries: int = 16,
) -> IntrinsicStrategyConfig:
    if strategy == "none":
        return INTRINSIC_CONFIG_ADAPTER.validate_python({"strategy": strategy})
    payload = dict(
        strategy=strategy,
        scope=scope,
        base_weight=base_weight,
        apply_modifiers=list(apply_modifiers),
        initial_weight=initial_weight,
    )
    predictor = {
        "feature_dim": feature_dim,
        "learning_rate": learning_rate,
        "predictor_batch_size": predictor_batch_size,
    }
    if strategy in ("rnd", "adaptive_rnd"):
        payload["rnd_config"] = predictor
    if strategy == "adaptive_rnd":
        payload["adaptive_config"] = dict(
            threshold=threshold,
            decay_rate=decay_rate,
            min_weight=min_weight,
            min_survival_fraction=min_survival_fraction,
            survival_window=survival_window,
        )
    if strategy == "count_based":
        payload["count_config"] = dict(quantization_width=quantization_width, max_entries=max_entries)
    if strategy == "icm":
        payload["icm_config"] = dict(predictor, hidden_dim=hidden_dim, inverse_weight=inverse_weight, forward_weight=forward_weight)
    return INTRINSIC_CONFIG_ADAPTER.validate_python(payload)
