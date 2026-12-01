from __future__ import annotations

import math
from datetime import date

import torch
import pytest

from pytaaadl_rl.features import FeatureNormalizer
from pytaaadl_rl.policy import (
    CausalConv1d,
    StockSelectionPolicy,
    plackett_luce_log_probability,
    sample_plackett_luce,
)
from pytaaadl_rl.training import (
    ReinforceTrainer,
    TrainingConfig,
    TrainingDecision,
    masked_bce,
    resolve_device,
    return_to_go,
    training_smoke_test,
)


def test_auto_device_selection_and_explicit_requests(monkeypatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto").type == "mps"
    assert resolve_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto").type == "cuda"
    with pytest.raises(RuntimeError, match="MPS was requested"):
        resolve_device("mps")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_training_multiple_batches_and_checkpoint() -> None:
    config = TrainingConfig(
        device="mps", seed=7, batch_size=1, number_stocks=2,
        minimum_selection_probability=0.0,
    )
    trainer = ReinforceTrainer(StockSelectionPolicy(), config)
    decision = TrainingDecision(
        stock_features=torch.randn(3, 8, 9),
        global_context=torch.zeros(3),
        labels=torch.tensor([1.0, 0.0, 1.0]),
        label_mask=torch.ones(3, dtype=torch.bool),
        reward=0.02,
    )
    result = trainer.train_episodes(((decision,), (decision,)))
    assert result.loss.device.type == "mps"
    assert torch.isfinite(result.loss)
    checkpoint = trainer.checkpoint()
    restored = ReinforceTrainer(StockSelectionPolicy(), config)
    restored.load_checkpoint(checkpoint)
    assert restored.checkpoint_hash() == trainer.checkpoint_hash()
    cpu_trainer = ReinforceTrainer(
        StockSelectionPolicy(), TrainingConfig(
            device="cpu", seed=7, batch_size=1, number_stocks=2,
            minimum_selection_probability=0.0,
        )
    )
    cpu_trainer.load_checkpoint(checkpoint, inference_only=True)
    with torch.no_grad():
        expected = restored.model(
            decision.stock_features.to("mps"), decision.global_context.to("mps")
        ).cpu()
        actual = cpu_trainer.model(decision.stock_features, decision.global_context)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    original_next = trainer.train_episodes(((decision,),))
    restored_next = restored.train_episodes(((decision,),))
    assert original_next.actions[0].ordered_indexes == restored_next.actions[0].ordered_indexes
    torch.testing.assert_close(original_next.loss, restored_next.loss)


def test_normalizer_fits_all_training_observations_only() -> None:
    train = torch.tensor(
        [
            [[1.0] * 9, [3.0] * 9],
            [[5.0] * 9, [7.0] * 9],
        ],
        dtype=torch.float32,
    )
    validation = torch.tensor([[[9.0] * 9]], dtype=torch.float32)

    normalizer = FeatureNormalizer.fit(train)
    transformed = normalizer(validation)

    assert normalizer.mean.tolist() == [4.0] * 9
    assert torch.isfinite(transformed).all()
    assert transformed[0, 0, 0] > 2.0


def test_policy_has_raw_sigmoid_output_for_each_eligible_symbol() -> None:
    torch.manual_seed(3)
    model = StockSelectionPolicy()
    features = torch.randn(4, 6, 9)
    probabilities = model(
        features,
        torch.tensor([0.2, 0.9, 0.1]),
        torch.tensor([True, False, True, True]),
    )

    assert probabilities.shape == (3,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_policy_exposes_logits_with_matching_masked_probabilities() -> None:
    model = StockSelectionPolicy()
    features = torch.randn(4, 6, 9)
    context = torch.tensor([0.2, 0.9, 0.1])
    mask = torch.tensor([True, False, True, True])
    logits = model.forward_logits(features, context, mask)
    torch.testing.assert_close(model(features, context, mask), torch.sigmoid(logits))
    torch.testing.assert_close(logits, model.forward_logits(features, context)[mask])
    assert model.forward_logits(features, context, torch.zeros(4, dtype=torch.bool)).shape == (0,)


def test_causal_convolution_does_not_observe_future_positions() -> None:
    layer = CausalConv1d(1, 1, kernel_size=3)
    with torch.no_grad():
        layer.weight.fill_(1.0)
        layer.bias.zero_()
    original = torch.arange(6, dtype=torch.float32).reshape(1, 1, 6)
    changed = original.clone()
    changed[:, :, 4:] += 1000.0

    before = layer(original)[0, 0]
    after = layer(changed)[0, 0]

    torch.testing.assert_close(before[:4], after[:4])
    assert before[0].item() == 0.0
    assert before[1].item() == 1.0
    assert before[2].item() == 3.0


def test_policy_supports_causal_and_same_padding_modes() -> None:
    features = torch.randn(3, 8, 9)
    context = torch.tensor([0.5, 1.0, 0.1])

    causal = StockSelectionPolicy(convolution_mode="causal")
    same = StockSelectionPolicy(convolution_mode="same")

    assert causal(features, context).shape == (3,)
    assert same(features, context).shape == (3,)
    assert causal.convolution_mode == "causal"
    assert same.convolution_mode == "same"


def test_plackett_luce_exact_probability_and_strict_threshold() -> None:
    probabilities = torch.tensor([0.1, 0.2, 0.7], dtype=torch.float64)
    expected = 0.7 / (0.1 + 0.2 + 0.7) * (0.2 / (0.1 + 0.2))
    actual = torch.exp(plackett_luce_log_probability(probabilities, (2, 1)))

    assert actual.item() == expected
    no_cash = sample_plackett_luce(
        torch.tensor([0.1, 0.5]), number_stocks=2
    )
    assert no_cash.all_cash
    assert no_cash.log_probability.item() == 0.0


def test_plackett_luce_seed_reproduces_sampled_order() -> None:
    probabilities = torch.tensor([0.51, 0.52, 0.53, 0.99])
    first = sample_plackett_luce(
        probabilities,
        number_stocks=3,
        generator=torch.Generator().manual_seed(11),
    )
    second = sample_plackett_luce(
        probabilities,
        number_stocks=3,
        generator=torch.Generator().manual_seed(11),
    )

    assert first.ordered_indexes == second.ordered_indexes


def test_reinforce_loss_helpers_and_checkpoint_are_finite() -> None:
    config = TrainingConfig(
        seed=7,
        batch_size=4,
        number_stocks=2,
        probability_loss_weight=1.0,
    )
    model = StockSelectionPolicy()
    trainer = ReinforceTrainer(model, config)
    decision = TrainingDecision(
        stock_features=torch.arange(4 * 5 * 9, dtype=torch.float32).reshape(4, 5, 9)
        / 100.0,
        global_context=torch.tensor([0.5, 1.0, 0.0]),
        labels=torch.tensor([1.0, 0.0, 1.0, 0.0]),
        label_mask=torch.tensor([True, True, True, False]),
        reward=0.02,
    )

    result = trainer.train_episodes(((decision,),))
    payload = trainer.checkpoint()

    assert return_to_go([1.0, 2.0], 0.5).tolist() == [2.0, 2.0]
    assert torch.isfinite(
        masked_bce(torch.tensor([0.2, 0.8]), torch.tensor([0.0, 1.0]))
    )
    assert torch.isfinite(result.loss)
    assert result.grad_norm >= 0
    assert payload["model_state_dict"]
    assert payload["normalizer"] is None


def test_training_exploration_ignores_inference_threshold(monkeypatch) -> None:
    observed_thresholds: list[float] = []
    from pytaaadl_rl.policy import SampledAction

    def capture(probabilities, **kwargs):
        observed_thresholds.append(kwargs["minimum_selection_probability"])
        return SampledAction(
            (0,),
            (float(probabilities[0].detach()),),
            torch.log(probabilities[0] / probabilities.sum()),
        )

    monkeypatch.setattr("pytaaadl_rl.training.sample_plackett_luce", capture)
    decision = TrainingDecision(
        stock_features=torch.randn(2, 4, 9),
        global_context=torch.zeros(3),
        labels=torch.tensor([1.0, 0.0]),
        label_mask=torch.ones(2, dtype=torch.bool),
        reward=0.01,
    )
    trainer = ReinforceTrainer(
        StockSelectionPolicy(),
        TrainingConfig(
            seed=2,
            batch_size=1,
            number_stocks=1,
            minimum_selection_probability=0.99,
        ),
    )

    trainer.train_episodes(((decision,),))

    assert observed_thresholds == [0.0]


def test_calibration_metrics_are_inference_only_and_measure_coverage() -> None:
    decision = TrainingDecision(
        stock_features=torch.randn(2, 4, 9),
        global_context=torch.zeros(3),
        labels=torch.tensor([1.0, 0.0]),
        label_mask=torch.ones(2, dtype=torch.bool),
        reward=0.01,
    )
    trainer = ReinforceTrainer(
        StockSelectionPolicy(),
        TrainingConfig(seed=4, number_stocks=1, minimum_selection_probability=0.5),
    )
    before = trainer.checkpoint_hash()

    metrics = trainer.evaluate_calibration(
        ((decision,),), minimum_selection_probability=0.5
    )

    assert metrics["decision_count"] == 1
    assert metrics["portfolio_return"] == pytest.approx(
        math.expm1(0.01), rel=1e-6
    )
    assert 0.0 <= metrics["probability_bce"] < 2.0
    assert 0.0 <= metrics["selection_coverage"] <= 1.0
    assert 0 <= metrics["all_cash_decisions"] <= 1
    assert metrics["risk_metric"] == "sortino"
    assert "risk_adjusted_objective" in metrics
    assert trainer.checkpoint_hash() == before


def test_calibration_selects_by_logits_after_probability_and_exclusion_filters(monkeypatch) -> None:
    trainer = ReinforceTrainer(
        StockSelectionPolicy(),
        TrainingConfig(seed=4, number_stocks=2, commission_bps=0.0, slippage_bps=0.0),
    )
    monkeypatch.setattr(
        trainer.model, "forward_logits",
        lambda features, context: torch.tensor([20.0, 28.0, 24.0, 30.0]),
    )
    decision = TrainingDecision(
        stock_features=torch.zeros(4, 4, 9),
        global_context=torch.zeros(3),
        labels=torch.ones(4),
        label_mask=torch.ones(4, dtype=torch.bool),
        reward=0.0,
        symbols=("AAA", "BBB", "CCC", "DDD"),
        fill_date=date(2020, 1, 2),
        next_fill_date=date(2020, 2, 3),
        fill_prices={"AAA": 10.0, "BBB": 10.0, "CCC": 10.0, "DDD": 10.0},
        next_fill_prices={"AAA": 10.0, "BBB": 10.0, "CCC": 10.0, "DDD": 10.0},
        reward_excluded_symbols=("DDD",),
    )
    from pytaaadl_rl import training

    original = training.rebalance
    selected = []

    def capture(state, selection, *args, **kwargs):
        selected.append(selection.ordered_symbols)
        return original(state, selection, *args, **kwargs)

    monkeypatch.setattr(training, "rebalance", capture)
    trainer.evaluate_calibration(((decision,),), minimum_selection_probability=0.5)
    assert selected == [("BBB", "CCC")]


def test_fixed_seed_reproduces_training_and_checkpoint_hash() -> None:
    def run() -> tuple[tuple[int, ...], str]:
        config = TrainingConfig(
            seed=19,
            number_stocks=1,
            minimum_selection_probability=0.0,
            batch_size=1,
        )
        trainer = ReinforceTrainer(StockSelectionPolicy(), config)
        decision = TrainingDecision(
            stock_features=torch.randn(3, 4, 9),
            global_context=torch.zeros(3),
            labels=torch.tensor([0.0, 1.0, 0.0]),
            label_mask=torch.ones(3, dtype=torch.bool),
            reward=0.05,
        )
        result = trainer.train_episodes(((decision,),))
        return result.actions[0].ordered_indexes, trainer.checkpoint_hash()

    assert run() == run()


def test_tiny_training_smoke_has_finite_updates() -> None:
    features = torch.randn(4, 8, 9)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])

    result = training_smoke_test(
        stock_features=features,
        labels=labels,
        epochs=3,
        config=TrainingConfig(
            seed=2,
            batch_size=1,
            number_stocks=2,
            minimum_selection_probability=0.0,
            l2_weight=0.0,
        ),
    )

    assert torch.isfinite(result.loss)
    assert torch.isfinite(result.probability_bce)
