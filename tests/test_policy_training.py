from __future__ import annotations

import math
from datetime import date
from pathlib import Path
import random

import numpy as np
import torch
import pytest

from pytaaadl_rl.features import FeatureNormalizer
from pytaaadl_rl.policy import (
    CausalConv1d,
    StockSelectionPolicy,
    plackett_luce_log_probability,
    sample_portfolio_action,
    sample_plackett_luce,
)
from pytaaadl_rl.training import (
    ReinforceTrainer,
    TrainingConfig,
    TrainingDecision,
    masked_bce,
    pairwise_ranking_loss,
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
@pytest.mark.parametrize("relative_score_weight", [0.0, 0.7])
def test_mps_training_multiple_batches_and_checkpoint(relative_score_weight: float) -> None:
    config = TrainingConfig(
        device="mps", seed=7, batch_size=1, number_stocks=2,
        minimum_selection_probability=0.0,
        relative_score_weight=relative_score_weight,
    )
    trainer = ReinforceTrainer(StockSelectionPolicy(), config)
    decision = TrainingDecision(
        stock_features=torch.randn(4, 8, 9),
        global_context=torch.zeros(3),
        labels=torch.tensor([1.0, 0.0, 1.0, 0.0]),
        label_mask=torch.tensor([True, False, True, True]),
        reward=0.02,
        horizon_gains=torch.tensor([0.1, 0.0, -0.1, 0.2]),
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


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
@pytest.mark.parametrize("cutoff", [0.0, 0.3])
def test_mps_sample_log_probability_and_gradient_match_cpu(cutoff: float) -> None:
    torch.use_deterministic_algorithms(True)
    probabilities = torch.tensor([0.7, 0.2, 0.8, 0.4], device="mps", requires_grad=True)
    action = sample_plackett_luce(
        probabilities, number_stocks=2, minimum_selection_probability=cutoff,
        generator=torch.Generator(device="mps").manual_seed(7),
    )
    evaluated = plackett_luce_log_probability(probabilities, action.ordered_indexes)
    sampled_grad = torch.autograd.grad(action.log_probability, probabilities)[0]
    evaluated_grad = torch.autograd.grad(evaluated, probabilities)[0]

    cpu_probabilities = probabilities.detach().cpu().requires_grad_()
    expected = plackett_luce_log_probability(cpu_probabilities, action.ordered_indexes)
    expected_grad = torch.autograd.grad(expected, cpu_probabilities)[0]
    eligible = cpu_probabilities.detach() > cutoff
    eligible_indexes = torch.nonzero(eligible).flatten().tolist()
    eligible_action = tuple(eligible_indexes.index(index) for index in action.ordered_indexes)
    expected_sample = plackett_luce_log_probability(
        cpu_probabilities[eligible], eligible_action
    )
    expected_sample_grad = torch.autograd.grad(expected_sample, cpu_probabilities)[0]
    torch.testing.assert_close(evaluated.cpu(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(action.log_probability.cpu(), expected_sample, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(sampled_grad.cpu(), expected_sample_grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(evaluated_grad.cpu(), expected_grad, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_pairwise_ranking_loss_and_gradient_match_cpu() -> None:
    torch.use_deterministic_algorithms(True)
    logits = torch.tensor([0.3, -0.5, 0.1, 0.8], requires_grad=True)
    gains = torch.tensor([0.2, 0.1, 0.2, 0.3])
    mask = torch.tensor([True, True, True, True])
    expected = pairwise_ranking_loss(logits, gains, mask)
    expected.backward()

    mps_logits = logits.detach().to("mps").requires_grad_()
    actual = pairwise_ranking_loss(mps_logits, gains, mask)
    actual.backward()
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(mps_logits.grad.cpu(), logits.grad, rtol=1e-5, atol=1e-6)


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


def test_policy_exposure_head_is_opt_in_and_backward_compatible() -> None:
    fixed = StockSelectionPolicy()
    learned = StockSelectionPolicy(number_stocks=3)
    context = torch.tensor([0.4, 0.8, 0.1])

    with pytest.raises(RuntimeError, match="no learned exposure head"):
        fixed.forward_exposure_logits(context)
    assert learned.forward_exposure_logits(context).shape == (4,)
    assert not any("exposure_head" in name for name in fixed.state_dict())


def test_joint_portfolio_action_supports_zero_partial_and_full_exposure() -> None:
    probabilities = torch.tensor([0.2, 0.4, 0.6, 0.8])

    for chosen in range(4):
        exposure_logits = torch.full((4,), -1000.0)
        exposure_logits[chosen] = 1000.0
        action = sample_portfolio_action(
            probabilities,
            exposure_logits,
            number_stocks=3,
            generator=torch.Generator().manual_seed(7),
        )
        assert action.exposure_slots == chosen
        assert len(action.ordered_indexes) == chosen
        assert action.exposure_log_probability is not None
        assert action.stock_log_probability is not None
        torch.testing.assert_close(
            action.log_probability,
            action.exposure_log_probability + action.stock_log_probability,
        )
        assert torch.isfinite(action.log_probability)
    assert sample_portfolio_action(
        probabilities,
        torch.tensor([1000.0, -1000.0, -1000.0, -1000.0]),
        number_stocks=3,
    ).all_cash


def test_joint_portfolio_action_masks_exposure_above_support() -> None:
    action = sample_portfolio_action(
        torch.tensor([0.7, 0.8]),
        torch.tensor([0.0, 0.0, 0.0, 0.0]),
        number_stocks=3,
        generator=torch.Generator().manual_seed(5),
    )

    assert action.exposure_slots <= 2
    assert len(action.ordered_indexes) == action.exposure_slots


def test_learned_exposure_all_cash_has_policy_gradient_and_checkpoint() -> None:
    config = TrainingConfig(
        seed=13,
        batch_size=2,
        number_stocks=2,
        probability_loss_weight=0.0,
        relative_score_weight=0.0,
        l2_weight=0.0,
        risk_adjusted_objective_weight=0.0,
        exposure_mode="learned",
        exposure_entropy_weight=0.01,
    )
    trainer = ReinforceTrainer(
        StockSelectionPolicy(number_stocks=2), config
    )
    decisions = tuple(
        TrainingDecision(
            stock_features=torch.tensor(
                [[[value] * 9, [value + 1] * 9]], dtype=torch.float32
            ).repeat(2, 1, 1),
            global_context=torch.tensor([value, 1.0, value / 2]),
            labels=torch.zeros(2),
            label_mask=torch.zeros(2, dtype=torch.bool),
            reward=reward,
        )
        for value, reward in ((0.2, 0.05), (0.8, -0.01))
    )
    from pytaaadl_rl import training

    original = training.sample_portfolio_action

    def all_cash(probabilities, exposure_logits, **kwargs):
        del kwargs
        log_probability = torch.log_softmax(exposure_logits, dim=0)[0]
        zero = probabilities.sum() * 0.0
        return training.SampledAction(
            (),
            (),
            log_probability,
            exposure_slots=0,
            exposure_log_probability=log_probability,
            stock_log_probability=zero,
            exposure_probability=float(
                torch.softmax(exposure_logits, dim=0)[0].detach()
            ),
        )

    training.sample_portfolio_action = all_cash
    try:
        result = trainer.train_episodes((decisions,))
    finally:
        training.sample_portfolio_action = original
    assert result.all_cash_action_fraction == 1.0
    assert torch.isfinite(result.exposure_policy_gradient)
    assert result.exposure_head_gradient_norm > 0.0
    restored = ReinforceTrainer(
        StockSelectionPolicy(number_stocks=2), config
    )
    restored.load_checkpoint(trainer.checkpoint())
    assert restored.checkpoint_hash() == trainer.checkpoint_hash()


def test_learned_calibration_uses_argmax_exposure(monkeypatch) -> None:
    config = TrainingConfig(
        seed=4,
        number_stocks=2,
        exposure_mode="learned",
    )
    trainer = ReinforceTrainer(
        StockSelectionPolicy(number_stocks=2), config
    )
    monkeypatch.setattr(
        trainer.model,
        "forward_logits",
        lambda features, context: torch.tensor([0.9, 0.1]),
    )
    monkeypatch.setattr(
        trainer.model,
        "forward_exposure_logits",
        lambda context: torch.tensor([-20.0, 0.0, 20.0]),
    )
    decision = TrainingDecision(
        stock_features=torch.zeros(2, 4, 9),
        global_context=torch.zeros(3),
        labels=torch.zeros(2),
        label_mask=torch.zeros(2, dtype=torch.bool),
        reward=0.0,
    )

    metrics = trainer.evaluate_calibration(
        ((decision,),), minimum_selection_probability=0.99
    )

    assert metrics["mean_exposure_slots"] == 2.0
    assert metrics["all_cash_decisions"] == 0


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


def test_calibration_selects_by_clipped_logits_after_exclusion_filter(monkeypatch) -> None:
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
    assert selected == [("AAA", "BBB")]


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


def test_pairwise_ranking_loss_uses_higher_gain_as_winner() -> None:
    gains = torch.tensor([0.20, 0.05])

    wrong_order = pairwise_ranking_loss(torch.tensor([-1.0, 1.0]), gains)
    right_order = pairwise_ranking_loss(torch.tensor([1.0, -1.0]), gains)

    assert right_order < wrong_order


def test_pairwise_ranking_loss_ignores_ties_and_masked_stocks() -> None:
    logits = torch.tensor([3.0, -2.0, 1.0])
    gains = torch.tensor([0.2, 0.1, 0.2])

    assert pairwise_ranking_loss(logits, gains).item() == pytest.approx(
        (
            torch.nn.functional.softplus(torch.tensor(-5.0))
            + torch.nn.functional.softplus(torch.tensor(-3.0))
        ).item()
        / 2
    )
    assert pairwise_ranking_loss(
        logits, gains, torch.tensor([False, True, False])
    ).item() == 0.0
    assert pairwise_ranking_loss(
        logits, torch.tensor([0.2, 0.1, 0.0]), torch.tensor([True, False, True])
    ).item() == pytest.approx(
        torch.nn.functional.softplus(torch.tensor(-2.0)).item()
    )
    assert pairwise_ranking_loss(
        torch.tensor([1.0]), torch.tensor([0.1])
    ).item() == 0.0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_pairwise_ranking_loss_keeps_float64_gains_off_mps() -> None:
    logits = torch.tensor([1.0, -1.0], device="mps")
    gains = torch.tensor([0.2, 0.1], dtype=torch.float64)

    loss = pairwise_ranking_loss(logits, gains)

    assert loss.device.type == "mps"
    assert loss.item() == pytest.approx(
        torch.nn.functional.softplus(torch.tensor(-2.0)).item()
    )


def test_relative_ranking_update_moves_winner_logit_above_loser() -> None:
    config = TrainingConfig(
        seed=12,
        number_stocks=2,
        batch_size=1,
        probability_loss_weight=0.0,
        relative_score_weight=0.1,
        l2_weight=0.0,
        risk_adjusted_objective_weight=0.0,
    )
    trainer = ReinforceTrainer(StockSelectionPolicy(), config)
    decision = TrainingDecision(
        stock_features=torch.arange(2 * 4 * 9, dtype=torch.float32).reshape(
            2, 4, 9
        ) / 100.0,
        global_context=torch.zeros(3),
        labels=torch.tensor([0.0, 0.0]),
        label_mask=torch.ones(2, dtype=torch.bool),
        reward=0.0,
        horizon_gains=torch.tensor([0.2, -0.1]),
    )
    before = trainer.model.forward_logits(
        decision.stock_features, decision.global_context
    ).detach()

    result = trainer.train_episodes(((decision,),))

    after = trainer.model.forward_logits(
        decision.stock_features, decision.global_context
    ).detach()
    assert (after[0] - after[1]) > (before[0] - before[1])
    assert result.relative_ranking_loss >= 0


def test_disabled_ranking_matches_pre_change_fixture_update() -> None:
    fixtures = Path(__file__).parent / "fixtures"
    legacy = torch.load(
        fixtures / "pre_relative_score_checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )
    expected = torch.load(
        fixtures / "pre_relative_score_update.pt",
        map_location="cpu",
        weights_only=False,
    )
    config = TrainingConfig(seed=23, device="cpu", number_stocks=2)
    trainer = ReinforceTrainer(
        StockSelectionPolicy(), config, initialize_parameters=False
    )
    trainer.load_checkpoint(legacy)
    decision = TrainingDecision(
        stock_features=torch.arange(2 * 4 * 9, dtype=torch.float32).reshape(
            2, 4, 9
        ) / 100.0,
        global_context=torch.tensor([1.0, 0.5, 0.25]),
        labels=torch.tensor([1.0, 0.0]),
        label_mask=torch.tensor([True, True]),
        reward=0.01,
    )
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.get_rng_state().clone()

    result = trainer.train_episodes(((decision,),))

    actual = trainer.checkpoint()
    torch.testing.assert_close(result.loss, expected["loss"])
    assert actual["baseline"] == expected["baseline"]
    assert torch.equal(actual["generator_state"], expected["generator_state"])
    for key, value in actual["model_state_dict"].items():
        torch.testing.assert_close(value, expected["model_state_dict"][key])
    for name, parameter in trainer.model.named_parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(
                parameter.grad.cpu(), expected["model_gradients"][name]
            )
    assert random.getstate() == python_rng
    assert np.random.get_state()[0] == numpy_rng[0]
    for left, right in zip(np.random.get_state()[1], numpy_rng[1], strict=True):
        assert left == right
    assert np.random.get_state()[2:] == numpy_rng[2:]
    assert torch.equal(torch.get_rng_state(), torch_rng)

    actual_optimizer = actual["optimizer_state_dict"]
    expected_optimizer = expected["optimizer_state_dict"]
    assert actual_optimizer.keys() == expected_optimizer.keys()
    assert actual_optimizer["state"].keys() == expected_optimizer["state"].keys()
    for key in actual_optimizer["state"]:
        assert actual_optimizer["state"][key].keys() == expected_optimizer["state"][key].keys()
        for state_key in actual_optimizer["state"][key]:
            actual_value = actual_optimizer["state"][key][state_key]
            expected_value = expected_optimizer["state"][key][state_key]
            if isinstance(actual_value, torch.Tensor):
                torch.testing.assert_close(actual_value, expected_value)
            else:
                assert actual_value == expected_value


def test_incompatible_resume_rejects_different_ranking_objective() -> None:
    checkpoint = ReinforceTrainer(
        StockSelectionPolicy(), TrainingConfig(relative_score_weight=0.1)
    ).checkpoint()

    with pytest.raises(ValueError, match="training objective.*relative_score_weight"):
        ReinforceTrainer(
            StockSelectionPolicy(), TrainingConfig(relative_score_weight=0.0)
        ).load_checkpoint(checkpoint)

    inference = ReinforceTrainer(
        StockSelectionPolicy(), TrainingConfig(relative_score_weight=0.0)
    )
    inference.load_checkpoint(checkpoint, inference_only=True)
