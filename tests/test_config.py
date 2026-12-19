"""Tests for :class:`schemaloom.config.RunConfig` — the config surface every interface shares."""

from __future__ import annotations

import inspect

import pytest

from schemaloom.config import RunConfig
from schemaloom.pipeline import generate_dataset


def test_pipeline_kwargs_carry_every_knob() -> None:
    config = RunConfig(
        seed=7,
        row_overrides={"user": 3},
        provider="openai",
        model="gpt-4o-mini",
        output_format="sql",
        output_target="sqlite:///dataset.db",
        batch_size=10,
    )
    kwargs = config.to_pipeline_kwargs()

    assert kwargs["seed"] == 7
    assert kwargs["row_overrides"] == {"user": 3}
    assert kwargs["batch_size"] == 10
    assert kwargs["output_format"] == "sql"
    assert kwargs["output_target"] == "sqlite:///dataset.db"
    assert kwargs["provider_config"].provider == "openai"
    assert kwargs["provider_config"].model == "gpt-4o-mini"


def test_row_overrides_are_copied_not_shared() -> None:
    overrides = {"user": 3}
    kwargs = RunConfig(row_overrides=overrides).to_pipeline_kwargs()
    kwargs["row_overrides"]["user"] = 99

    assert overrides == {"user": 3}


def test_every_kwarg_is_a_real_pipeline_parameter() -> None:
    """A knob the pipeline does not accept would fail only at run time, in a worker thread."""
    accepted = set(inspect.signature(generate_dataset).parameters)

    assert set(RunConfig().to_pipeline_kwargs()) <= accepted


def test_plausibility_flag_reaches_the_pipeline() -> None:
    assert RunConfig().to_pipeline_kwargs()["check_plausibility"] is False
    assert RunConfig(check_plausibility=True).to_pipeline_kwargs()["check_plausibility"] is True


def test_endpoint_and_reasoning_reach_the_provider_config() -> None:
    config = RunConfig(api_base=" http://localhost:8080/v1 ", reasoning=True)
    provider_config = config.to_pipeline_kwargs()["provider_config"]

    assert provider_config.api_base == "http://localhost:8080/v1"
    assert provider_config.reasoning is True
    assert RunConfig().to_pipeline_kwargs()["provider_config"].reasoning is False


def test_a_credential_in_the_base_url_is_refused_without_repeating_it() -> None:
    with pytest.raises(ValueError) as excinfo:
        RunConfig(api_base="http://user:hunter2@localhost:8080/v1")

    assert "hunter2" not in str(excinfo.value)
