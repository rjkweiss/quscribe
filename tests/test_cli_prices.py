"""
Price flags for the web app: a default for every API model, plus
per-model overrides.
"""

import argparse

import pytest

from quscribe.cli import _price_list_from_arguments
from quscribe.core.usage import ModelPricing
from quscribe.errors import InvalidInputError


def arguments(input_price=None, output_price=None, price=()):
    return argparse.Namespace(
        input_price=input_price, output_price=output_price, price=list(price)
    )


def test_no_prices_means_no_price_list() -> None:
    assert _price_list_from_arguments(arguments()) is None


def test_default_and_per_model_prices() -> None:
    prices = _price_list_from_arguments(arguments(
        2, 10, ["gpt-6.2-sol=1.5,6", " claude-opus-5-5 = 5, 25"]
    ))
    assert prices.price_for("claude-sonnet-5-5") == ModelPricing(2, 10)
    assert prices.price_for("gpt-6.2-sol") == ModelPricing(1.5, 6)
    assert prices.price_for("claude-opus-5-5") == ModelPricing(5, 25)


@pytest.mark.parametrize("bad", ["sonnet", "sonnet=2", "=2,10", "s=a,b"])
def test_malformed_price_is_rejected(bad) -> None:
    with pytest.raises(InvalidInputError):
        _price_list_from_arguments(arguments(price=[bad]))
