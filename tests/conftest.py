from types import SimpleNamespace

import pytest

from bess_agent import Tariff, make_index, synthetic_load, synthetic_prices, synthetic_pv


@pytest.fixture(scope="session")
def site():
    idx = make_index(2025)
    return SimpleNamespace(
        index=idx,
        load=synthetic_load(idx),
        pv=synthetic_pv(idx),
        spot=synthetic_prices(idx),
        tariff=Tariff(),
    )
