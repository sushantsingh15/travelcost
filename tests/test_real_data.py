"""Real data: boating trips to Lake Somerville, Texas (659 people).

The expected numbers are the published R results in the test output of the AER
package. They replicate Cameron and Trivedi (1998, Table 6.11) and Ozuna and
Gomez (1995, Table 2).
"""

import numpy as np
import pytest

import travelcost as tc

pytestmark = pytest.mark.network
F = "trips ~ quality + ski + income + userfee + costC + costS + costH"


@pytest.fixture(scope="module")
def lake():
    return tc.load_somerville()


def test_poisson_table(lake):
    r = tc.TravelCostModel(F, lake, "costS", "household", "poisson").fit()
    np.testing.assert_allclose(
        r.params, [0.26499, 0.47173, 0.41821, -0.11132, 0.89817, -0.00343, -0.04254, 0.03613], atol=6e-6
    )
    np.testing.assert_allclose(
        r.se, [0.09372, 0.01709, 0.05719, 0.01959, 0.07899, 0.00312, 0.00167, 0.00271], atol=6e-6
    )
    assert r.loglike == pytest.approx(-1529, abs=0.5)


def test_poisson_robust_errors(lake):
    r = tc.TravelCostModel(F, lake, "costS", "household", "poisson").fit(se="robust")
    np.testing.assert_allclose(
        r.se.iloc[:6], [0.43248, 0.04885, 0.19387, 0.05031, 0.24691, 0.01470], atol=1.5e-5
    )


def test_negative_binomial_table(lake):
    r = tc.TravelCostModel(F, lake, "costS", "household").fit()
    np.testing.assert_allclose(
        r.params, [-1.12194, 0.72200, 0.61214, -0.02606, 0.66917, 0.04801, -0.09269, 0.03884], atol=6e-6
    )
    assert r.loglike == pytest.approx(-825.6, abs=0.05)
    assert r.overdispersion_test()["p_value"] < 1e-10


def test_visitors_only_table(lake):
    v = lake[lake.trips > 0]
    r = tc.TravelCostModel(F, v, "costS", "truncated").fit()
    np.testing.assert_allclose(
        r.params, [0.8419, 0.1717, 0.6224, -0.0571, 0.5763, 0.0571, -0.0775, 0.0124], atol=6e-5
    )
    np.testing.assert_allclose(
        r.se, [0.3828, 0.0723, 0.1901, 0.0645, 0.3851, 0.0217, 0.0115, 0.0149], atol=6e-5
    )
    assert -r.log_alpha == pytest.approx(-0.5303, abs=6e-5)
    assert r.log_alpha_se == pytest.approx(0.2611, abs=1e-4)
