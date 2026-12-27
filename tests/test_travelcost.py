import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime
from scipy.stats import nbinom, poisson

import travelcost as tc
from travelcost.likelihood import FAMILIES, SAMPLING, loglike_terms, sample_mean


def onsite_data(n=1500, seed=0, a=0.8):
    rng = np.random.default_rng(seed)
    cost, inc = rng.gamma(4, 1 / 0.13, n), rng.normal(0.2, 1, n)
    m = np.exp(1 - 0.03 * cost + 0.2 * inc) * (1 + a)
    size = 1 / a + 1
    y = 1 + rng.poisson(rng.gamma(size, m / size))
    return pd.DataFrame({"trips": y, "cost": cost, "income": inc})


F = "trips ~ cost + income"


@pytest.mark.parametrize("sampling", SAMPLING)
@pytest.mark.parametrize("family", ["negbin", "negbin1"])
@pytest.mark.parametrize("la", [None, -3.0, 0.5, 4.0])
def test_densities_add_up_to_one_and_give_the_stated_mean(sampling, la, family):
    eta = 0.3
    y = np.arange(0 if sampling == "household" else 1, 60000 if la == 4.0 else 4000, dtype=float)
    p = np.exp(loglike_terms(y, np.full_like(y, eta), la, sampling, family)[0])
    assert p.sum() == pytest.approx(1, abs=1e-6)
    assert (p * y).sum() == pytest.approx(sample_mean(eta, la, sampling, family), rel=1e-4)


def test_densities_match_scipy():
    y, mu, a = np.arange(1.0, 30), 2.5, 0.7
    eta = np.full_like(y, np.log(mu))
    np.testing.assert_allclose(loglike_terms(y, eta, None, "onsite")[0], poisson.logpmf(y - 1, mu))
    r = 1 / a + 1
    m = mu * (1 + a)
    np.testing.assert_allclose(
        loglike_terms(y, eta, np.log(a), "onsite")[0], nbinom.logpmf(y - 1, r, r / (r + m))
    )


@pytest.mark.parametrize("sampling", SAMPLING)
@pytest.mark.parametrize("family", FAMILIES)
def test_derivatives(sampling, family):
    for y in (1.0, 7.0):
        for eta in (-2.0, 1.5):
            la = 0.4 if family != "poisson" else None

            def f(t, y=y, la=la):
                return loglike_terms(y, t[0], t[1] if la is not None else None, sampling, family)[0]

            _, de, da = loglike_terms(y, eta, la, sampling, family)
            num = approx_fprime(np.array([eta, la or 0.0]), f, 1e-6)
            assert de == pytest.approx(num[0], abs=1e-4)
            if la is not None:
                assert da == pytest.approx(num[1], abs=1e-4)


@pytest.mark.parametrize("how", ["likelihood", "weights"])
def test_onsite_finds_the_true_value(how):
    d = onsite_data(20000)
    r = tc.TravelCostModel(F, d, "cost", "onsite", onsite_method=how).fit()
    assert r.converged
    assert r.consumer_surplus().per_trip == pytest.approx(1 / 0.03, rel=0.06)
    assert r.alpha == pytest.approx(0.8, rel=0.15)


def test_money_units_scale_the_value():
    d = onsite_data()
    a = tc.TravelCostModel(F, d, "cost", "onsite").fit()
    b = tc.TravelCostModel(F, d.assign(cost=d.cost * 1000), "cost", "onsite").fit()
    assert b.loglike == pytest.approx(a.loglike, abs=1e-6)
    x, y = a.consumer_surplus(), b.consumer_surplus()
    assert (y.per_trip, y.lower, y.upper) == pytest.approx(
        (1000 * x.per_trip, 1000 * x.lower, 1000 * x.upper), rel=1e-4
    )


def test_surplus_methods_and_total():
    r = tc.TravelCostModel(F, onsite_data(), "cost", "onsite").fit()
    f, k = r.consumer_surplus(), r.consumer_surplus(method="krinsky-robb")
    assert f.lower < f.per_trip < f.upper
    assert (k.lower, k.upper) == pytest.approx((f.lower, f.upper), rel=0.02)
    assert f.total(1000)["value"] == pytest.approx(1000 * f.per_trip)
    with pytest.raises(ValueError):
        r.consumer_surplus(method="other")


def test_no_upper_limit_when_slope_is_weak():
    text = str(tc.ConsumerSurplus(1.0, 0.5, np.inf, 0.95, "fieller"))
    assert "no upper limit" in text
    from travelcost.welfare import surplus_interval

    assert surplus_interval(-1.0, 1.0, 0.95, "fieller", 1, 0)[1] == np.inf
    assert surplus_interval(-1.0, 1.0, 0.95, "krinsky-robb", 10000, 0)[1] == np.inf


def test_positive_cost_slope_is_reported_and_blocked():
    d = onsite_data()
    d["cost"] = 100 - d["cost"]
    with pytest.warns(UserWarning, match="not negative"):
        r = tc.TravelCostModel(F, d, "cost", "onsite").fit()
    with pytest.raises(ValueError, match="no value"):
        r.consumer_surplus()
    assert "Note" in r.summary()


def test_poisson_like_data_give_a_note():
    rng = np.random.default_rng(1)
    c = rng.uniform(0, 50, 400)
    y = rng.binomial(8, np.exp(-0.03 * c - 0.3))
    d = pd.DataFrame({"trips": y, "cost": c})
    with pytest.warns(UserWarning, match="alpha went to zero"):
        r = tc.TravelCostModel("trips ~ cost", d, "cost", "household").fit()
    p = tc.TravelCostModel("trips ~ cost", d, "cost", "household", "poisson").fit()
    assert r.params["cost"] == pytest.approx(p.params["cost"], rel=1e-3)
    assert r.overdispersion_test()["p_value"] == pytest.approx(1, abs=0.51)


def test_bad_input():
    d = onsite_data(50)
    M = tc.TravelCostModel
    with pytest.raises(ValueError, match="zero trips"):
        M(F, d.assign(trips=0), "cost", "onsite")
    with pytest.raises(ValueError, match="whole numbers"):
        M(F, d.assign(trips=1.5), "cost", "onsite")
    with pytest.raises(ValueError, match="not a plain term"):
        M("trips ~ np.log(cost)", d, "cost", "onsite")
    with pytest.raises(ValueError, match="copies"):
        M(F + " + c2", d.assign(c2=2 * d.cost), "cost", "onsite")
    with pytest.raises(ValueError, match="sampling"):
        M(F, d, "cost", "other")
    with pytest.raises(ValueError, match="needs sampling"):
        M(F, d, "cost", "truncated", onsite_method="weights")
    with pytest.raises(ValueError, match="needs se"):
        M(F, d, "cost", "onsite", onsite_method="weights").fit(se="hessian")
    with pytest.warns(UserWarning, match="No one"):
        M(F, d, "cost", "household")


def test_missing_rows_and_clusters():
    d = onsite_data(300)
    d.loc[[3, 9], "income"] = np.nan
    g = pd.Series(np.arange(300) // 3, index=d.index)
    m = tc.TravelCostModel(F, d, "cost", "onsite")
    assert m.n_dropped == 2
    assert m.fit(se="cluster", groups=g).se["cost"] > 0
    with pytest.raises(ValueError, match="pandas Series"):
        m.fit(se="cluster", groups=g.to_numpy())
    # One person in each group gives the robust result, with a small factor.
    one = m.fit(se="cluster", groups=pd.Series(range(300), index=d.index))
    np.testing.assert_allclose(one.se, m.fit(se="robust").se * np.sqrt(298 / 297), rtol=1e-8)


def test_predict_on_new_rows():
    r = tc.TravelCostModel(F, onsite_data(), "cost", "onsite").fit()
    new = pd.DataFrame({"cost": [10.0, 60.0], "income": [0.0, 0.0]})
    p = r.predict(new)
    assert p[0] > p[1]
    assert (r.predict(new, kind="sample") > p).all()


def test_compare_models():
    t = tc.compare_models(F, onsite_data(), "cost", "onsite")
    assert len(t) == 6
    assert t.loc["negbin, weights", "surplus"] == pytest.approx(1 / 0.03, rel=0.4)
    assert len(tc.compare_models(F, onsite_data(), "cost", "truncated")) == 3


def test_comparison_survives_a_model_that_cannot_be_fitted(monkeypatch):
    real = tc.TravelCostModel.fit

    def fit(self, **kw):
        if self.family == "negbin1":
            raise RuntimeError("no clear best answer")
        return real(self, **kw)

    monkeypatch.setattr(tc.TravelCostModel, "fit", fit)
    t = tc.compare_models(F, onsite_data(), "cost", "truncated")
    assert np.isnan(t.loc["negbin1", "surplus"]) and "no clear" in t.loc["negbin1", "notes"]
    assert t.loc["negbin", "surplus"] > 0


def test_travel_cost():
    # 2 * 50 km * 10 / 4 people + 2 * 1 h * 150 * 1/3 + 50 fee
    assert tc.travel_cost(50, 10, 1, 150, fees=50, party_size=4) == pytest.approx(400)
    assert tc.travel_cost(50, 10, trip_share=0.5, round_trip=False) == 250
    s = tc.travel_cost(pd.Series([10.0, np.nan]), 5)
    assert s.name == "travel_cost" and s[0] == 100 and np.isnan(s[1])
    for bad in ({"distance_km": -1}, {"party_size": 0}, {"trip_share": 2}):
        with pytest.raises(ValueError):
            tc.travel_cost(**{"distance_km": 1, "cost_per_km": 1, **bad})


def test_original_1995_form_recovers_known_values():
    rng = np.random.default_rng(5)
    n, a = 20000, 1.5
    cost = rng.gamma(4, 1 / 0.13, n)
    mu = np.exp(1 - 0.03 * cost)
    # On-site law: trips - 1 is negative binomial with size mu/a + 1, mean mu + a.
    size = mu / a + 1
    d = pd.DataFrame({"trips": 1 + rng.poisson(rng.gamma(size, (mu + a) / size)), "cost": cost})
    r = tc.TravelCostModel("trips ~ cost", d, "cost", "onsite", "negbin1").fit()
    assert r.params["cost"] == pytest.approx(-0.03, rel=0.05)
    assert r.alpha == pytest.approx(a, rel=0.05)


def test_zonal_matches_the_worked_example():
    # https://www.ecosystemvaluation.org/travel_costs.htm
    z = tc.zonal_travel_cost([400] * 4, [1000, 2000, 4000, 8000], [0, 10.5, 21, 42])
    assert z.intercept == pytest.approx(330, abs=0.5)
    assert z.slope == pytest.approx(-7.755, abs=5e-4)
    np.testing.assert_allclose(z.visits(np.array([10, 20, 30, 40, 50])), [954, 409, 129, 20, 0], atol=1.5)
    # The area under the curve, by counting thin slices.
    fee = np.linspace(0, z.choke_fee, 200001)
    assert z.surplus == pytest.approx(
        np.trapezoid(z.visits(fee), fee) if hasattr(np, "trapezoid") else np.trapz(z.visits(fee), fee),
        rel=1e-6,
    )
    s = tc.zonal_travel_cost([400] * 4, [1000, 2000, 4000, 8000], [0, 10.5, 21, 42], form="semilog")
    assert s.surplus == pytest.approx(s.visits(0) / -s.slope)
    assert s.per_visit == pytest.approx(-1 / s.slope)


def test_zonal_bad_input():
    with pytest.raises(ValueError, match="three zones"):
        tc.zonal_travel_cost([1, 2], [10, 10], [0, 1])
    with pytest.raises(ValueError, match="zero visits"):
        tc.zonal_travel_cost([5, 2, 0], [10, 10, 10], [0, 1, 2], form="semilog")
    with pytest.raises(ValueError, match="do not fall"):
        tc.zonal_travel_cost([1, 2, 3], [10, 10, 10], [0, 1, 2])
