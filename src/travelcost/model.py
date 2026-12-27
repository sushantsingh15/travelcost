"""Fit travel cost models."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from formulaic import model_matrix
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from .likelihood import FAMILIES, SAMPLING, loglike_terms, sample_mean
from .welfare import ConsumerSurplus, surplus_interval

# alpha can be large when few people take part, so the limits are wide.
_ALPHA_LOW, _ALPHA_HIGH = 1e-6, 1e7
_ALPHA_FLAT = 1e4  # past this the fit no longer changes with alpha


class TravelCostModel:
    """Single-site recreation demand model.

    Parameters
    ----------
    formula : for example ``"trips ~ cost + income + age"``.
    data : pandas DataFrame, one row for each person.
    cost : name of the travel cost column. It must be in the formula as it is,
        with no log or other change, because the value of a trip is
        -1 / (its coefficient).
    sampling : how people got into the data.
        ``"household"``: a survey of the public, zero trips included.
        ``"truncated"``: visitors only, each equally likely to be sampled.
        ``"onsite"``: visitors met at the site.
    family : how the trip counts spread around their mean.
        ``"negbin"`` (default): one alpha for everyone.
        ``"negbin1"``: alpha divided by the person's expected trips, as in the
        original paper of Englin and Shonkwiler (1995). For on-site data it is
        fragile. Use it to repeat older studies, not as a first choice.
        ``"poisson"``: no extra spread, as in Shaw (1988).
    onsite_method : only for ``sampling="onsite"``.
        ``"likelihood"`` (default) is the usual correction of Shaw (1988) and
        Englin and Shonkwiler (1995). It is precise when the model is right.
        ``"weights"`` fits the visitors-only model with each person weighted by
        1 / trips. It is less precise but relies less on the shape of the model.
        Fit both. A large gap between them is a warning sign.
    """

    def __init__(self, formula, data, cost, sampling, family="negbin", onsite_method="likelihood"):
        if sampling not in SAMPLING:
            raise ValueError(f"sampling must be one of {SAMPLING}")
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        if onsite_method not in ("likelihood", "weights"):
            raise ValueError("onsite_method must be 'likelihood' or 'weights'")
        if onsite_method == "weights" and sampling != "onsite":
            raise ValueError("onsite_method='weights' needs sampling='onsite'")
        if "~" not in formula:
            raise ValueError("formula needs a left side, like 'trips ~ cost'")

        matrices = model_matrix(formula, data, na_action="drop")
        y_frame, x_frame = pd.DataFrame(matrices.lhs), pd.DataFrame(matrices.rhs)
        if y_frame.shape[1] != 1:
            raise ValueError("the left side of the formula must be one column")
        y = y_frame.iloc[:, 0].to_numpy(dtype=float)
        x = x_frame.to_numpy(dtype=float)

        if cost not in x_frame.columns:
            raise ValueError(
                f"cost column '{cost}' is not a plain term in the formula. Terms are: {list(x_frame.columns)}"
            )
        if not (np.isfinite(y).all() and np.isfinite(x).all()):
            raise ValueError("data has infinite values")
        if np.any(y < 0) or np.any(y != np.round(y)):
            raise ValueError("trips must be whole numbers, zero or more")
        if sampling != "household" and np.any(y == 0):
            raise ValueError(
                f"sampling='{sampling}' means every person made a trip, but "
                f"{int((y == 0).sum())} rows have zero trips. Use "
                "sampling='household', or remove those rows if they are errors."
            )
        if len(y) <= x.shape[1] + 1:
            raise ValueError("too few rows for the number of terms")
        if np.linalg.matrix_rank(x / np.abs(x).max(axis=0).clip(1e-300)) < x.shape[1]:
            raise ValueError("some terms are exact copies or sums of other terms")
        if sampling == "household" and not np.any(y == 0):
            warnings.warn(
                "No one in the data has zero trips. If this is a survey of "
                "visitors, use sampling='onsite' or 'truncated'.",
                stacklevel=2,
            )

        self.formula, self.cost = formula, cost
        self.sampling, self.family = sampling, family
        self.onsite_method = onsite_method
        self.y, self.x = y, x
        self._density, self._weights = sampling, np.ones(len(y))
        if onsite_method == "weights":
            self._density, self._weights = "truncated", (1 / y) / (1 / y).mean()
        self.names = list(x_frame.columns)
        self.index = x_frame.index
        self.n_dropped = len(data) - len(y)
        self._spec = matrices.rhs.model_spec

    # Work on columns of size about 1 so that the search is stable.
    def _objective(self, theta, xs, by_row=False):
        k = xs.shape[1]
        log_alpha = theta[k] if self.family != "poisson" else None
        eta = np.clip(xs @ theta[:k], -500, 500)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            ll, d_eta, d_a = loglike_terms(self.y, eta, log_alpha, self._density, self.family)
        score = xs * d_eta[:, None]
        if d_a is not None:
            score = np.column_stack([score, d_a])
        ll, score = ll * self._weights, score * self._weights[:, None]
        if by_row:
            return ll, score
        value, grad = -ll.mean(), -score.mean(axis=0)
        if not (np.isfinite(value) and np.isfinite(grad).all()):
            return 1e10, np.zeros_like(theta)
        return value, grad

    def _hessian(self, theta, xs):
        n, p = len(self.y), len(theta)
        h = np.empty((p, p))
        for j in range(p):
            step = np.zeros(p)
            step[j] = 1e-5 * max(1.0, abs(theta[j]))
            up = self._objective(theta + step, xs)[1]
            down = self._objective(theta - step, xs)[1]
            h[j] = (up - down) / (2 * step[j])
        return n * (h + h.T) / 2

    def fit(self, se=None, groups=None):
        """Fit by maximum likelihood.

        se : ``"hessian"``, ``"robust"`` (sandwich) or ``"cluster"``. The
            default is ``"hessian"``, or ``"robust"`` for the weights method.
        groups : one label for each row of the data, for ``se="cluster"``.
        """
        weighted = self.onsite_method == "weights"
        if se is None:
            se = "robust" if weighted else "hessian"
        if weighted and se == "hessian":
            raise ValueError("the weights method needs se='robust' or 'cluster'")
        if se not in ("hessian", "robust", "cluster"):
            raise ValueError("se must be 'hessian', 'robust' or 'cluster'")
        if (se == "cluster") != (groups is not None):
            raise ValueError("give groups together with se='cluster'")

        scale = np.sqrt((self.x**2).mean(axis=0))
        scale[scale == 0] = 1.0
        xs = self.x / scale
        k = xs.shape[1]

        base = self.y if self.sampling == "household" else self.y - 0.5
        start = np.linalg.lstsq(xs, np.log(base + 0.5), rcond=None)[0]
        starts = [start] if self.family == "poisson" else [np.append(start, v) for v in (0.0, -2.0, 2.0, 4.0)]
        bounds = [(None, None)] * k
        if self.family != "poisson":
            bounds += [(np.log(_ALPHA_LOW), np.log(_ALPHA_HIGH))]
        notes = []
        best = None
        for guess in starts:
            res = minimize(
                self._objective,
                guess,
                args=(xs,),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 5000, "maxfun": 20000, "ftol": 1e-15, "gtol": 1e-9},
            )
            if best is None or res.fun < best.fun:
                best = res
        if self.family == "negbin1" and self.sampling == "onsite":
            # This form can have a second, runaway answer in which only a few
            # nearby people seem to travel. Look for it instead of missing it.
            notes.append(
                "the 1995 form can have more than one answer on the same data. Compare it "
                "with family='negbin' before you use it."
            )
            rng = np.random.default_rng(0)
            guesses = []
            for size in (1, 3, 10, 30) * 6:
                jump = rng.normal(0, size, len(best.x))
                jump[k] = np.clip(jump[k], -2, 2)
                guesses.append(best.x + jump)
            flat = np.flatnonzero(np.ptp(xs, axis=0) == 0)
            if len(flat):
                # Steep demand along one term, with only its end point above zero.
                for j in np.flatnonzero(np.ptp(xs, axis=0) > 0):
                    for steep in (-100, -30, -10, 10, 30, 100):
                        guess = np.zeros(len(best.x))
                        guess[j] = steep
                        guess[flat[0]] = (1 - (steep * xs[:, j]).max()) / xs[0, flat[0]]
                        guess[k] = best.x[k]
                        guesses.append(guess)
            for guess in guesses:
                res = minimize(self._objective, guess, args=(xs,), jac=True, method="L-BFGS-B", bounds=bounds)
                if len(self.y) * (best.fun - res.fun) > 1e-3:
                    raise RuntimeError(
                        "the model could not be fitted: the 1995 form has more than one answer on "
                        "these data, and the better one is not sensible. Use family='negbin'."
                    )
        theta = best.x

        at_edge = False
        if self.family != "poisson":
            la = theta[k]
            if la < np.log(_ALPHA_LOW) + 0.5:
                at_edge = True
                notes.append(
                    "alpha went to zero: the data are not more spread out than "
                    "a Poisson model allows. Use family='poisson'."
                )
            elif la > np.log(_ALPHA_FLAT):
                at_edge = True
                notes.append(
                    "alpha grew without limit. The slopes and the value of a trip "
                    "are still defined, but the intercept, alpha and predicted "
                    "population trips are not. Check that the sampling plan is "
                    "right and look for very large trip counts."
                )

        free = k if at_edge else len(theta)
        hess = self._hessian(theta, xs)[:free, :free]
        # Polish with Newton steps and measure how far from the top we are.
        for _ in range(5):
            grad = len(self.y) * self._objective(theta, xs)[1][:free]
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                break
            trial = theta.copy()
            trial[:free] -= step
            if self._objective(trial, xs)[0] > self._objective(theta, xs)[0]:
                break
            theta = trial
            hess = self._hessian(theta, xs)[:free, :free]
        grad = len(self.y) * self._objective(theta, xs)[1][:free]
        eig = np.linalg.eigvalsh(hess)
        if eig[0] <= 0 or eig[0] < 1e-12 * eig[-1]:
            raise RuntimeError(
                "the model could not be fitted: no clear best answer. This happens when the trip "
                "counts hold too little information, for example when almost everyone came once. "
                "Try another family or a shorter formula."
            )
        bread = np.linalg.inv(hess)
        converged = bool(grad @ bread @ grad < 1e-6)
        if not converged:
            notes.append("the search did not fully settle. Treat results with care.")

        ll, score = self._objective(theta, xs, by_row=True)
        score = score[:, :free]
        if se == "hessian":
            cov = bread
        else:
            if se == "cluster":
                labels = pd.Series(groups)
                if len(labels) == len(self.y) + self.n_dropped and self.n_dropped:
                    if not isinstance(groups, pd.Series):
                        raise ValueError(
                            "rows with missing values were dropped, so give "
                            "groups as a pandas Series with the data's index"
                        )
                    labels = labels.loc[self.index]
                if len(labels) != len(self.y) or labels.isna().any():
                    raise ValueError("groups needs one label for each row used")
                codes = pd.factorize(labels)[0]
                g = codes.max() + 1
                if g < 2:
                    raise ValueError("groups needs at least two different labels")
                score = np.stack([np.bincount(codes, weights=score[:, j]) for j in range(free)], axis=1)
                adjust = g / (g - 1)
            else:
                adjust = 1.0
            cov = adjust * bread @ (score.T @ score) @ bread

        unscale = np.append(1 / scale, 1.0)[:free]
        cov = cov * np.outer(unscale, unscale)
        params = theta[:k] / scale
        log_alpha = theta[k] if self.family != "poisson" else None
        j = self.names.index(self.cost)
        if params[j] >= 0:
            notes.append(
                "the cost coefficient is not negative, so trips do not fall as "
                "cost rises. The value of a trip cannot be worked out."
            )
        for note in notes:
            warnings.warn(note, stacklevel=2)
        return TravelCostResults(self, params, log_alpha, cov, float(ll.sum()), se, converged, notes)


class TravelCostResults:
    """Fitted travel cost model."""

    def __init__(self, model, params, log_alpha, cov, loglike, se_type, converged, notes):
        k = len(params)
        self.model = model
        self.params = pd.Series(params, index=model.names, name="coef")
        self.log_alpha = log_alpha
        self.alpha = None if log_alpha is None else float(np.exp(log_alpha))
        self.cov = pd.DataFrame(cov[:k, :k], index=model.names, columns=model.names)
        self.se = pd.Series(np.sqrt(np.diag(self.cov)), index=model.names, name="se")
        self.log_alpha_se = float(np.sqrt(cov[k, k])) if cov.shape[0] > k else None
        self.loglike = loglike
        self.nobs = len(model.y)
        self.n_params = k + (log_alpha is not None)
        # A weighted fit has no true likelihood, so AIC and BIC do not apply.
        weighted = model.onsite_method == "weights"
        self.aic = np.nan if weighted else 2 * self.n_params - 2 * loglike
        self.bic = np.nan if weighted else np.log(self.nobs) * self.n_params - 2 * loglike
        self.se_type, self.converged, self.notes = se_type, converged, notes

    @property
    def pvalues(self):
        return pd.Series(2 * norm.sf(np.abs(self.params / self.se)), index=self.params.index, name="p")

    def conf_int(self, level=0.95):
        z = norm.ppf(0.5 + level / 2)
        return pd.DataFrame({"lower": self.params - z * self.se, "upper": self.params + z * self.se})

    def consumer_surplus(self, level=0.95, method="fieller", draws=100_000, seed=0):
        """Value of one trip to one visitor.

        method : ``"fieller"`` (default) flips the ends of the interval of the
            cost coefficient, ``"krinsky-robb"`` uses random draws, and
            ``"delta"`` gives an even interval around the estimate.
        """
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        b, s = self.params[self.model.cost], self.se[self.model.cost]
        if b >= 0:
            raise ValueError("the cost coefficient is not negative, so there is no value per trip")
        low, high = surplus_interval(b, s, level, method, draws, seed)
        return ConsumerSurplus(float(-1 / b), float(low), float(high), level, method)

    def predict(self, data=None, kind="population"):
        """Expected trips for each person.

        kind : ``"population"`` for a person in the whole population, or
            ``"sample"`` for a person who is met under this sampling plan.
        """
        if kind not in ("population", "sample"):
            raise ValueError("kind must be 'population' or 'sample'")
        if data is None:
            x, index = self.model.x, self.model.index
        else:
            frame = pd.DataFrame(self.model._spec.get_model_matrix(data, na_action="drop"))
            x, index = frame.to_numpy(dtype=float), frame.index
        eta = x @ self.params.to_numpy()
        trips = (
            np.exp(eta)
            if kind == "population"
            else sample_mean(eta, self.log_alpha, self.model.sampling, self.model.family)
        )
        return pd.Series(trips, index=index, name="trips")

    def overdispersion_test(self):
        """Likelihood ratio test of Poisson against negative binomial.

        A small p-value means the Poisson model is not enough. The p-value is
        halved because alpha cannot be below zero.
        """
        if self.alpha is None:
            raise ValueError("fit a negative binomial model first")
        if self.model.onsite_method == "weights":
            raise ValueError("this test does not apply to the weights method")
        m = self.model
        other = object.__new__(TravelCostModel)
        other.__dict__.update(m.__dict__)
        other.family = "poisson"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pois = other.fit()
        stat = max(0.0, 2 * (self.loglike - pois.loglike))
        return {"statistic": stat, "p_value": 0.5 * chi2.sf(stat, 1) if stat > 0 else 1.0}

    def summary(self):
        m = self.model
        table = pd.concat(
            [self.params, self.se, (self.params / self.se).rename("z"), self.pvalues, self.conf_int()], axis=1
        )
        lines = [
            "Travel cost model",
            f"Family: {m.family}   Sampling: {m.sampling}"
            + (f" ({m.onsite_method})" if m.sampling == "onsite" else "")
            + f"   Standard errors: {self.se_type}",
            f"Rows used: {self.nobs}   Rows dropped (missing): {m.n_dropped}",
            f"Log-likelihood: {self.loglike:.3f}   AIC: {self.aic:.2f}   BIC: {self.bic:.2f}",
            "",
            table.to_string(float_format=lambda v: f"{v:.5f}"),
            "",
        ]
        if self.alpha is not None:
            lines.append(f"alpha (extra spread): {self.alpha:.4f}")
        if self.params[m.cost] < 0:
            lines.append(f"Consumer surplus: {self.consumer_surplus()}")
        lines += [f"Note: {n}" for n in self.notes]
        return "\n".join(lines)

    def __repr__(self):
        return (
            f"<TravelCostResults {self.model.family}, {self.model.sampling}, "
            f"n={self.nobs}, loglike={self.loglike:.3f}>"
        )


def compare_models(formula, data, cost, sampling, se="robust"):
    """Fit the available models and put them side by side.

    On-site data get both corrections, the likelihood one and the weights one.
    """
    plans = [(f, "likelihood") for f in FAMILIES]
    if sampling == "onsite":
        plans += [(f, "weights") for f in FAMILIES]
    rows = {}
    for family, how in plans:
        label = f"{family}, {how}" if sampling == "onsite" else family
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = TravelCostModel(formula, data, cost, sampling, family, how)
            try:
                r = model.fit(se=se)
            except RuntimeError as error:
                rows[label] = {"notes": str(error)}
                continue
        row = {
            "loglike": r.loglike,
            "aic": r.aic,
            "bic": r.bic,
            "alpha": r.alpha,
            "cost_coef": r.params[cost],
            "surplus": np.nan,
            "lower": np.nan,
            "upper": np.nan,
            "notes": "; ".join(r.notes),
        }
        if how == "weights":
            row["loglike"] = np.nan
        if r.params[cost] < 0:
            cs = r.consumer_surplus()
            row.update(surplus=cs.per_trip, lower=cs.lower, upper=cs.upper)
        rows[label] = row
    return pd.DataFrame.from_dict(rows, orient="index")
