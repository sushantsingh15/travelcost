# travelcost

[![tests](https://github.com/sushantsingh15/travelcost/actions/workflows/test.yml/badge.svg)](https://github.com/sushantsingh15/travelcost/actions/workflows/test.yml)
[![PyPI](https://img.shields.io/pypi/v/travelcost)](https://pypi.org/project/travelcost/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25686772.svg)](https://doi.org/10.5281/zenodo.25686772)

The travel cost method in Python. It turns the trips people make to a park, lake
or forest into the money value of a visit.

```bash
pip install travelcost
```

## Quick start

This uses real data: 659 boat owners asked about Lake Somerville, Texas, in 1980.

```python
import travelcost as tc

lake = tc.load_somerville()
model = tc.TravelCostModel(
    "trips ~ quality + ski + income + userfee + costC + costS + costH",
    data=lake,
    cost="costS",            # cost of a trip to the site being valued
    sampling="household",    # how people got into the data
)
result = model.fit(se="robust")
print(result.summary())
print(result.consumer_surplus())
```

## Pick the right sampling plan

| Your survey | Use |
|---|---|
| The public, people with zero trips included | `sampling="household"` |
| Visitors only, each equally likely to be asked | `sampling="truncated"` |
| Visitors met at the site | `sampling="onsite"` |

People met at a site are special in two ways. No one has zero trips, and frequent
visitors are more likely to be met. The package has two corrections for this:

- `onsite_method="likelihood"`: the usual one (Shaw 1988; Englin and Shonkwiler
  1995). It is precise when the model has the right shape.
- `onsite_method="weights"`: each person counts by 1 / trips. It is less precise,
  but it relies less on the shape of the model.

Run both with `tc.compare_models(...)`. If they are far apart, do not rely on
one number.

## Pick the family

| `family` | Extra spread in trips | Source |
|---|---|---|
| `"poisson"` | None | Shaw (1988) |
| `"negbin"` (default) | One alpha for everyone | Common in later studies |
| `"negbin1"` | Alpha divided by expected trips | Englin and Shonkwiler (1995) |

`"negbin1"` is there to repeat older studies. On on-site data it can have more
than one answer. The package looks for this and stops with a message if it finds it.

## The original zone method

If you only know where visitors came from, use the method of Hotelling (1947)
and Clawson (1959):

```python
z = tc.zonal_travel_cost(visits=[400, 400, 400, 400],
                         population=[1000, 2000, 4000, 8000],
                         cost=[0, 10.5, 21, 42])
print(z.surplus, z.per_visit, z.visits(fee=10))
```

## Build the travel cost

```python
cost = tc.travel_cost(distance_km=50, cost_per_km=10, travel_hours=1,
                      hourly_wage=150, wage_share=1/3, party_size=4, fees=50)
```

The share of the wage used for travel time is your choice. Report results for
more than one value.

## Tested against the original equations

| Check | Result |
|---|---|
| 7 equations, typed in from the literature and worked out with 40 digits, 1,140 points | Largest gap 0.000000000001 |
| Mean and variance of on-site trips | Match the formulas |
| Lake Somerville: add a fee, count the trips left, take the area under the curve | Same as value per trip x trips |
| Lake Somerville visitors, against Martinez-Espineira and Hilbe (2008) | Slope, log-likelihood and value match for both models |
| [Zone method worked example](https://www.ecosystemvaluation.org/travel_costs.htm) | Same line, and visits within 1 at every fee |

The equations were taken from later papers that print them, not from the first
printings of 1988 and 1995. Run `validation/original_equations.py` to repeat this.

## Tested on real data

| Check | Result |
|---|---|
| Lake Somerville, 659 people, against the published R tables | Coefficients match to every printed digit |
| Canadian Nature Survey, 2,000 people, 17 activities, 3 sampling plans | 142 fits match a separate R program. The other 11, all on-site `negbin1`, are refused with a reason |
| Real visitors in 9 cases, sampled again by number of trips | Average miss: 26% with likelihood, 10% with weights, 27% with no correction |
| Stork village on-site survey, Poland, 581 visitors, 5 published models | Value per trip within about 1% of the paper in all 5, using the authors' prior |
| Made-up on-site data with a known answer | 95% intervals hold the true value 93% to 95% of the time |

In the third check, "miss" is the gap to the value from all visitors, using the
same visitors-only model. That model is also the base of the weights method, so
the check suits it. In single cases the weights method was still up to 22% off.

In the stork village check, the paper used a Bayesian model whose prior adds information.
This package has no prior. On the same data it gives 111 PLN per trip where the
paper gives 166, with a 95% range of 52 to no upper limit, and it prints a warning.
Most visitors there (88%) came once, so the trips alone say little about demand.

The scripts are in `validation/`.

## Limits

- Surveys where almost everyone came once give wide ranges. Do not report the
  middle number alone.
- The zone method rests on a few zones, so it has no confidence interval.
- One site at a time. It has no site choice model and no Kuhn-Tucker model.
- The value covers trips only. It leaves out the value people place on a site
  they never visit.
- Trips with many stops need care. See `trip_share` in `travel_cost`.
- Standard errors of the negative binomial model use the observed Hessian. R's
  `glm.nb` uses the expected one, so its standard errors differ a little.

## References

- Hotelling, H. (1947). Letter to the US National Park Service on the value of parks.
- Clawson, M. (1959). *Methods of Measuring the Demand for and Value of Outdoor
  Recreation*. Resources for the Future.
- Grogger, J. T. and Carson, R. T. (1991). Models for truncated counts. *Journal
  of Applied Econometrics*, 6, 225-238.
- Martinez-Espineira, R. and Hilbe, J. M. (2008). Effect on recreation benefit
  estimates from correcting for on-site sampling biases. *Journal of Modern
  Applied Statistical Methods*, 7(1), article 29.
- Shaw, D. (1988). On-site samples' regression. *Journal of Econometrics*, 37, 211-223.
- Englin, J. and Shonkwiler, J. S. (1995). Estimating social welfare using count
  data models. *Review of Economics and Statistics*, 77, 104-112.
- Ozuna, T. and Gomez, I. A. (1995). Specification and testing of count data
  recreation demand functions. *Empirical Economics*, 20, 543-550.
- Cameron, A. C. and Trivedi, P. K. (1998). *Regression Analysis of Count Data*.
  Cambridge University Press.

- Czajkowski, M., Giergiczny, M., Kronenberg, J. and Englin, J. (2019). The
  individual travel cost method with consumer-specific values of travel time
  savings. *Environmental and Resource Economics*, 74, 961-984. Data:
  [Zenodo 25309700](https://zenodo.org/records/25309700), CC BY 4.0.

## Cite

> Singh, Sushant Kumar (2026). travelcost: the travel cost method in Python.
> Zenodo. https://doi.org/10.5281/zenodo.25686772

This DOI covers all versions and points to the newest one. Please also give the
version you used.

## Author

Sushant Kumar Singh, ORCID [0000-0001-6065-6050](https://orcid.org/0000-0001-6065-6050). MIT licence.
