# Validation on real data

Put two files in one folder:
- `RecreationDemand.csv` from [Rdatasets](https://github.com/vincentarelbundock/Rdatasets) (`csv/AER`)
- `data_rec.RData` from [rmdcev](https://github.com/plloydsmith/rmdcev) (`data`), the 2012 Canadian Nature Survey

Then run, with R packages MASS and pscl installed:

```bash
python original_equations.py <folder>   # each original equation, one by one
Rscript reference.R <folder>            # separate R results, about 12 minutes
python compare.py <folder>              # travelcost against R
python onsite_experiment.py <folder>    # on-site correction on real visitors
python onsite_survey.py <stork folder>  # published on-site study, see the file
python coverage.py                      # intervals on data with a known answer
```
