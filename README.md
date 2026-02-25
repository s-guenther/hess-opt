# HESS-OPT

A project that implements various optimization problems in the context of hybrid
energy storage systems (HESS), related to sizing and loss minimization.

---

## Associated Work

- Paper: forthcoming, submitted to Energy Informatics
- [HESS-study](https://github.com/s-guenther/hess-study)



## Overview

See the source code documentation for further information. Use the
`examples/demonstrate.ipynb`file folder for getting started.

Reproduction of the two main module docstrings:

`single.py`:
```
Implements a single-storage optimization model that determines the needed
energy capacity for a given load profile or time series. In this calculation,
the power rating is implicitly determined as the maximum of the time series,
and the storage parameters efficiency (`eta`) and self-discharge rate (`tau`)
are fixed. The model is formulated as a linear programming (LP) model using
the Pyomo module and solved by interfacing with the GLPK solver (or others can
be chosen).

The module also implements a secondary functionality that wraps the above
described optimization model into a root-finding problem. This determines the
self-discharge rate (`tau`) such that the storage exhibits a given ratio of
losses due to self-discharge (`tau-related`) and losses due to conversion
(`eta-related`).

Main functions:
    SingleOptModel
        An optimization model that determines the minimum required energy
        capacity and power rating for a given time series with specified `eta`
        and `tau` parameters.
    find_tau_for_loss_ratio
        Root-finding/optimization routine that determines `tau` for a given
        SingleOptModel such that losses due to `eta` and `tau` are in a
        specified ratio.
    find_eta_tau_for_abs_losses
        Least-squares routine that determines both `eta` and `tau` for a
        SingleOptModel such that the absolute losses equal a specified value,
        and the individual `eta` and `tau` losses are in a specified ratio.
    set_of_equal_loss_storages
        Utilizes the above functions to calculate an array of storage
        configurations with different loss ratios, resulting in different
        `eta`/`tau` pairings but with equal overall losses.
```

`hybrid.py`:
```
Implements a hybrid-storage optimization model that takes two storages with
specified P/E ratio and specified eta/tau loss model parameters and minimizes
the total dimension for a given load profile or time series. This model is
formulated as a QP-model with the Pyomo module and solved by interfacing with
the IPOPT solver (or others can be chosen).

The module includes functionality to:

- Build and solve the first-stage optimization model for determining the
  optimal dimensions of the storage units.
- Build and solve the second-stage optimization model for minimizing dynamic
  stress and cycle frequency.
- Calculate the energy capacity and power rating from a given time series.
- Provide basic visualization of the optimization results.

Main functions:
    HybridOptModel
        A hybrid storage optimization model that determines the optimal
        dimensions and minimizes dynamic stress and cycle frequency for a given
        time series with specified P/E ratio and eta/tau parameters.
    determine_e_p_from_ts
        Calculates the energy capacity and power rating from a given time
        series.
```


## Requirements

Developed with Python `3.11`. Should work with way older versions since
`3.6` (f-strings) as well.


### Setup

This is not a self-contained project. Here is rough guidance on how to set up
the environment, to run the `examples/demonstrate.ipynb`, and reproduce the
results: 

- setup mamba environment:

```bash
    mamba env create -f environment.yaml
    mamba activate hessstudy
    pip install -r requirements.txt
```

- open mentioned notebook in a jupyter environment and run the cells


## Getting Started

_tdb_


## Contributing

Contributions are welcome! Please feel free to create issues or submit pull
requests for improvement suggestions or code contributions.


## License

Licensed under GPL-3.0-only. This program is free software and can be
redistributed and/or modified under the terms of the GNU General Public License
as published by the Free Software Foundation, version 3. It comes without any
warranty, including the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the [GNU General Public License](LICENSE) for details.

Commercial usage under GPLv3 is allowed without royalties or further
implications. However, discussions regarding potential cooperations are
appreciated.


## Author

HESS OPT - hybrid energy storage system optimization\
Copyright (C) 2026\
Sebastian Günther\
sebastian.guenther@ifes.uni-hannover.de

Leibniz Universität Hannover\
Institut für Elektrische Energiesysteme\
Fachgebiet für Elektrische Energiespeichersysteme

Leibniz University Hannover\
Institute of Electric Power Systems\
Electric Energy Storage Systems Section

https://www.ifes.uni-hannover.de/en/ees.html


