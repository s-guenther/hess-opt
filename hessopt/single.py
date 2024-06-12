"""
Implements a single-storage optimization model that determines the needed
Energy Capacity for a given load profile or time series. In this calculation,
the Power Rating is implicitely determined as the maximum of the time series,
and the storage parameters efficiency `eta` and self-discharge rate `tau` are
fixed. The model is formulated as a LP-model with the pyomo module and solved
by interfacing to the glpk-solver (or others can be chosen).

The module implements a second main functionality that wraps the above
described optimization model into a root finding problem that determines the
self-discharge rate `tau` in a way that the storage exposes a given ratio of
losses through self-discharge (`tau-related`) and losses through conversion
(`eta-related`). 

Main functions:
    SingleOptModel()
    find_tau_for_loss_ratio()
    find_eta_tau_for_abs_losses()
"""

from warnings import warn

import numpy as np
import pyomo.environ as pyo
from scipy.optimize import root_scalar, least_squares


class TimeSeries():
    def __init__(self, t, x=None, dt=None):
        # Special Case 1: argument is already a time series
        if isinstance(t, TimeSeries):
            self.x = t.x
            self.t = t.t
            self.dt = t.dt
            return

        # Special case 2: only t provided, which is interpreted as the x values
        # without a time vector
        if x is None and dt is None:
            self.x = np.array(t)
            self.t = np.arange(len(t)) + 1
            self.dt = np.ones(len(t))
            return

        # Special case 3: t and dt provided, but not x - t is interpreted as
        # the x values dt is expected to be a scalar and used for every time
        # step 
        if x is None and dt is not None:
            self.x = np.array(t)
            self.dt = np.ones(len(t))*dt
            self.t = np.cumsum(self.dt)
            return
        
        self.t = np.array(t)
        self.x = np.array(x)
        self.dt = np.diff(np.concat([0], t))
    
    def __len__(self):
        return len(self.x)


def find_tau_for_loss_ratio(model, ratio=0.2):
    args = (model, ratio)
    # TODO extract info from return and check if converged
    res = root_scalar(_find_tau_helper, args=args, method="secant", x0=0)
    tau = res.root
    model.tau = tau
    model.build()
    model.solve()
    return tau


def _find_tau_helper(tau, model, ratio):
    model.tau = tau
    model.build()
    model.solve()
    loss_total = model.results["loss_total"]
    loss_tau = model.results["loss_tau"]
    return loss_tau - ratio*loss_total


def find_eta_tau_for_abs_losses(model, ratio=0.2, abs_losses=16.7224):
    args = (model, ratio, abs_losses)
    # TODO extract info from return and check if converged
    opt_res = least_squares(
        _find_eta_tau_helper,
        x0=(0.95, 1e-3),
        args=args,
        #bounds=((0, 0), (1, 1)),
        method='lm',
    )
    eta, tau = opt_res.x[0], opt_res.x[1]
    model.eta = eta
    model.tau = tau
    model.build()
    model.solve()
    return eta, tau


def _find_eta_tau_helper(etatau, model, ratio, abs_losses):
    model.eta = etatau[0]
    model.tau = etatau[1]
    model.build()
    model.solve()
    loss_tau = model.results["loss_tau"]
    loss_total = model.results["loss_total"]
    return loss_tau - ratio*loss_total, loss_total - abs_losses


def set_of_equal_loss_storages(
        ts,
        ref_eta=0.95,
        ref_ratio=0.2,
        other_ratios=(0, 0.1, 0.5, 1)
):
    ref_model = SingleOptModel(ts, ref_eta, 0)
    ref_tau = find_tau_for_loss_ratio(ref_model, ratio=ref_ratio)
    ref_loss = ref_model.results["loss_total"]
    etatau_list = list()
    for ratio in other_ratios:
        etatau = find_eta_tau_for_abs_losses(ref_model, ratio, ref_loss)
        etatau_list.append(etatau)
    return etatau_list


class SingleOptModel():
    def __init__(self, ts, eta=1, tau=0, build_and_solve=False):
        self.ts = TimeSeries(ts)
        self.eta = eta
        self.tau = tau
        self.p_max = np.max(np.abs(self.ts.x))
        self.p_min = -self.p_max

        self.model = None
        self.solverstatus = None
        self.results = None

        if build_and_solve:
            self.build()
            self.solve()

    def build(self):
        """Internally creates the underlying model with the help of the pyomo
        framework."""
        # Model Instantiation and Index
        model = pyo.ConcreteModel(name="MPCModel")
        ind = pyo.Set(initialize=range(len(self.ts)), ordered=True)
        model.ind = ind

        # Add non-pyomo-object vars to model
        model.ts = self.ts
        model.tau = self.tau
        model.eta = self.eta

        # power vars
        model.p_plus = pyo.Var(ind, bounds=(0, self.p_max))
        model.p_minus = pyo.Var(ind, bounds=(self.p_min, 0))
        # energy vars
        model.energy = pyo.Var(ind, bounds=(0, None))
        model.e_max = pyo.Var(bounds=(0, None))
        model.e_init = pyo.Var(bounds=(0, None))

        # Add constraint that locks plus and minus powers to input power
        model.con_lockpower = pyo.Constraint(ind, rule=_lock_power)
        # Add integration constraint/model equation
        model.con_integrate = pyo.Constraint(ind, rule=_integrate)
        # Energy boundary constraints
        model.bnd_energy = pyo.Constraint(ind, rule=_bnd_energy)
        model.bnd_einit = pyo.Constraint(expr=model.e_init <= model.e_max)

        # Add objective
        model.obj = pyo.Objective(expr=model.e_max)

        # Add to MPCModel object
        self.model = model

    def solve(self, solver='glpk', options=None):
        """Internally solves the model and writes the results into the object.
        Be sure to call `.build()` first."""
        solver = pyo.SolverFactory(solver)
        if options:
            for key, val in options.items():
                solver.options[key] = val
        status = solver.solve(self.model)
        isvalid = status["Solver"][0]["Status"] == "ok"
        self.solverstatus = status
        if not isvalid:
            warn("Optimization unsuccessful")
        self.results = self._extract_data()

    def _extract_data(self):
        """Writes variables from pyomo model object into .results property"""
        if self.model is None:
            return
        results = dict()
        varnames = [
            "p_plus",
            "p_minus",
            "energy",
            "e_max",
            "e_init",
        ]
        for var in varnames:
            results[var] = \
                np.array(list(getattr(self.model, var).get_values().values()))
        results["power"] = results["p_plus"] + results["p_minus"]
        results["loss_eta"] = np.sum(
            (results["p_plus"] * (1 - self.eta) + 
             results["p_minus"] * (1 - 1/self.eta)) * self.ts.dt
        )
        results["loss_tau"] = np.sum(results["energy"] * self.tau * self.ts.dt)
        results["loss_total"] = results["loss_eta"] + results["loss_tau"]
        return results


def _lock_power(model, ii):
    """Pyomo rule that sets pin = p+ + p-"""
    return model.ts.x[ii] == model.p_plus[ii] + model.p_minus[ii]


def _integrate(model, ii):
    """Pyomo rule that sets pin = p+ + p-"""
    dt = model.ts.dt
    tau = model.tau
    eta = model.eta
    if ii == 0:
        lastenergy = model.e_init
    else:
        lastenergy = model.energy[ii - 1]
    expression = (
        model.energy[ii]
        == lastenergy * (1 - dt[ii] * tau)
        + (eta * model.p_plus[ii] + 1 / eta * model.p_minus[ii]) * dt[ii]
    )
    return expression


def _bnd_energy(model, ii):
    """Pyomo rule that sets e <= emax"""
    return model.energy[ii] <= model.e_max