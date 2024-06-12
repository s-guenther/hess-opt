#!/usr/bin/env python3
"""
Implements a hybrid-storage optimization model that takes two storages with
specified P/E ratio and specified eta/tau loss model parameters and minimizes
the total dimension for a given load profil or time series. This model is
formulated as a QP-model with the pyomo module and solved by interfacing to the
ipopt-solver (or others can be chosen)
"""
from warnings import warn

from matplotlib import pyplot as plt
import numpy as np
import pyomo.environ as pyo

from hessopt.single import SingleOptModel
from hessopt.util import TimeSeries


def determine_e_p_from_ts(ts):
    model = SingleOptModel(ts, eta=1, tau=0, build_and_solve=True)
    es = model.results["e_max"]
    ps = model.p_max
    return es, ps



class HybridOptModel():
    def __init__(
            self,
            ts,
            pe_rel_ratios=(0.4, 3),
            etatau_base=(0.94, 1e-4),
            etatau_peak=(0.97, 6e-4),
            e_p_single=None,
            build_and_solve=False):
        """Initialize a Hybrid Storage Optimization Model"""
        self.ts = TimeSeries(ts)

        self.pe_base = pe_rel_ratios[0]
        self.pe_peak = pe_rel_ratios[1]
        if e_p_single is None:
            e_p_single = determine_e_p_from_ts(ts)
        self.e_single, self.p_single = e_p_single

        self.eta_base = etatau_base[0]
        self.tau_base = etatau_base[1]
        self.eta_peak = etatau_peak[0]
        self.tau_peak = etatau_peak[1]

        self.model = None
        self.solverstatus = None
        self.results = None

        if build_and_solve:
            self.build()
            self.solve()

    def build(self):
        # Model Instantiation and Index
        model = pyo.ConcreteModel(name="HybridOptModel")
        ind = pyo.Set(initialize=range(len(self.ts)), ordered=True)
        model.ind = ind

        # Add non-pyomo-object vars to model
        model.ts = self.ts
        model.peb = self.pe_base 
        model.pep = self.pe_peak 
        model.etab = self.eta_base 
        model.taub = self.tau_base 
        model.etap = self.eta_peak 
        model.taup = self.tau_peak 
        model.es = self.e_single
        model.ps = self.p_single

        # indexed power vars
        model.base = pyo.Var(ind)
        model.peak = pyo.Var(ind)
        model.baseplus = pyo.Var(ind, bounds=(0, None))
        model.baseminus = pyo.Var(ind, bounds=(None, 0))
        model.peakplus = pyo.Var(ind, bounds=(0, None))
        model.peakminus = pyo.Var(ind, bounds=(None, 0))
        model.hybrid = pyo.Var(ind)
        # scalar power vars
        model.pb_max = pyo.Var(bounds=(0, None))
        model.pb_min = pyo.Var(bounds=(None, 0))
        model.pp_max = pyo.Var(bounds=(0, None))
        model.pp_min = pyo.Var(bounds=(None, 0))

        # indexed energy vars
        model.baseenergy = pyo.Var(ind, bounds=(0, None))
        model.peakenergy = pyo.Var(ind, bounds=(0, None))
        # scalar energy vars
        model.eb_max = pyo.Var(bounds=(0, None))
        model.ep_max = pyo.Var(bounds=(0, None))
        model.ebinit = pyo.Var(bounds=(0, None))
        model.epinit = pyo.Var(bounds=(0, None))

        # Add bounds of indexed power vars to scalar power vars
        # model.bnd_base = pyo.Constraint(ind, rule=_bnd_base_power)
        model.bnd_baseplus = pyo.Constraint(ind, rule=_bnd_baseplus_power)
        model.bnd_baseminus = pyo.Constraint(ind, rule=_bnd_baseminus_power)
        # model.bnd_peak = pyo.Constraint(ind, rule=_bnd_peak_power)
        model.bnd_peakplus = pyo.Constraint(ind, rule=_bnd_peakplus_power)
        model.bnd_peakminus = pyo.Constraint(ind, rule=_bnd_peakminus_power)
        # Add bounds of indexed energy vars to scalar energy vars
        model.bnd_energy_base = pyo.Constraint(ind, rule=_bnd_energy_base)
        model.bnd_energy_peak = pyo.Constraint(ind, rule=_bnd_energy_peak)
        model.bnd_ebinit = pyo.Constraint(expr=model.ebinit <= model.eb_max)
        model.bnd_epinit = pyo.Constraint(expr=model.epinit <= model.ep_max)

        # Add constraints that lock the P/E ratios of the storages as well as
        # charge and discharge power
        model.con_lock_power_rating_base = pyo.Constraint(
            expr=model.pb_min == -model.pb_max
        )
        model.con_lock_power_rating_peak = pyo.Constraint(
            expr=model.pp_min == -model.pp_max
        )
        model.con_lock_pe_base = pyo.Constraint(
            expr=model.pb_max == model.peb*model.ps/model.es*model.eb_max
        )
        model.con_lock_pe_peak = pyo.Constraint(
            expr=model.pp_max == model.pep*model.ps/model.es*model.ep_max
        )

        # Add constraint that locks base/peak plus and minus
        model.con_lockbase = pyo.Constraint(ind, rule=_lock_base_power)
        model.con_lockpeak = pyo.Constraint(ind, rule=_lock_peak_power)
        model.con_lockhybrid = pyo.Constraint(ind, rule=_lock_hybrid_power)
        model.con_lockinput = pyo.Constraint(ind, rule=_lock_input_power)

        # Add integration constraint/model equation
        model.con_integrate_base = pyo.Constraint(ind, rule=_integrate_base)
        model.con_integrate_peak = pyo.Constraint(ind, rule=_integrate_peak)

        # Add objective
        model.obj = pyo.Objective(expr=_objective_expression(model))

        # Add to HybridOptModel object
        self.model = model

    def solve(self, solver='ipopt', options=None):
        """Internally solves the model and writes the results into the object.
        Be sure to call `.build()` first."""
        solver = pyo.SolverFactory("ipopt")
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
            "base",
            "baseplus",
            "baseminus",
            "baseenergy",
            "peak",
            "peakplus",
            "peakminus",
            "peakenergy",
            "hybrid",
        ]
        for var in varnames:
            results[var] = list(getattr(self.model, var).get_values().values())
        return results

    def plot(self):
        """Basic visualization of the results. Be sure to call .build() and
        .solve() first."""
        if self.results is None:
            warn('No results available. Return without doing anything.')
            return
        fig, axs = plt.subplots(2, 1, sharex=True)
        t = self.ts.t
        axs[0].step(t, self.results['base'])
        axs[0].step(t, self.results['peak'])
        axs[0].step(t, self.ts.x)
        axs[0].step(t, self.results['hybrid'])
        axs[0].step(t, np.zeros_like(t), color='k', zorder=0)

        axs[1].step(t, self.results['baseenergy'])
        axs[1].step(t, self.results['peakenergy'])
        axs[1].step(t, np.zeros_like(t), color='k', zorder=0)

        axs[1].set_xlabel('time')
        axs[0].set_ylabel('power')
        axs[1].set_ylabel('energy')
        axs[0].legend(['base', 'peak', 'in', 'hybrid'])


# ##
# ## Pyomo model rules
# ##

# Bounds for base and peak power and energy

def _bnd_base_power(model, ii):
    """Pyomo rule that sets the bounds for base power Pb- <= pb,k <= Pb+"""
    return model.pb_min, model.base[ii], model.pb_max


def _bnd_baseplus_power(model, ii):
    """Pyomo rule that sets the bounds for base power pb,k+ <= Pb+"""
    return model.baseplus[ii] <= model.pb_max


def _bnd_baseminus_power(model, ii):
    """Pyomo rule that sets the bounds for base power Pb- <= pb,k-"""
    return model.pb_min <= model.baseminus[ii]


def _bnd_peak_power(model, ii):
    """Pyomo rule that sets the bounds for base power Pp- <= pp,k <= Pp+"""
    return model.pp_min, model.peak[ii], model.pp_max


def _bnd_peakplus_power(model, ii):
    """Pyomo rule that sets the bounds for peak power pp,k+ <= Pp+"""
    return model.peakplus[ii] <= model.pp_max


def _bnd_peakminus_power(model, ii):
    """Pyomo rule that sets the bounds for peak power Pp- <= pp,k-"""
    return model.pp_min <= model.peakminus[ii]


def _bnd_energy_base(model, ii):
    """Pyomo rule that sets the bound for base energy"""
    return model.baseenergy[ii] <= model.eb_max


def _bnd_energy_peak(model, ii):
    """Pyomo rule that sets the bound for peak energy"""
    return model.peakenergy[ii] <= model.ep_max


# Constraints that lock powers

def _lock_base_power(model, ii):
    """Pyomo rule that sets pb = pb_plus + pb_minus"""
    return model.base[ii] == model.baseplus[ii] + model.baseminus[ii]


def _lock_peak_power(model, ii):
    """Pyomo rule that sets pp = pp_plus + pp_minus"""
    return model.peak[ii] == model.peakplus[ii] + model.peakminus[ii]


def _lock_hybrid_power(model, ii):
    """Pyomo rule that sets ph = pb + pp"""
    return model.hybrid[ii] == model.base[ii] + model.peak[ii]


def _lock_input_power(model, ii):
    """Pyomo rule that sets ph = pin"""
    return model.hybrid[ii] == model.ts.x[ii]


# Storage equation, integration constraints

def _integrate_base(model, ii):
    """Pyomo rule that encodes the storage equation for the base storage"""
    dt = model.ts.dt
    taub = model.taub
    etab = model.etab
    if ii == 0:
        lastenergy = model.ebinit
    else:
        lastenergy = model.baseenergy[ii - 1]
    expression = (
        model.baseenergy[ii]
        == lastenergy * (1 - dt[ii] * taub)
        + (etab * model.baseplus[ii] + 1 / etab * model.baseminus[ii]) * dt[ii]
    )
    return expression


def _integrate_peak(model, ii):
    """Pyomo rule that encodes the storage equation for the peak storage"""
    dt = model.ts.dt
    taup = model.taup
    etap = model.etap
    if ii == 0:
        lastenergy = model.epinit
    else:
        lastenergy = model.peakenergy[ii - 1]
    expression = (
        model.peakenergy[ii]
        == lastenergy * (1 - dt[ii] * taup)
        + (etap * model.peakplus[ii] + 1 / etap * model.peakminus[ii]) * dt[ii]
    )
    return expression


# Quadratic objective expression

def _objective_expression(model):
    """Pyomo objective expression"""
    expression = (
        1/model.es**2*(model.eb_max + model.ep_max)**2 +
        1/model.ps**2*(model.pb_max + model.pp_max)**2
    )
    return expression
