#!/usr/bin/env python3
"""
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
"""

import copy
from warnings import warn

import numpy as np
import pyomo.environ as pyo
from matplotlib import pyplot as plt

from hessopt.single import SingleOptModel
from hessopt.util import TimeSeries


def determine_e_p_from_ts(ts):
    """
    Determine the energy capacity and power rating from a time series.

    This function creates a single storage optimization model with perfect
    efficiency (eta=1) and no self-discharge (tau=0) to determine the
    required energy capacity (`e_max`) and power rating (`p_max`) for the
    given time series.

    Parameters
    ----------
    ts : TimeSeries or iterable
        Time series data representing the load profile. Can be either a
        TimeSeries object or an iterable representing the time series vector.

    Returns
    -------
    tuple of float
        The determined energy capacity (`e_max`) and power rating (`p_max`).
    """
    model = SingleOptModel(ts, eta=1, tau=0, build_and_solve=True)
    es = model.results["e_max"]
    ps = model.p_max
    return es, ps


class HybridOptModel:
    def __init__(
        self,
        ts,
        pe_rel_ratios=(0.4, 3),
        etatau_base=(0.94, 1e-4),
        etatau_peak=(0.97, 6e-4),
        e_p_single=None,
        build_and_solve=False,
    ):
        """
        Initialize a Hybrid Storage Optimization Model.

        This class models a hybrid storage system with two storage units, each
        having specified power-to-energy (P/E) ratios and efficiency (`eta`)
        and self-discharge rate (`tau`) parameters. The model aims to minimize
        the total dimension for a given load profile or time series.

        Parameters
        ----------
        ts : TimeSeries or iterable
            Time series data representing the load profile. Can be either a
            TimeSeries object or an iterable representing the time series
            vector.
        pe_rel_ratios : tuple of float, optional
            The relative power-to-energy ratios for the base and peak storage
            units. Relative to the single-storage p/e ratio
            (default is (0.4, 3)).
        etatau_base : tuple of float, optional
            The efficiency (`eta`) and self-discharge rate (`tau`) for the base
            storage unit (default is (0.94, 1e-4)).
        etatau_peak : tuple of float, optional
            The efficiency (`eta`) and self-discharge rate (`tau`) for the peak
            storage unit (default is (0.97, 6e-4)).
        e_p_single : tuple of float, optional
            The single storage energy and power values. If not provided, they
            are determined from the time series (default is None).
        build_and_solve : bool, optional
            If True, the model is built and solved upon initialization (default
            is False).
        """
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

        self.model_1st = None
        self.model_2nd = None
        self.solverstatus_1st = None
        self.solverstatus_2nd = None
        self.results_1st = None
        self.results_2nd = None

        if build_and_solve:
            self.build_and_solve()

    def build_1st(self):
        """
        Build the first-stage hybrid storage optimization model.

        This method sets up the first-stage optimization model for the hybrid
        storage system, including variables, constraints, and the objective
        function. The model is designed to minimize the total dimension for a
        given load profile or time series, considering two storage units with
        specified power-to-energy (P/E) ratios and efficiency (`eta`) and
        self-discharge rate (`tau`) parameters.

        The model is built using the Pyomo framework and includes indexed and
        scalar variables for power and energy, as well as constraints for
        locking power ratings, P/E ratios, charge/discharge power, and energy
        integration.
        """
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
            expr=model.pb_max == model.peb * model.ps / model.es * model.eb_max
        )
        model.con_lock_pe_peak = pyo.Constraint(
            expr=model.pp_max == model.pep * model.ps / model.es * model.ep_max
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
        self.model_1st = model

    def build_2nd(self):
        """
        Build the second-stage hybrid storage optimization model.

        This method sets up the second-stage optimization model for the hybrid
        storage system, focusing on minimizing dynamic stress and cycle
        frequency. The second-stage model uses the results from the first-stage
        model to lock the energy capacities of the base and peak storage units.

        The objective function is updated to minimize the sum of the squared
        base power values over time.

        Notes
        -----
        Ensure that the first-stage model is run and solved before calling
        this method.

        Warns
        -----
        UserWarning
            If the first-stage results are not available, indicating that the
            first-stage model needs to be run and solved first.
        """
        if self.results_1st is None:
            msg = (
                "Be sure to run and solve the first stage in advance. "
                "Doing nothing."
            )
            warn(msg)
        e_base = self.results_1st["eb_max"]
        e_peak = self.results_1st["ep_max"]
        model = copy.deepcopy(self.model_1st)

        model.con_lock_baseenergy = pyo.Constraint(expr=model.eb_max == e_base)
        model.con_lock_peakenergy = pyo.Constraint(expr=model.ep_max == e_peak)

        model.del_component(model.obj)
        model.obj = pyo.Objective(
            expr=sum(model.base[ii] ** 2 for ii in model.ind)
        )
        self.model_2nd = model

    def solve_1st(self, solver="ipopt", options=None):
        """
        Solve the first-stage hybrid storage optimization model.

        This method solves the first-stage optimization model for the
        dimensioning problem, minimizing the total dimension for a given load
        profile or time series. The results are stored in the
        `self.results_1st` attribute.

        Parameters
        ----------
        solver : str, optional
            The solver to use for optimization (default is "ipopt").
        options : dict, optional
            Additional options to pass to the solver (default is None).

        Notes
        -----
        Ensure that the `.build_1st()` method is called before this method.

        Warns
        -----
        UserWarning
            If the optimization is unsuccessful.
        """
        solver = pyo.SolverFactory("ipopt")
        status = solver.solve(self.model_1st)
        isvalid = status["Solver"][0]["Status"] == "ok"
        self.solverstatus_1st = status
        if not isvalid:
            warn("Optimization unsuccessful")
        self.results_1st = self._extract_data(which="1st")

    def solve_2nd(self, solver="ipopt", options=None):
        """
        Solve the second-stage hybrid storage optimization model.

        This method solves the second-stage optimization model, focusing on
        minimizing dynamic stress and cycle frequency for the hybrid storage
        system. The results are stored in the `self.results_2nd` attribute.

        Parameters
        ----------
        solver : str, optional
            The solver to use for optimization (default is "ipopt").
        options : dict, optional
            Additional options to pass to the solver (default is None).

        Notes
        -----
        Ensure that the `.build_2nd()` method is called before this method.

        Warns
        -----
        UserWarning
            If the optimization is unsuccessful.
        """
        solver = pyo.SolverFactory("ipopt")
        status = solver.solve(self.model_2nd)
        isvalid = status["Solver"][0]["Status"] == "ok"
        self.solverstatus_2nd = status
        if not isvalid:
            warn("Optimization unsuccessful")
        self.results_2nd = self._extract_data(which="2nd")

    def build_and_solve(self):
        """
        Build and solve both stages of the hybrid storage optimization model.

        This method sequentially builds and solves both the first-stage and
        second-stage optimization models for the hybrid storage system. It
        first addresses the dimensioning problem, then focuses on minimizing
        dynamic stress and cycle frequency.

        Notes
        -----
        This method calls `build_1st()`, `solve_1st()`, `build_2nd()`, and
        `solve_2nd()` methods in sequence.
        """
        self.build_1st()
        self.solve_1st()
        self.build_2nd()
        self.solve_2nd()

    def _extract_data(self, which="1st"):
        """
        Write variables from the Pyomo model object into the `self.results`
        property.

        This method extracts relevant variables from the Pyomo model and
        organizes them into a dictionary, which is then stored in the
        `self.results_1st` or `self.results_2nd` attribute, depending on the
        stage specified.

        Parameters
        ----------
        which : str
            Specifies which stage's results to extract ("1st" or "2nd").

        Returns
        -------
        dict
            A dictionary containing the extracted variables and additional
            computed results.

        Notes
        -----
        This method should only be called after the respective stage model
        (first or second) has been built and solved, which is automatically
        done internally.
        """
        if which == "1st":
            model = self.model_1st
        elif which == "2nd":
            model = self.model_2nd
        if model is None:
            return
        res = dict()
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
            "pb_max",
            "pp_max",
            "eb_max",
            "ep_max",
            "ebinit",
            "epinit",
        ]
        for var in varnames:
            res[var] = list(getattr(model, var).get_values().values())
        # convert scalar values to float instead of one-element list
        scalar_converts = [
            "pb_max",
            "pp_max",
            "eb_max",
            "ep_max",
            "ebinit",
            "epinit",
        ]
        for var in scalar_converts:
            res[var] = float(res[var][0])
        # copy some values from object to results
        copy_vars = [
            "eta_base",
            "eta_peak",
            "tau_base",
            "tau_peak",
            "e_single",
            "p_single",
            "pe_base",
            "pe_peak",
        ]
        for var in copy_vars:
            res[var] = getattr(self, var)
        # Add hybrid dimensions
        res["eh_max"] = res["eb_max"] + res["ep_max"]
        res["ph_max"] = res["pb_max"] + res["pp_max"]
        # Add losses
        res["loss_tau_base"] = self._losses_tau(
            res["baseenergy"], self.ts.dt, self.tau_base
        )
        res["loss_tau_peak"] = self._losses_tau(
            res["peakenergy"], self.ts.dt, self.tau_peak
        )
        res["loss_tau"] = res["loss_tau_base"] + res["loss_tau_peak"]
        res["loss_eta_base"] = self._losses_eta(
            res["base"], self.ts.dt, self.eta_base
        )
        res["loss_eta_peak"] = self._losses_eta(
            res["peak"], self.ts.dt, self.eta_peak
        )
        res["loss_eta"] = res["loss_eta_base"] + res["loss_eta_peak"]
        res["loss_total_base"] = res["loss_eta_base"] + res["loss_tau_base"]
        res["loss_total_peak"] = res["loss_eta_peak"] + res["loss_tau_peak"]
        res["loss_total"] = res["loss_total_base"] + res["loss_total_peak"]
        # Add overdim
        res["reldim"] = self._rel_dim([res["eh_max"], res["ph_max"]])
        res["reldim_base"] = self._rel_dim([res["eb_max"], res["pb_max"]])
        res["reldim_peak"] = self._rel_dim([res["ep_max"], res["pp_max"]])
        es, ps = res["e_single"], res["p_single"]
        res["reldim_power"] = (res["ph_max"]) / ps
        res["reldim_power_base"] = res["pb_max"] / ps
        res["reldim_power_peak"] = res["pp_max"] / ps
        res["reldim_energy"] = (res["eh_max"]) / es
        res["reldim_energy_base"] = res["eb_max"] / es
        res["reldim_energy_peak"] = res["ep_max"] / es
        return res

    @staticmethod
    def _losses_eta(power, dt, eta):
        """
        Calculate conversion losses based on efficiency.

        This method computes the total conversion losses for a given power
        profile, time steps, and efficiency (`eta`).

        Parameters
        ----------
        power : array-like
            Power profile as an array of power values.
        dt : array-like
            Delta time steps corresponding to the power profile.
        eta : float
            Efficiency of the storage system.

        Returns
        -------
        float
            Total conversion losses.
        """
        power = np.array(power)
        pplus = power * (power >= 0)
        pminus = power * (power < 0)
        return np.sum((pplus * (1 - eta) + pminus * (1 - 1 / eta)) * dt)

    @staticmethod
    def _losses_tau(energy, dt, tau):
        """
        Calculate self-discharge losses based on self-discharge rate.

        This method computes the total self-discharge losses for a given
        energy profile, time steps, and self-discharge rate (`tau`).

        Parameters
        ----------
        energy : array-like
            Energy profile as an array of energy values.
        dt : array-like
            Delta time steps corresponding to the energy profile.
        tau : float
            Self-discharge rate of the storage system.

        Returns
        -------
        float
            Total self-discharge losses.
        """
        return np.sum(energy * dt * tau)

    def _rel_dim(self, ep, ep_ref=None):
        """
        Calculate relative dimensioning of the storage system.

        This method computes the relative dimensioning of the storage system
        based on the provided energy and power values (`ep`) compared to
        reference values (`ep_ref`).

        Parameters
        ----------
        ep : array-like, 2-tuple
            Energy and power values to evaluate.
        ep_ref : array-like, 2-tuple, optional
            Reference energy and power values. If not provided, the method
            uses the single storage energy and power values (`self.e_single`,
            `self.p_single`).

        Returns
        -------
        float
            Relative dimensioning ratio.
        """
        if ep_ref is None:
            ep_ref = [self.e_single, self.p_single]
        e_rel = ep[0]/ep_ref[0]
        p_rel = ep[1]/ep_ref[1]
        return np.sqrt(e_rel**2 + p_rel**2)/np.sqrt(2)

    def plot(self, which="2nd"):
        """
        Basic visualization of the results.

        This method generates a basic plot of the power and energy profiles
        from the results of the hybrid storage optimization model. It can
        visualize the results from either the first-stage or second-stage
        optimization.

        Parameters
        ----------
        which : str, optional
            Specifies which stage's results to plot ("1st" or "2nd", default
            is "2nd").

        Raises
        ------
        ValueError
            If an unknown stage is specified.

        Warns
        -----
        UserWarning
            If no results are available for the specified stage.

        Notes
        -----
        Ensure that the `.build()` and `.solve()` methods are called before
        using this method to generate plots.
        """
        if which == "1st":
            results = self.results_1st
        elif which == "2nd":
            results = self.results_2nd
        else:
            msg = f"Unknown which = {which}. Must be '1st' or '2nd'"
            raise ValueError(msg)
        if results is None:
            warn("No results available. Return without doing anything.")
            return
        fig, axs = plt.subplots(2, 1, sharex=True)
        t = self.ts.t
        axs[0].step(t, results["base"])
        axs[0].step(t, results["peak"])
        axs[0].step(t, self.ts.x)
        axs[0].step(t, results["hybrid"])
        axs[0].step(t, np.zeros_like(t), color="k", zorder=0)

        axs[1].step(t, results["baseenergy"])
        axs[1].step(t, results["peakenergy"])
        axs[1].step(t, np.zeros_like(t), color="k", zorder=0)

        axs[1].set_xlabel("time")
        axs[0].set_ylabel("power")
        axs[1].set_ylabel("energy")
        axs[0].legend(["base", "peak", "in", "hybrid"])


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
        1 / model.es**2 * (model.eb_max + model.ep_max) ** 2
        + 1 / model.ps**2 * (model.pb_max + model.pp_max) ** 2
    )
    return expression
