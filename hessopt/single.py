#!/usr/bin/env python3
"""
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
"""
from warnings import warn

import numpy as np
import pyomo.environ as pyo
from scipy.optimize import least_squares, root_scalar

from hessopt.util import TimeSeries


def find_tau_for_loss_ratio(model, ratio=0.2):
    """
    Find the self-discharge rate `tau` for a given loss ratio.

    This function determines the self-discharge rate `tau` such that the
    ratio of self-discharge losses to total losses in the storage model is
    equal to the specified `ratio`. It uses the secant method to find the
    root of the loss ratio equation.

    Parameters
    ----------
    model : SingleOptModel
        The storage model for which to find the self-discharge rate.
    ratio : float, optional
        The desired ratio of self-discharge losses to total losses
        (default is 0.2).

    Returns
    -------
    float
        The estimated self-discharge rate `tau`.

    Warns
    -----
    UserWarning
        If the method does not converge and the estimated `tau` is unreliable.
    """
    args = (model, ratio)
    # TODO extract info from return and check if converged
    res = root_scalar(_find_tau_helper, args=args, method="secant", x0=0)
    if not res.converged:
        warn(
            "find_tau_for_loss_ratio did not converge. "
            "Estimated tau is unreliable."
        )
    tau = res.root
    model.tau = tau
    model.build()
    model.solve()
    return tau


def _find_tau_helper(tau, model, ratio):
    """
    Helper function for `find_tau_for_loss_ratio`.

    This function calculates the difference between the self-discharge
    losses and the product of the total losses and the specified ratio.

    Parameters
    ----------
    tau : float
        The self-discharge rate to test.
    model : SingleOptModel
        The storage model being evaluated.
    ratio : float
        The desired ratio of self-discharge losses to total losses.

    Returns
    -------
    float
        The difference between the self-discharge losses and the product
        of the total losses and the specified ratio.
    """
    model.tau = tau
    model.build()
    model.solve()
    loss_total = model.results["loss_total"]
    loss_tau = model.results["loss_tau"]
    return loss_tau - ratio * loss_total


def find_eta_tau_for_abs_losses(model, ratio=0.2, abs_losses=20):
    """
    Find the efficiency `eta` and self-discharge rate `tau` for given absolute
    losses and given ratio of losses.

    This function determines the efficiency `eta` and self-discharge rate `tau`
    such that the model's total losses equal the specified absolute losses and
    the ratio of self-discharge losses to total losses matches the specified
    ratio.  It uses the least squares method to find the optimal values.

    Parameters
    ----------
    model : SingleOptModel
        The storage model for which to find the efficiency and self-discharge
        rate.
    ratio : float, optional
        The desired ratio of self-discharge losses to total losses (default is
        0.2).
    abs_losses : float, optional
        The specified total absolute losses to match (default is 20).

    Returns
    -------
    tuple of float
        The estimated efficiency `eta` and self-discharge rate `tau`.

    Warns
    -----
    UserWarning
        If the method does not converge and the estimated `eta` and `tau` are
        unreliable.
    """
    args = (model, ratio, abs_losses)
    # TODO extract info from return and check if converged
    opt_res = least_squares(
        _find_eta_tau_helper,
        x0=(0.95, 1e-3),
        args=args,
        # bounds=((0, 0), (1, 1)),
        method="lm",
    )
    if not opt_res.success:
        warn(
            "find_eta_tau_for_abs_losses did not converge. "
            "Estimated eta, tau are unreliable."
        )
    eta, tau = opt_res.x[0], opt_res.x[1]
    model.eta = eta
    model.tau = tau
    model.build()
    model.solve()
    return eta, tau


def _find_eta_tau_helper(etatau, model, ratio, abs_losses):
    """
    Helper function for `find_eta_tau_for_abs_losses`.

    This function calculates the differences needed for the least squares
    optimization to find the efficiency `eta` and self-discharge rate `tau`
    that match the specified absolute losses and loss ratio.

    Parameters
    ----------
    etatau : tuple of float
        The efficiency `eta` and self-discharge rate `tau` to test.
    model : SingleOptModel
        The storage model being evaluated.
    ratio : float
        The desired ratio of self-discharge losses to total losses.
    abs_losses : float
        The specified total absolute losses to match.

    Returns
    -------
    tuple of float
        The differences between the calculated and specified loss ratio and
        absolute losses.
    """
    model.eta = etatau[0]
    model.tau = etatau[1]
    model.build()
    model.solve()
    loss_tau = model.results["loss_tau"]
    loss_total = model.results["loss_total"]
    return loss_tau - ratio * loss_total, loss_total - abs_losses


def set_of_equal_loss_storages(
    ts, ref_eta=0.95, ref_ratio=0.2, other_ratios=(0, 0.1, 0.5, 1)
):
    """
    Generate a set of storage configurations with equal total losses.

    This function creates a reference storage model with a specified efficiency
    and loss ratio, and then generates additional storage configurations that
    have the same total losses but different loss ratios.

    Parameters
    ----------
    ts : TimeSeries or iterable
        Time series data representing the load profile. Can be either a
        TimeSeries object or an iterable representing the time series vector.
    ref_eta : float, optional
        The efficiency of the reference storage model (default is 0.95).
    ref_ratio : float, optional
        The desired ratio of self-discharge losses to total losses for the
        reference model (default is 0.2).
    other_ratios : tuple of float, optional
        Additional ratios of self-discharge losses to total losses for which to
        generate storage configurations (default is (0, 0.1, 0.5, 1)).

    Returns
    -------
    tuple of (list of (float, float), list of float)
        A list of (eta, tau) pairs for each storage configuration, and a list
        of corresponding loss ratios.
    """
    ref_model = SingleOptModel(ts, ref_eta, 0)
    ref_tau = find_tau_for_loss_ratio(ref_model, ratio=ref_ratio)
    ref_loss = ref_model.results["loss_total"]
    etatau_list = [(ref_eta, ref_tau)]
    for ratio in other_ratios:
        etatau = find_eta_tau_for_abs_losses(ref_model, ratio, ref_loss)
        etatau_list.append(etatau)

    ratios = [
        ref_ratio,
    ] + list(other_ratios)
    return etatau_list, ratios


class SingleOptModel:
    def __init__(self, ts, eta=1, tau=0, build_and_solve=False):
        """
        Initialize the SingleOptModel class.

        This class models a single-storage optimization problem to determine
        the required energy capacity based on a given load profile for a given
        set of loss model parameters `eta` and `tau`.

        Parameters
        ----------
        ts : TimeSeries or iterable
            Time series data representing the load profile. Can be either a
            TimeSeries object or an iterable representing the time series
            vector.
        eta : float, optional
            Efficiency of the storage system, ranging from 0 to 1
            (default is 1).
        tau : float, optional
            Self-discharge rate of the storage system, ranging from 0
            (no self-discharge) to 1, where the value is defined as the inverse
            of a time constant (default is 0).
        build_and_solve : bool, optional
            If True, the model is built and solved upon initialization
            (default is False).

        """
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
        """
        Internally creates the underlying model with the help of the pyomo
        framework.

        This method sets up the optimization model, including variables,
        constraints, and the objective function, and stores it in the
        `self.model` attribute.
        """
        # Model Instantiation and Index
        model = pyo.ConcreteModel(name="SingleOptModel")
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

        # Add to SingleOptModel object
        self.model = model

    def solve(self, solver="glpk", options=None):
        """
        Internally solves the model and writes the results into the object.

        This method solves the previously built optimization model using the
        specified solver and stores the results in the `self.results`
        attribute.  Ensure that the `.build()` method is called before this
        method.

        Parameters
        ----------
        solver : str, optional
            The solver to use for optimization (default is "glpk").
        options : dict, optional
            Additional options to pass to the solver (default is None).
        """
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
        """
        Writes variables from the pyomo model object into the `self.results`
        property.

        This method extracts relevant variables from the pyomo model and
        organizes them into a dictionary stored in the `self.results`
        attribute.
        """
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
            results[var] = np.array(
                list(getattr(self.model, var).get_values().values())
            )
        results["e_max"] = results["e_max"][0]
        results["e_init"] = results["e_init"][0]
        results["power"] = results["p_plus"] + results["p_minus"]
        results["loss_eta"] = np.sum(
            (
                results["p_plus"] * (1 - self.eta)
                + results["p_minus"] * (1 - 1 / self.eta)
            )
            * self.ts.dt
        )
        results["loss_tau"] = np.sum(results["energy"] * self.tau * self.ts.dt)
        results["loss_total"] = results["loss_eta"] + results["loss_tau"]
        # copy some values from object to results
        results["eta"] = self.eta
        results["tau"] = self.tau
        results["p_max"] = self.p_max
        results["p_min"] = self.p_min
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
