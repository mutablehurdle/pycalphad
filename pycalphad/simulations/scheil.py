"""
Scheil-Gulliver solidification simulation.

This module implements the classical Scheil-Gulliver model for non-equilibrium
solidification. The key assumptions are:

1. Complete mixing in the liquid phase (infinite diffusion in liquid).
2. No diffusion in the solid phases (zero diffusion in solid).
3. Local thermodynamic equilibrium at the solid-liquid interface.

At each temperature step, the equilibrium is computed for the current liquid
composition. Any solid that forms is "frozen" and removed from the system.
The simulation proceeds by stepping down in temperature until the liquid
fraction falls below a threshold or the temperature reaches a lower bound.
"""

import numpy as np
from collections import OrderedDict
import pycalphad.variables as v
from pycalphad.core.equilibrium import equilibrium
from pycalphad.core.utils import unpack_components, filter_phases


class ScheilResult:
    """Container for the results of a Scheil-Gulliver solidification simulation.

    Attributes
    ----------
    temperatures : list of float
        Temperature at each simulation step (K).
    fraction_liquid : list of float
        Fraction of liquid remaining at each step.
    phase_fractions : dict of str to list of float
        Cumulative solid fraction of each phase at each step.
    liquid_composition : dict of str to list of float
        Composition of the liquid phase at each step, keyed by element name.
    """

    def __init__(self):
        self.temperatures = []
        self.fraction_liquid = []
        self.phase_fractions = {}
        self.liquid_composition = {}

    def __repr__(self):
        n_steps = len(self.temperatures)
        if n_steps == 0:
            return "ScheilResult(empty)"
        phases = list(self.phase_fractions.keys())
        return (
            f"ScheilResult(steps={n_steps}, "
            f"T_range=[{self.temperatures[0]:.1f}, {self.temperatures[-1]:.1f}] K, "
            f"solid_phases={phases})"
        )


def simulate_scheil_solidification(dbf, comps, phases, composition,
                                   start_temperature, step_temperature=-1.0,
                                   liquid_phase_name='LIQUID',
                                   min_liquid_fraction=0.01,
                                   min_temperature=None,
                                   verbose=False, eq_kwargs=None):
    """Perform a Scheil-Gulliver solidification simulation.

    Parameters
    ----------
    dbf : Database
        Thermodynamic database containing the relevant parameters.
    comps : list of str
        Names of components to consider (e.g., ``['AL', 'CU', 'VA']``).
    phases : list of str
        Names of phases to consider in the calculation.
    composition : dict
        Initial mole fractions of independent components, e.g.,
        ``{v.X('CU'): 0.05}`` or ``{'X(CU)': 0.05}``.
    start_temperature : float
        Starting temperature in Kelvin.  Should be above the liquidus so that
        the alloy is fully liquid at the start.
    step_temperature : float, optional
        Temperature step size in Kelvin (should be negative for cooling).
        Default is -1.0 K.
    liquid_phase_name : str, optional
        Name of the liquid phase in the database.  Default is ``'LIQUID'``.
    min_liquid_fraction : float, optional
        Stop the simulation when the remaining liquid fraction drops below this
        value.  Default is 0.01 (1%).
    min_temperature : float, optional
        Minimum temperature in Kelvin.  The simulation stops if the temperature
        drops below this value.  Default is 0 K.
    verbose : bool, optional
        If True, print progress information at each step.
    eq_kwargs : dict, optional
        Additional keyword arguments to pass to :func:`pycalphad.equilibrium`.

    Returns
    -------
    ScheilResult
        Object containing temperatures, liquid fractions, solid phase fractions,
        and liquid compositions at each step.

    Examples
    --------
    >>> from pycalphad import Database, variables as v
    >>> from pycalphad.simulations import simulate_scheil_solidification
    >>> dbf = Database('alzn_mey.tdb')
    >>> result = simulate_scheil_solidification(
    ...     dbf, ['AL', 'ZN', 'VA'],
    ...     ['LIQUID', 'FCC_A1', 'HCP_A3'],
    ...     {v.X('ZN'): 0.3},
    ...     start_temperature=1000,
    ... )
    >>> result.temperatures  # doctest: +SKIP
    [1000.0, 999.0, 998.0, ...]
    """
    if min_temperature is None:
        min_temperature = 0.0
    if step_temperature >= 0:
        raise ValueError("step_temperature must be negative for cooling; "
                         f"got {step_temperature}")
    if eq_kwargs is None:
        eq_kwargs = {}

    comps = sorted(unpack_components(dbf, comps))
    active_phases = filter_phases(dbf, comps, phases)

    if liquid_phase_name not in active_phases:
        raise ValueError(
            f"Liquid phase '{liquid_phase_name}' is not among the active "
            f"phases: {active_phases}"
        )

    # Parse composition dict: accept both v.X('CU') and 'X(CU)' forms
    current_liquid_comp = OrderedDict()
    for key, val in composition.items():
        if isinstance(key, v.MoleFraction):
            element = key.species.name
        elif isinstance(key, str) and key.startswith('X('):
            element = key[2:-1]
        else:
            element = str(key)
        current_liquid_comp[element] = float(val)

    # Identify pure elements (excluding VA)
    pure_elements = sorted([sp.name for sp in comps if sp.name != 'VA'])

    # Determine dependent element
    independent_elements = list(current_liquid_comp.keys())
    dependent_elements = [el for el in pure_elements if el not in independent_elements]
    if len(dependent_elements) != 1:
        raise ValueError(
            f"Expected exactly one dependent element, got {dependent_elements}. "
            f"Provide compositions for all independent elements."
        )
    dependent_element = dependent_elements[0]

    result = ScheilResult()
    for el in pure_elements:
        result.liquid_composition[el] = []

    fraction_liquid = 1.0
    temperature = start_temperature

    while fraction_liquid > min_liquid_fraction and temperature > min_temperature:
        # Build conditions for this step
        conds = {v.T: temperature, v.P: 101325, v.N: 1}
        for el, x_val in current_liquid_comp.items():
            conds[v.X(el)] = max(x_val, 1e-10)

        # Compute equilibrium
        eq = equilibrium(dbf, comps, active_phases, conds, **eq_kwargs)

        # Extract results
        phase_names = np.squeeze(eq.Phase.values)
        phase_fracs = np.squeeze(eq.NP.values)
        phase_compositions = np.squeeze(eq.X.values)

        # Handle scalar (single-vertex) case
        if phase_names.ndim == 0:
            phase_names = np.array([str(phase_names)])
            phase_fracs = np.array([float(phase_fracs)])
            phase_compositions = phase_compositions.reshape(1, -1)

        # Find the liquid phase fraction in this equilibrium
        liquid_frac_in_eq = 0.0
        for i, pname in enumerate(phase_names):
            pname_str = str(pname).strip()
            if pname_str == liquid_phase_name:
                liquid_frac_in_eq = float(phase_fracs[i])
                liquid_vertex = i
                break

        if liquid_frac_in_eq <= 0 or np.isnan(liquid_frac_in_eq):
            # No liquid found: solidification complete
            # Distribute the remaining liquid among the solid phases
            result.temperatures.append(temperature)
            result.fraction_liquid.append(0.0)
            for el in pure_elements:
                result.liquid_composition[el].append(
                    current_liquid_comp.get(el, np.nan))

            # Assign remaining liquid fraction to solid phases
            remaining = fraction_liquid
            for i, pname in enumerate(phase_names):
                pname_str = str(pname).strip()
                if pname_str == '' or pname_str == 'nan':
                    continue
                if pname_str not in result.phase_fractions:
                    result.phase_fractions[pname_str] = [0.0] * (
                        len(result.temperatures) - 1)
                frac_i = float(phase_fracs[i])
                if not np.isnan(frac_i):
                    increment = remaining * frac_i
                else:
                    increment = 0.0
                prev = (result.phase_fractions[pname_str][-1]
                        if result.phase_fractions[pname_str] else 0.0)
                result.phase_fractions[pname_str].append(prev + increment)

            # Backfill phases that didn't appear in final step
            for phase in result.phase_fractions:
                if len(result.phase_fractions[phase]) < len(result.temperatures):
                    prev = (result.phase_fractions[phase][-1]
                            if result.phase_fractions[phase] else 0.0)
                    result.phase_fractions[phase].append(prev)

            if verbose:
                solid_str = ", ".join(
                    f"{p}={result.phase_fractions[p][-1]:.4f}"
                    for p in result.phase_fractions
                    if result.phase_fractions[p][-1] > 0)
                print(f"T={temperature:.1f} K: No liquid remaining. "
                      f"Solidification complete. Solids: {solid_str}")
            break

        # Compute the fraction of liquid consumed to form solids
        # fraction_solid_formed = fraction_liquid * (1 - liquid_frac_in_eq)
        solid_fraction_formed = fraction_liquid * (1 - liquid_frac_in_eq)
        fraction_liquid *= liquid_frac_in_eq

        # Record step
        result.temperatures.append(temperature)
        result.fraction_liquid.append(fraction_liquid)

        # Record liquid composition
        component_names = [str(c) for c in eq.coords['component'].values]
        for j, el in enumerate(component_names):
            x_liq = float(phase_compositions[liquid_vertex, j])
            result.liquid_composition[el].append(x_liq)

        # Update current_liquid_comp for the next step
        for j, el in enumerate(component_names):
            x_liq = float(phase_compositions[liquid_vertex, j])
            if el in current_liquid_comp:
                current_liquid_comp[el] = x_liq

        # Record solid phase fractions
        for i, pname in enumerate(phase_names):
            pname_str = str(pname).strip()
            if pname_str == liquid_phase_name or pname_str == '' or pname_str == 'nan':
                continue
            if pname_str not in result.phase_fractions:
                # Backfill with zeros for previous steps
                result.phase_fractions[pname_str] = [0.0] * (
                    len(result.temperatures) - 1)
            increment = solid_fraction_formed * float(phase_fracs[i]) / (
                1.0 - liquid_frac_in_eq) if (1.0 - liquid_frac_in_eq) > 0 else 0.0
            prev = (result.phase_fractions[pname_str][-1]
                    if result.phase_fractions[pname_str] else 0.0)
            result.phase_fractions[pname_str].append(prev + increment)

        # Backfill phases that didn't appear this step
        for phase in result.phase_fractions:
            if len(result.phase_fractions[phase]) < len(result.temperatures):
                prev = (result.phase_fractions[phase][-1]
                        if result.phase_fractions[phase] else 0.0)
                result.phase_fractions[phase].append(prev)

        if verbose:
            solid_str = ", ".join(
                f"{p}={result.phase_fractions[p][-1]:.4f}"
                for p in result.phase_fractions
                if result.phase_fractions[p][-1] > 0)
            print(f"T={temperature:.1f} K: f_liq={fraction_liquid:.4f}, "
                  f"solids: {solid_str}")

        # Step temperature
        temperature += step_temperature

    return result
