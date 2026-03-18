"""Tests for the Scheil-Gulliver solidification simulation."""

import pytest
import numpy as np
from numpy.testing import assert_allclose
from pycalphad import Database
from pycalphad.simulations.scheil import simulate_scheil_solidification, ScheilResult
import pycalphad.variables as v
from pycalphad.tests.datasets import PBSN_TDB, ALFE_TDB

PBSN_DBF = Database(PBSN_TDB)
ALFE_DBF = Database(ALFE_TDB)


@pytest.mark.solver
class TestScheilResult:
    def test_empty_result_repr(self):
        r = ScheilResult()
        assert "empty" in repr(r)

    def test_result_has_expected_attributes(self):
        r = ScheilResult()
        assert hasattr(r, 'temperatures')
        assert hasattr(r, 'fraction_liquid')
        assert hasattr(r, 'phase_fractions')
        assert hasattr(r, 'liquid_composition')


@pytest.mark.solver
class TestScheilSolidification:
    def test_pbsn_eutectic(self):
        """Pb-Sn eutectic system Scheil solidification.

        Starting from a hypoeutectic Pb-30at%Sn alloy, the simulation should:
        - Start fully liquid
        - Precipitate FCC_A1 (Pb-rich) first
        - Enrich Sn in the liquid toward the eutectic
        - End near the eutectic temperature (~454 K)
        """
        result = simulate_scheil_solidification(
            PBSN_DBF,
            ['PB', 'SN', 'VA'],
            ['LIQUID', 'FCC_A1', 'BCT_A5'],
            {v.X('SN'): 0.3},
            start_temperature=700,
            step_temperature=-2.0,
            min_liquid_fraction=0.02,
        )
        assert isinstance(result, ScheilResult)
        assert len(result.temperatures) > 5
        # Should start at 700 K
        assert result.temperatures[0] == 700.0
        # Liquid fraction should decrease monotonically
        for i in range(1, len(result.fraction_liquid)):
            assert result.fraction_liquid[i] <= result.fraction_liquid[i - 1] + 1e-10
        # At least one solid phase should form
        assert len(result.phase_fractions) > 0
        # Sn content in liquid should increase (enrichment toward eutectic)
        sn_liq = result.liquid_composition.get('SN', [])
        if len(sn_liq) > 2:
            assert sn_liq[-1] >= sn_liq[0] - 1e-6

    def test_pbsn_repr(self):
        """ScheilResult repr includes temperature range and phase info."""
        result = simulate_scheil_solidification(
            PBSN_DBF,
            ['PB', 'SN', 'VA'],
            ['LIQUID', 'FCC_A1', 'BCT_A5'],
            {v.X('SN'): 0.3},
            start_temperature=700,
            step_temperature=-5.0,
            min_liquid_fraction=0.05,
        )
        repr_str = repr(result)
        assert "ScheilResult" in repr_str
        assert "steps=" in repr_str
        assert "T_range" in repr_str

    def test_mass_conservation(self):
        """Total solid + liquid fractions should sum to ~1 at each step."""
        result = simulate_scheil_solidification(
            PBSN_DBF,
            ['PB', 'SN', 'VA'],
            ['LIQUID', 'FCC_A1', 'BCT_A5'],
            {v.X('SN'): 0.3},
            start_temperature=700,
            step_temperature=-2.0,
            min_liquid_fraction=0.02,
        )
        for i in range(len(result.temperatures)):
            total_solid = sum(
                result.phase_fractions[p][i]
                for p in result.phase_fractions
            )
            total = total_solid + result.fraction_liquid[i]
            assert_allclose(total, 1.0, atol=0.05,
                            err_msg=f"Mass not conserved at step {i}, "
                                    f"T={result.temperatures[i]}")

    def test_negative_step_required(self):
        """step_temperature must be negative."""
        with pytest.raises(ValueError, match="negative"):
            simulate_scheil_solidification(
                PBSN_DBF,
                ['PB', 'SN', 'VA'],
                ['LIQUID', 'FCC_A1', 'BCT_A5'],
                {v.X('SN'): 0.3},
                start_temperature=700,
                step_temperature=1.0,
            )

    def test_missing_liquid_phase_raises(self):
        """Should raise if the liquid phase is not in the active phases."""
        with pytest.raises(ValueError, match="Liquid phase"):
            simulate_scheil_solidification(
                PBSN_DBF,
                ['PB', 'SN', 'VA'],
                ['FCC_A1', 'BCT_A5'],
                {v.X('SN'): 0.3},
                start_temperature=700,
            )

    def test_string_composition_keys(self):
        """Composition can be specified with string keys like 'X(SN)'."""
        result = simulate_scheil_solidification(
            PBSN_DBF,
            ['PB', 'SN', 'VA'],
            ['LIQUID', 'FCC_A1', 'BCT_A5'],
            {'X(SN)': 0.3},
            start_temperature=700,
            step_temperature=-5.0,
            min_liquid_fraction=0.05,
        )
        assert len(result.temperatures) > 3

    def test_min_temperature_stops_simulation(self):
        """Simulation stops when min_temperature is reached."""
        result = simulate_scheil_solidification(
            PBSN_DBF,
            ['PB', 'SN', 'VA'],
            ['LIQUID', 'FCC_A1', 'BCT_A5'],
            {v.X('SN'): 0.3},
            start_temperature=700,
            step_temperature=-2.0,
            min_temperature=600,
        )
        assert all(t >= 600 for t in result.temperatures)

    def test_fully_liquid_at_start(self):
        """At a temperature well above the liquidus, system should be fully liquid."""
        result = simulate_scheil_solidification(
            PBSN_DBF,
            ['PB', 'SN', 'VA'],
            ['LIQUID', 'FCC_A1', 'BCT_A5'],
            {v.X('SN'): 0.3},
            start_temperature=900,
            step_temperature=-5.0,
            min_liquid_fraction=0.05,
        )
        # First step should have ~100% liquid
        assert_allclose(result.fraction_liquid[0], 1.0, atol=0.01)
