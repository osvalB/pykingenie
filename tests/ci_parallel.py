"""Keep related tests together for CI's pytest-xdist workers (AI-assisted)."""

from xdist.scheduler import LoadFileScheduling


# Approximate serial seconds. Start expensive files first and let xdist
# distribute the shorter files as workers become available.
_SECONDS = {
    "test_joint_sck_replicates": 83,
    "test_bivalent_analyte": 46,
    "test_fitter_surface": 42,  # includes test_parameter_correlation
    "test_main_solution": 30,
    "test_induced_fit_signal_ratio": 20,
    "test_fitter_surface_two_site_heterogeneous_ligand": 16,
    "test_mass_transport_analytical": 16,
    "test_fitter_robustness": 9,
    "test_single_cycle_loo_coverage": 8,
    "test_steady_state_asymmetric_ci95": 8,
    "test_fitting_solution": 7,
    "test_fitting_solution_2": 7,
    "test_mass_transport_model": 6,
}


class _FitFileScheduling(LoadFileScheduling):
    def _split_scope(self, nodeid):
        # Both modules reuse the same process-local cache of induced fits.
        path = super()._split_scope(nodeid)
        if path == "tests/test_parameter_correlation.py":
            return "tests/test_fitter_surface.py"
        return path


def pytest_xdist_make_scheduler(config, log):
    return _FitFileScheduling(config, log)


def pytest_collection_modifyitems(items):
    # Stable sorting preserves the order inside files with module-level state.
    items.sort(key=lambda item: -_SECONDS.get(item.path.stem, 0))
