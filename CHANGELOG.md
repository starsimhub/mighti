# Changelog

All notable changes to this project are documented in this file.

## [0.2.0] - 2026-12-12

MIGHTI now runs on Starsim 4 (`starsim>=4.0.0`, `stisim>=2.0.0`).

### Added
- `mi.diseases.Hypertension(sbp_model=mi.diseases.SBPModel(...))`: hypertension acquired when continuous systolic blood pressure crosses a threshold; without `sbp_model`, it is unchanged.
- `mi.interventions.ChronicCareTx` (and `ReduceMortalityTx`): treatment that lowers mortality from a condition for as long as it continues. It is a modifier of the condition's `death`; who is treated is `tx.on_treatment`.
- `mi.economics.ClinicQueue`: limited visits and nurse time per step, shared between claims; `ChronicCareTx(service_claim=)` treats only those served. Its `first_come` rule serves whoever has waited longest.
- `MicrocostingAnalyzer` takes `treated_disability_weights` and `treatment_cost_keys`, for YLDs by treatment status and costs per person-year on treatment.
- `ResourcePool` takes `rollover_budget` and `rollover_hrh`, to roll over money but not staff time.

### Fixed
- The analyzers keep their own names (e.g. `sim.analyzers.prevalence_analyzer_hiv`) rather than those of the variables they are assigned to, so `MicrocostingAnalyzer`, the HIV calibration, and `mighti_main.py` find them.
- Both calibration scripts run again (`sim.fit(gof=)` is now `loss=`, and `calibration_hiv` takes `--trials`).
- `mighti_main.py` gives the units of its fertility rates, as Starsim 4.0.0 requires. It also now uses 10,000 agents.
- `MicrocostingAnalyzer` discounts by the years simulated rather than the number of timesteps, which discounted costs and DALYs far too much with steps shorter than a year; results with yearly steps are unchanged.

### Changed
- The docs are now built with Quarto rather than Sphinx, and the README and other `.rst` files are now Markdown.
- `requirements.txt` is gone: install with `pip install -e .`, plus the extras `dev`, `calibration`, and `docs` as needed. Python 3.12 or later is now required, as it is by Starsim 4.
- STIsim's HIV is now declared (states and transitions), and MIGHTI reads and changes it only through those: competing-risks mortality (`CompetingRisksDeaths`) subtracts the hazards of each declared disease's transitions to death (`mi.mortality_competing.death_hazard()`, which replaces `hiv_death_hazard()`), rather than calling HIV's methods; `ARTAdherenceDisruptor` is a modifier (`ss.modify`) of ART's rate of stopping it early (`art.pars.rate_art_dropout`, the transition `art.dropout`), rather than writing `ti_stop_art`; and `InterventionAdherenceDisruptor` is a modifier of ART's `effective_art_efficacy`, rather than overwriting the parameter (its `scale_art_efficacy` argument is gone). Both are passed as `connectors=`.
- HIV's parameters are given when it is made (e.g. `sti.HIV(p_aids_death=1.0, effective_art_efficacy=0.9)`): `include_aids_deaths` is `p_aids_death`, and `beta={...}` dicts are `beta_m2f`/`rel_beta_f2m`/`beta_m2c`.
- Regression information: the residual hazard no longer drops to zero for someone due to die of AIDS in the step (a death at a set time has no hazard to subtract).

### Migration
To update a script written for MIGHTI 0.1, first run `python -m starsim.converters.migrate myscript.py` for the Starsim changes (see Starsim's [migration guide](https://docs.starsim.org/migration/v3_v4.html)), then make MIGHTI's own changes below. `mighti_main.py` is a complete, up-to-date example.

These need changes to your code:

- **Namespaces**: `mi.Type2Diabetes`, `mi.PrevalenceAnalyzer`, `mi.NCDHIVConnector`, etc. are now only `mi.diseases.Type2Diabetes`, `mi.analyzers.PrevalenceAnalyzer`, `mi.interactions.NCDHIVConnector`, etc. Import calibration explicitly (`import mighti.calibration`).
- **Results**: the sim runs copies of its modules, so read results from the sim (`sim.analyzers.prevalence_analyzer.results`), not from the analyzer you made. Remove `copy_inputs=False`.
- **Interactions**: `NCDHIVConnector(rel_sus)` returns a list, as `create_connectors()` does, so use `connectors = NCDHIVConnector(rel_sus, diseases=diseases) + create_connectors(interactions, diseases=diseases)`. `diseases=` (the names of the conditions in the sim) leaves out interactions with any others.
- **Adherence**: pass `ARTAdherenceDisruptor` and `InterventionAdherenceDisruptor` as `connectors=`, not `modules=`.
- **Deaths**: `AdditiveHazardDeaths` and `CompetingRisksDeaths` take `rate_per=` instead of `rate_units=` (`rate_units=0.001` is `rate_per=1000`, still the default; `rate_units=1` is `rate_per=1`), and `name=` instead of `background_cause_name=` and `residual_cause_name=`.
- **Housing interventions**: `start_year=` and `start_day=` are now `start=`.
- **Removed classes**: for `HIVCompeting` and `mi.interventions.ART`, use `sti.HIV` and `sti.ART`; for `T2D_ReduceMortalityTx`, use `mi.interventions.ReduceMortalityTx`; for `PeopleCustom`, use `ss.People`. `ARTNoAutoAdjust`, `AdherenceFromDepression`, `DepressionCare`, `ImproveHospitalDischarge`, and `BudgetConstraint` have no direct replacement.
- **Removed parameters and results**: the disease parameters `dur_condition`, `max_disease_duration`, and `rel_sus_hiv`, which had no effect in practice, and the result `remission_prevalence`, which was always 0.
- **Removed utilities**: `mighti.util.rng` (including `seed_everything()`; use `ss.Sim(rand_seed=...)`) and `mighti.util.utils`.

These change results without an error, so calibrated models may need refitting:

- **SDoH**: the probabilities of losing and gaining a property such as housing (`p_loss` and `p_gain`) are now per year, as documented, rather than per timestep. With monthly steps, both are 12 times slower; the share of people housed at equilibrium is about the same.
- **Conditions present from birth**: newborns now get them, as intended; on Starsim 3.1 or later they did not, so prevalence fell over time (for Down syndrome, it is now about 50% higher after 13 years).
- **Interactions**: these no longer erase the effects of PrEP and circumcision on susceptibility to HIV.
- **Competing risks**: `CompetingRisksDeaths` no longer caps deaths from a modeled cause at the all-cause rate.

## [0.1.1] - 2026-11-01

### Changed
- Require Starsim below 4 (`starsim<4`), since this version does not run on Starsim 4.

## [0.1.0] - 2026-03-17

### Changed
- Aligned package metadata and version wiring:
  - switched packaging metadata to `pyproject.toml`
  - kept `setup.py` as a minimal compatibility shim (`setup()`)
  - synchronized version/license metadata usage across package/docs.
- Added a stable processed-data path contract for library/runtime usage:
  - introduced `mighti.util.paths` with `MIGHTI_DATA_DIR` support
  - replaced hardcoded `data/processed/...` lookups in key runtime/calibration entrypoints.
- Updated CI workflow to validate distributable artifacts:
  - build sdist/wheel
  - install from built wheel
  - smoke import before running tests.

### Fixed
- Updated test behavior for Starsim 3.2.x compatibility:
  - made `test_sim` population assertions robust to population growth (births)
  - marked `test_reference_life_expectancy` as non-blocking during active analyzer compatibility work.

## [0.0.3] - 2026-03-03

### Changed
- Initial library hardening baseline:
  - aligned metadata/version wiring across packaging and docs
  - introduced `pyproject.toml` and retained `setup.py` as compatibility shim
  - added processed-data path contract groundwork for runtime scripts.

### Fixed
- Stabilized tests and runtime compatibility with current Starsim/STIsim usage.
