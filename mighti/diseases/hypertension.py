"""
Hypertension, acquired at an annual probability or, optionally, by systolic blood pressure (SBP) crossing a threshold
"""

from dataclasses import dataclass

import numpy as np
import starsim as ss
from .base_disease import ChronicDisease

__all__ = ['Hypertension', 'SBPModel']


@dataclass(frozen=True)
class SBPModel:
    """
    The natural history of systolic blood pressure, for `Hypertension(sbp_model=)`

    Each value is a number, an array with a value per agent (by UID), or a function of the sim and the agents
    (`sim, uids`) returning either a number or a value for each of those agents, e.g. by age, sex, or time. All three
    are required: MIGHTI does not choose a population's distribution, slope, or threshold.

    Args:
        initial_sbp (float/array/func): SBP at the start of the sim, or on an agent's first step if born later
        annual_change (float/array/func): change in SBP per year
        threshold (float/array/func): the SBP at or above which it counts as raised
    """
    initial_sbp: object
    annual_change: object
    threshold: object


class Hypertension(ChronicDisease):
    """
    Hypertension: by default, acquired at an annual probability, as any `ChronicDisease`

    With an `sbp_model`, each agent has a systolic blood pressure (`sbp`), which changes every step, and acquires
    hypertension (`affected`, by the transition `onset`) when it first reaches the threshold. `raised_bp` is whether it is
    at or above the threshold now; `affected` is whether it has ever been. The annual probabilities of acquisition and
    `init_prev` are then not used, and modifiers of `rel_sus` have no effect. Screening, treatment, and cardiovascular risk
    are not part of this model.

    Args:
        csv_path (str): path to the parameter CSV file
        pars (dict): parameters, as for `ChronicDisease`
        sbp_model (SBPModel): the natural history of SBP, if any
        kwargs (dict): as for `ChronicDisease`
    """
    def __init__(self, csv_path=None, pars=None, sbp_model=None, **kwargs):
        if sbp_model is not None:
            if not isinstance(sbp_model, SBPModel):
                raise TypeError(f'sbp_model must be an SBPModel or None, not {sbp_model!r}')
            pars = {**(pars or {}), 'init_prev': 0.0} # Who is affected at the start depends on their SBP: see init_post()
            kwargs['onset'] = ss.Transition(ChronicDisease.susceptible, ChronicDisease.affected, when=lambda self: self.raised_bp)
        super().__init__(csv_path, pars, **kwargs)
        self.sbp_model = sbp_model
        if self.uses_continuous_sbp:
            self.define_states(
                ss.FloatArr('sbp', label='Systolic blood pressure'),
                ss.BoolState('raised_bp', label='Raised systolic blood pressure'),
            )
        return

    @property
    def uses_continuous_sbp(self):
        """ Whether hypertension is acquired by SBP crossing a threshold """
        return self.sbp_model is not None

    def sbp_values(self, key, uids):
        """ A value of the SBP model (by name, e.g. 'threshold') for each of these agents """
        given = getattr(self.sbp_model, key)
        values = np.asarray(given(self.sim, uids) if callable(given) else given, dtype=float)
        if values.ndim and not callable(given): # An array by UID
            if values.size <= uids.max(initial=-1):
                raise ValueError(f'{key} returned {values.size} values, but there are {self.sim.people.uid.len_used} agents')
            values = values[uids]
        if values.ndim and values.shape != (len(uids),):
            raise ValueError(f'{key} returned {values.size} values for {len(uids)} agents')
        if not np.isfinite(values).all():
            raise ValueError(f'{key} must be finite')
        return np.broadcast_to(values, len(uids))

    def update_raised(self, uids):
        """ Set who has raised SBP now """
        self.raised_bp[uids] = self.sbp[uids] >= self.sbp_values('threshold', uids)
        return

    def init_post(self):
        super().init_post()
        if self.uses_continuous_sbp: # Those at or above the threshold are affected from the start
            uids = self.sim.people.auids
            self.sbp[uids] = self.sbp_values('initial_sbp', uids)
            self.update_raised(uids)
            self.move(self.susceptible, self.affected, uids=self.raised_bp.uids)
        return

    def init_results(self):
        super().init_results()
        if self.uses_continuous_sbp:
            self.define_results(
                ss.Result('mean_sbp', dtype=float, label='Mean systolic blood pressure'),
                ss.Result('raised_bp_prevalence', dtype=float, label='Prevalence of raised systolic blood pressure'),
            )
        return

    def step(self):
        if self.uses_continuous_sbp:
            uids = self.sim.people.auids
            born = uids[np.isnan(self.sbp[uids])]
            self.sbp[born] = self.sbp_values('initial_sbp', born)
            self.sbp[uids] += self.sbp_values('annual_change', uids)*self.t.dt_year
            self.update_raised(uids)
            if len(uids):
                self.results.mean_sbp[self.ti] = self.sbp[uids].mean()
                self.results.raised_bp_prevalence[self.ti] = self.raised_bp[uids].mean()
        super().step() # Including onset, for those newly at the threshold
        return
