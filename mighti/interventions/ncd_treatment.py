"""
Chronic care: treatment that lowers mortality from a condition for as long as it continues, without curing it
"""

import numpy as np
import starsim as ss

from mighti.analyzers.disability_weights import canonical_dw_key
from mighti.economics.clinic_queue import ClinicQueue
from mighti.util.people import to_mask

__all__ = ['ELIGIBILITY_MODES', 'ChronicCareTx', 'ReduceMortalityTx', 'make_ncd_treatment', 'chronic_care_eligible_mask', 'on_treatment_mask']

ELIGIBILITY_MODES = ('affected', 'all_affected') # Synonyms: everyone with the condition


def chronic_care_eligible_mask(sim, disease, mode='affected'):
    """ Who has the condition, as a boolean array by UID; `mode` is one of `ELIGIBILITY_MODES` """
    if str(mode).lower() not in ELIGIBILITY_MODES:
        raise ValueError(f'Unknown eligibility mode {mode!r}; choose from {ELIGIBILITY_MODES}')
    return to_mask(sim, disease.active)


def on_treatment_mask(sim, disease):
    """ Who is on chronic care for a condition (a module, e.g. `sim.diseases.hypertension`), from any `ChronicCareTx` in the sim, as a boolean array by UID """
    mask = np.zeros(int(sim.people.uid.len_used), dtype=bool)
    for tx in sim.interventions():
        if isinstance(tx, ChronicCareTx) and sim.diseases[tx.disease_key] is disease: # Not by name, since a disease can be named after the variable it was assigned to
            mask |= to_mask(sim, tx.on_treatment)
    return mask


class ChronicCareTx(ss.modify):
    """
    Chronic care for a condition: those treated keep it (`affected`), but their mortality from it is multiplied by `rel_death_on_treatment`

    Each step, those on treatment stay on it with probability `continuation_prob_per_step`, and others who are eligible
    start it with probability `initiation_prob_per_step`; those no longer eligible stop (so someone who remits during a step stops at the next one). By default, everyone eligible is
    treated. Who is on treatment is `tx.on_treatment`, and each agent's multiplier on mortality is `tx.rel_death`; it
    modifies the condition's transition `death`.

    Args:
        disease (str): the condition, which is one acquired over life (e.g. 'Type2Diabetes', 'hypertension', or an alias such as 'T2D')
        eligibility (str/func): 'affected' (everyone with the condition), or a function of the sim and the disease returning a boolean
            array by UID, UIDs, or a condition on states (e.g. `lambda sim, disease: disease.affected & (sim.people.age > 40)`)
        rel_death_on_treatment (float): relative mortality from the condition while treated
        rel_death_off_treatment (float): relative mortality of those who have stopped treatment
        initiation_prob_per_step (float): probability of starting treatment in each step, not converted by the timestep
        continuation_prob_per_step (float): probability of staying on treatment in each step, likewise
        service_claim (str): if given, only those served for this claim by a `ClinicQueue` in the step are treated in it; the queue must
            come before this in the sim's interventions. If the sim has no queue, everyone is served
        kwargs (dict): passed to `ss.modify`, e.g. `name` or `label`

    **Example**:
    ```python
    tx = mi.interventions.ChronicCareTx('hypertension', rel_death_on_treatment=0.5, initiation_prob_per_step=0.2)
    sim = ss.Sim(diseases=mi.diseases.Hypertension(csv_path=csv_path), interventions=tx)
    ```
    """
    def __init__(self, disease, eligibility='affected', rel_death_on_treatment=0.5, rel_death_off_treatment=1.0,
                 initiation_prob_per_step=1.0, continuation_prob_per_step=1.0, service_claim=None, name=None, **kwargs):
        for key, p in dict(initiation_prob_per_step=initiation_prob_per_step, continuation_prob_per_step=continuation_prob_per_step).items():
            if not 0 <= p <= 1:
                raise ValueError(f'{key} must be between 0 and 1, not {p}')
        if not callable(eligibility) and str(eligibility).lower() not in ELIGIBILITY_MODES:
            raise ValueError(f'Unknown eligibility={eligibility!r}; choose from {ELIGIBILITY_MODES} or supply a function')
        self.disease_key = canonical_dw_key(disease)
        super().__init__(f'{self.disease_key}.death', multiply=self.death_multiplier, name=name or f'{self.disease_key}_{type(self).__name__.lower()}', **kwargs)
        self.eligibility = eligibility
        self.rel_death_on_treatment = float(rel_death_on_treatment)
        self.rel_death_off_treatment = float(rel_death_off_treatment)
        self.service_claim = service_claim
        self.define_pars(
            p_initiate = ss.bernoulli(p=initiation_prob_per_step),
            p_continue = ss.bernoulli(p=continuation_prob_per_step),
        )
        self.define_states(
            ss.BoolState('on_treatment', label='On treatment'),
            ss.FloatArr('rel_death', default=1.0, label='Relative mortality'),
        )
        return

    def death_multiplier(self, sim):
        """ Each agent's multiplier on mortality from the condition """
        return self.rel_death

    def eligible(self):
        """ Who can be treated now, as a boolean array by UID: those eligible and, with a `service_claim`, served by the queue """
        sim = self.sim
        disease = sim.diseases[self.disease_key]
        if callable(self.eligibility):
            mask = to_mask(sim, self.eligibility(sim, disease), label=f'eligibility of {self.name}')
        else:
            mask = chronic_care_eligible_mask(sim, disease, self.eligibility)
        if self.service_claim is not None:
            for queue in sim.interventions():
                if isinstance(queue, ClinicQueue):
                    mask &= queue.served_mask(self.service_claim)
        return mask

    def step(self):
        eligible = self.eligible()
        treated = to_mask(self.sim, self.on_treatment)
        start = self.pars.p_initiate.filter(ss.uids(np.flatnonzero(eligible & ~treated)))
        stay = self.pars.p_continue.filter(ss.uids(np.flatnonzero(eligible & treated)))
        treated[stay] = False # Leaving those who stop
        stop = ss.uids(np.flatnonzero(treated))
        self.on_treatment[start] = True
        self.rel_death[start] = self.rel_death_on_treatment
        self.on_treatment[stop] = False
        self.rel_death[stop] = self.rel_death_off_treatment
        super().step()
        return


class ReduceMortalityTx(ChronicCareTx):
    """ `ChronicCareTx` with the argument names `eligibility_mode` (for `eligibility`) and `rel_death_reduction` (for `rel_death_on_treatment`, the relative mortality while treated) """
    def __init__(self, disease, eligibility_mode='affected', rel_death_reduction=0.5, **kwargs):
        super().__init__(disease, eligibility=eligibility_mode, rel_death_on_treatment=rel_death_reduction, **kwargs)
        return


def make_ncd_treatment(disease, eligibility_mode='affected', **kwargs):
    """ The same as `ReduceMortalityTx` """
    return ReduceMortalityTx(disease, eligibility_mode=eligibility_mode, **kwargs)
