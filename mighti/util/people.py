""" Selecting people """

import numpy as np
import starsim as ss

__all__ = ['to_mask']


def to_mask(sim, who, label='who'):
    """
    The living agents among those selected, as a boolean array by UID

    Args:
        sim (Sim): the sim
        who (array): a state (e.g. `disease.affected`), or a condition on states; a boolean array with a value per UID; or an array of UIDs
        label (str): what is being selected, for error messages
    """
    n = int(sim.people.uid.len_used)
    who = np.asarray(who.raw[:n] if isinstance(who, ss.Arr) else who)
    if who.dtype == bool:
        if who.shape != (n,):
            raise ValueError(f'{label} returned a boolean array of shape {who.shape}; expected a boolean mask of length {n}, one value per UID')
        mask = who
    else:
        uids = who.astype(int).ravel()
        if uids.size and (uids.min() < 0 or uids.max() >= n):
            raise ValueError(f'{label} returned invalid UIDs')
        mask = np.zeros(n, dtype=bool)
        mask[uids] = True
    return mask & np.asarray(sim.people.alive.raw[:n], dtype=bool)
