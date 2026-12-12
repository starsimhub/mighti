"""Generic person-level service queue with refillable per-step capacity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import starsim as ss

from mighti.util.people import to_mask

__all__ = ["QUEUE_RULES", "ClaimRecipe", "ClinicQueue"]

QUEUE_RULES = ("priority", "first_come", "random")


@dataclass(frozen=True)
class ClaimRecipe:
    name: str
    eligibility: object
    slots: float = 1.0
    nurse_min: float = 0.0
    usd: float = 0.0

    def __post_init__(self):
        if not callable(self.eligibility):
            raise TypeError("ClaimRecipe eligibility must be callable")


class ClinicQueue(ss.Intervention):
    """Refill capacity each step and serve caller-defined claims.

    The rule sets who is served first: ``"priority"`` takes claims in the order of
    the recipes, and people by UID within each; ``"first_come"`` takes whoever has
    waited longest for a claim (``wait_days``), whatever the claim, with ties by
    UID; ``"random"`` takes them in random order. A wait starts when a person
    becomes eligible, and starts again once they are served, so under
    ``"first_come"`` people eligible in every step take turns.

    Eligibility callables receive the simulation and return a state or a condition
    on states (e.g. ``sim.diseases.hypertension.affected``), a boolean mask with a
    value per UID, or an integer array of UIDs. Put the queue before the
    interventions that read it (``ChronicCareTx(service_claim=)``) in the sim.
    """

    def __init__(
        self,
        recipes,
        slots_per_step=np.inf,
        nurse_min_per_step=np.inf,
        rule="priority",
        *args,
        **kwargs,
    ):
        kwargs.setdefault("name", "clinic_queue")
        super().__init__(*args, **kwargs)
        rule = (rule or "priority").lower()
        if rule not in QUEUE_RULES:
            raise ValueError(f"Unknown queue rule {rule!r}; choose from {QUEUE_RULES}")
        if not recipes:
            raise ValueError("ClinicQueue requires at least one claim recipe")
        self.slots_per_step = float(slots_per_step)
        self.nurse_min_per_step = float(nurse_min_per_step)
        self.rule = rule
        self.recipes = dict(recipes)
        for name, recipe in self.recipes.items():
            if name != recipe.name:
                raise ValueError(
                    f"Recipe key {name!r} does not match recipe name {recipe.name!r}"
                )
        self.rng_order = ss.random()  # For rule="random"
        self.served = {}
        self.wait_days = {}
        self.history = []

    def init_pre(self, sim):
        super().init_pre(sim)
        n = int(sim.people.uid.len_used)
        self._dt_days = self.t.dt_year * 365.25
        for name in self.recipes:
            self.served[name] = np.zeros(n, dtype=bool)
            self.wait_days[name] = np.zeros(n, dtype=float)

    def _resize(self, n: int) -> None:
        for name in self.recipes:
            if self.served[name].size < n:
                pad = n - self.served[name].size
                self.served[name] = np.pad(self.served[name], (0, pad))
                self.wait_days[name] = np.pad(self.wait_days[name], (0, pad))

    def served_mask(self, claim: str, n: int | None = None) -> np.ndarray:
        """Boolean mask of people served this step for ``claim``."""
        n = int(n if n is not None else self.sim.people.uid.len_used)
        arr = self.served.get(claim)
        if arr is None:
            raise KeyError(f"Unknown queue claim {claim!r}")
        if arr.size < n:
            out = np.zeros(n, dtype=bool)
            out[: arr.size] = arr
            return out
        return arr[:n]

    def _demand_uids(self, sim, claim: str) -> np.ndarray:
        return np.flatnonzero(to_mask(sim, self.recipes[claim].eligibility(sim), label=f"Claim {claim!r} eligibility"))

    def _ordered_claims(self, bundles: list[tuple[str, np.ndarray]]) -> list[tuple[str, int]]:
        """Return (claim, uid) in service order."""
        rows: list[tuple[str, int]] = []
        if self.rule == "priority":
            for name, uids in bundles:
                for uid in np.sort(uids):
                    rows.append((name, int(uid)))
            return rows
        for name, uids in bundles:
            for uid in uids:
                rows.append((name, int(uid)))
        if self.rule == "random":
            return [rows[i] for i in np.argsort(self.rng_order.rvs(len(rows)))] if rows else rows
        # first_come: the longest wait, then by uid and claim name
        rows.sort(key=lambda r: (-self.wait_days[r[0]][r[1]], r[1], r[0]))
        return rows

    def step(self):
        sim = self.sim
        n = int(sim.people.uid.len_used)
        self._resize(n)
        for name in self.recipes:
            self.served[name][:] = False

        slots = self.slots_per_step
        nurse = self.nurse_min_per_step
        bundles = [(name, self._demand_uids(sim, name)) for name in self.recipes]
        for name, uids in bundles:  # Those no longer eligible leave the queue
            waiting = np.zeros(n, dtype=bool)
            waiting[uids] = True
            self.wait_days[name][~waiting] = 0.0
        demand = {name: int(uids.size) for name, uids in bundles}
        served_n = {name: 0 for name in self.recipes}

        for claim, uid in self._ordered_claims(bundles):
            rec = self.recipes[claim]
            if rec.slots > slots or rec.nurse_min > nurse:
                self.wait_days[claim][uid] += self._dt_days
                continue
            slots -= rec.slots
            nurse -= rec.nurse_min
            self.served[claim][uid] = True
            self.wait_days[claim][uid] = 0.0
            served_n[claim] += 1

        self.history.append(
            dict(
                ti=int(sim.ti),
                slots_left=float(slots),
                nurse_left=float(nurse),
                demand=demand,
                served=dict(served_n),
                unmet={k: demand[k] - served_n[k] for k in demand},
            )
        )

    def summarize(self) -> dict:
        if not self.history:
            return {}
        unmet = {k: 0 for k in self.recipes}
        demand = {k: 0 for k in self.recipes}
        served = {k: 0 for k in self.recipes}
        for row in self.history:
            for k, v in row["demand"].items():
                demand[k] = demand.get(k, 0) + v
            for k, v in row["served"].items():
                served[k] = served.get(k, 0) + v
            for k, v in row["unmet"].items():
                unmet[k] = unmet.get(k, 0) + v
        wait = {
            k: float(np.mean(self.wait_days[k])) if self.wait_days[k].size else 0.0
            for k in self.recipes
        }
        return dict(
            rule=self.rule,
            slots_per_step=self.slots_per_step,
            demand=demand,
            served=served,
            unmet=unmet,
            mean_wait_days=wait,
        )
