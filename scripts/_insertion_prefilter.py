"""Optional compiled prefilter for experiment replays with integer demands.

The simulator still schedules and scores every surviving insertion. The filter
only avoids building candidates that would be rejected by `routing.schedule`.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numba import njit

from dvrpsim_drone.routing import EPS, insertions
from dvrpsim_drone.simulator import DroneModel


@njit(cache=True)
def _advance(origin, end, drone, clock, data, distances, parameters):
    truck_speed, drone_speed, truck_service, drone_service, endurance, launch, recovery, _ = parameters
    truck_arrival = clock + distances[origin, end] / truck_speed
    if drone:
        if not data[drone, 3]:
            return math.inf
        arrival = (clock + launch) + distances[origin, drone] / drone_speed
        delivered = max(arrival, data[drone, 0]) + drone_service
        if delivered > data[drone, 1] + EPS:
            return math.inf
        drone_arrival = delivered + distances[drone, end] / drone_speed
        rendezvous = max(truck_arrival + launch, drone_arrival) + recovery
        if endurance - (rendezvous - clock) < -EPS:
            return math.inf
        truck_arrival = rendezvous
    if end:
        departure = max(truck_arrival, data[end, 0]) + truck_service
        return departure if departure <= data[end, 1] + EPS else math.inf
    return truck_arrival


@njit(cache=True)
def _fits(stops, sorties, first, clock, data, distances, parameters):
    for leg in range(first, len(sorties)):
        clock = _advance(stops[leg], stops[leg + 1], sorties[leg], clock, data, distances, parameters)
        if not math.isfinite(clock):
            return False
    return clock <= parameters[-1] + EPS


@njit(cache=True)
def _candidates(stops, sorties, customer, drone_allowed, start, limit, skip, data, distances, parameters):
    feasible = np.zeros(2 * min(limit, len(sorties) - skip), dtype=np.bool_)
    new_stops = np.empty(len(stops) + 1, dtype=np.int64)
    new_sorties = np.empty(len(sorties) + 1, dtype=np.int64)
    prefix = np.empty(len(sorties), dtype=np.float64)
    prefix[0] = start
    for leg in range(len(sorties) - 1):
        prefix[leg + 1] = _advance(stops[leg], stops[leg + 1], sorties[leg], prefix[leg],
                                   data, distances, parameters)
    index = 0
    first = len(sorties) - skip - 1
    for gap in range(first, max(-1, first - limit), -1):
        sortie = sorties[gap]
        new_stops[:gap + 1] = stops[:gap + 1]
        new_stops[gap + 1] = customer
        new_stops[gap + 2:] = stops[gap + 1:]
        new_sorties[:gap + 1] = sorties[:gap + 1]
        new_sorties[gap + 1] = 0
        new_sorties[gap + 2:] = sorties[gap + 1:]
        feasible[index] = _fits(new_stops, new_sorties, gap, prefix[gap], data, distances, parameters)
        index += 1
        if sortie:
            new_sorties[gap] = 0
            new_sorties[gap + 1] = sortie
            feasible[index] = _fits(new_stops, new_sorties, gap, prefix[gap], data, distances, parameters)
            index += 1
        elif drone_allowed:
            replacement = sorties.copy()
            replacement[gap] = customer
            feasible[index] = _fits(stops, replacement, gap, prefix[gap], data, distances, parameters)
            index += 1
    return feasible[:index]


@lru_cache(maxsize=16)
def _inputs(instance, settings):
    customers = instance.customers
    data = np.array([(item.ready_time, item.due_date, item.demand, allowed)
                     for item, allowed in zip(customers, instance.drone_allowed, strict=True)])
    distances = np.array([[math.hypot(a.x - b.x, a.y - b.y) for b in customers] for a in customers])
    parameters = (settings.truck_speed, settings.drone_speed, settings.truck_service,
                  settings.drone_service, settings.endurance, settings.launch, settings.recovery,
                  instance.depot.due_date)
    return data, distances, parameters


@lru_cache(maxsize=8192)
def _plan_arrays(plan):
    return np.asarray(plan.stops, dtype=np.int64), np.asarray(plan.sorties, dtype=np.int64)


class PrefilteredDroneModel(DroneModel):
    audit = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._integer_demands = all(float(item.demand).is_integer() for item in self.instance.customers)
        self._inputs = _inputs(self.instance, self.settings) if self._integer_demands else None

    def best_insertion(self, cid, plans, now, *, limit, skip=0):
        if self._inputs is None:
            return super().best_insertion(cid, plans, now, limit=limit, skip=skip)
        best = None
        seen_empty = False
        drone_allowed = self.config.drone_enabled and self.instance.drone_allowed[cid]
        instance = self.instance
        customers = instance.customers
        for vid, (plan, prior) in plans.items():
            if len(plan.sorties) <= skip:
                continue
            orders = plan.orders
            if not orders:
                if seen_empty:
                    continue
                seen_empty = True
            all_orders = (*orders, cid)
            if (sum(customers[item].demand for item in all_orders) > self.settings.truck_capacity + EPS
                    or any(instance.release[item] > now + EPS for item in all_orders)):
                if self.audit:
                    assert all(self.schedule_plan(candidate, now) is None
                               for candidate in insertions(plan, cid, drone_allowed, limit, skip=skip))
                continue
            stops, sorties = _plan_arrays(plan)
            feasible = _candidates(stops, sorties, cid, drone_allowed, now, limit, skip, *self._inputs)
            if not feasible.any() and not self.audit:
                continue
            candidates = insertions(plan, cid, drone_allowed, limit, skip=skip)
            for index, (allowed, candidate) in enumerate(zip(feasible, candidates, strict=True)):
                if not allowed:
                    if self.audit:
                        assert self.schedule_plan(candidate, now) is None
                    continue
                result = self.schedule_plan(candidate, now)
                if result is None:
                    if self.audit:
                        raise AssertionError("Prefilter passed a schedule that should be infeasible")
                    continue
                key = self.rank(cid, vid, plan, prior, candidate, result, now), vid, index
                if best is None or key < best[0]:
                    best = key, candidate, result
        return best
