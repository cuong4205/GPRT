"""Check a simulation trace independently of its route feasibility checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import fsum, hypot, isclose

from .data import DroneInstance, Settings
from .routing import EPS
from .simulator import Episode


@dataclass(slots=True)
class TripAudit:
    remaining: dict[int, str]
    airborne: tuple[int, float] | None = None
    drone_customers: set[int] = field(default_factory=set)


def audit_episode(instance: DroneInstance, settings: Settings, episode: Episode) -> None:
    released: set[int] = set()
    departed: set[int] = set()
    served: set[int] = set()
    vehicles: set[int] = set()
    trips: dict[int, TripAudit] = {}
    routes = []
    truck_edges = []
    drone_edges = []
    drone_count = 0
    previous_time = -float("inf")

    def require(condition, message):
        if not condition:
            raise ValueError(f"{instance.name}: {message}")

    def distance(a, b):
        p, q = instance.customers[a], instance.customers[b]
        return hypot(p.x - q.x, p.y - q.y)

    for moment, kind, *details in episode.events:
        require(moment >= previous_time, "event time went backwards")
        previous_time = moment
        if kind == "release":
            cid, = details
            require(0 < cid <= instance.customer_count and cid not in released, "invalid order release")
            require(abs(moment - instance.release[cid]) <= EPS, "wrong release time")
            released.add(cid)
        elif kind == "depart":
            vid, stops, sorties = details
            require(0 <= vid < instance.max_vehicles and vid not in trips, "invalid vehicle departure")
            require(len(stops) >= 2 and stops[0] == stops[-1] == 0
                    and len(sorties) == len(stops) - 1, "invalid depot trip")
            truck_customers = stops[1:-1]
            drone_customers = tuple(cid for cid in sorties if cid)
            customers = (*truck_customers, *drone_customers)
            ids = set(customers)
            require(bool(ids) and len(ids) == len(customers) and ids <= released
                    and not (ids & departed), "duplicate or unreleased trip order")
            require(all(instance.drone_allowed[cid] for cid in drone_customers), "ineligible drone order")
            require(fsum(instance.customers[cid].demand for cid in customers) <= settings.truck_capacity + EPS,
                    "truck overloaded")
            trips[vid] = TripAudit({**dict.fromkeys(truck_customers, "truck"),
                                   **dict.fromkeys(drone_customers, "drone")},
                                  drone_customers=set(drone_customers))
            routes.append((vid, *stops, -1, *sorties))
            departed.update(ids)
            vehicles.add(vid)
            for a, b, cid in zip(stops, stops[1:], sorties):
                truck_edges.append(distance(a, b))
                if cid:
                    drone_edges.extend((distance(a, cid), distance(cid, b)))
        elif kind in {"deliver", "launch", "recover", "return"}:
            vid, *payload = details
            require(vid in trips, "event outside a trip")
            trip = trips[vid]
            if kind == "launch":
                cid, = payload
                require(trip.airborne is None and cid in trip.drone_customers, "invalid launch")
                trip.airborne = cid, moment
            elif kind == "recover":
                cid, = payload
                require(trip.airborne is not None and trip.airborne[0] == cid
                        and moment - trip.airborne[1] <= settings.endurance + EPS
                        and cid not in trip.remaining, "invalid recovery")
                trip.airborne = None
                trip.drone_customers.remove(cid)
            elif kind == "deliver":
                cid, mode = payload
                require(trip.remaining.get(cid) == mode and cid not in served, "invalid delivery")
                customer = instance.customers[cid]
                require(customer.ready_time - EPS <= moment <= customer.due_date + EPS, "outside time window")
                if mode == "drone":
                    require(trip.airborne is not None and trip.airborne[0] == cid, "drone delivered while idle")
                    drone_count += 1
                trip.remaining.pop(cid)
                served.add(cid)
            else:
                require(not trip.remaining and trip.airborne is None and not trip.drone_customers,
                        "unfinished trip at return")
                require(moment <= instance.depot.due_date + EPS, "late depot return")
                del trips[vid]
    require(not trips and len(released) == instance.customer_count and served == departed,
            "incomplete order accounting")
    require(tuple(routes) == episode.routes and len(served) == episode.delivered
            and len(vehicles) == episode.vehicles and drone_count == episode.drone_deliveries,
            "trace and reported service disagree")
    require(isclose(fsum(truck_edges), episode.truck_km, rel_tol=1e-12, abs_tol=1e-8)
            and isclose(fsum(drone_edges), episode.drone_km, rel_tol=1e-12, abs_tol=1e-8),
            "trace and reported distance disagree")
