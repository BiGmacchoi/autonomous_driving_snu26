"""Configuration for GoStop V3: reaching the exit on the rightmost lane of a three-lane road.

Every constant the documents quote lives here (or, for the scenario ranges, in ``synth.py``), so
the documents and the code cannot drift apart: road geometry, vehicle sizes, the action set, the
ego's cruise controller, the car-following and lane-changing model of the other vehicles, the
driver types of congested traffic, the enforcement (CCTV) zone, the reward weights and the judge
thresholds.

V3 task (team decision 2026-11-10): three lanes, lane 0 = leftmost. The ego starts in lane 0 at
x = 0. Lane 2 itself is the exit lane: from x = 200 m on the road becomes two main lanes plus a
separate right lane, so the ego must be settled in lane 2 when it passes that point (there is no
separate exit zone, and no lane change is possible after it).
Five situations: free flow; congestion whose drivers leave the queue, yield to the ego or compete
with it (one third each); a stretch of lane 1 blocked by stopped vehicles; a CCTV zone in which
lane changes are prohibited and which the ego learns of only shortly before it; a long slow platoon
in lane 1. Everything inherited from V2 keeps its V2 value.
"""
from dataclasses import dataclass, field, fields, is_dataclass

LMAX = 4                                   # lane slots in the tensors (V3 uses 3 of them)


@dataclass
class RoadConfig:
    length: float = 700.0                  # straight expressway [m]; an episode never reaches its end
    lane_w: float = 3.5
    lanes_choices: tuple = (3,)            # V3: always three same-direction lanes (lane 0 = leftmost)
    v_limit: float = 22.0                  # speed limit [m/s] (about 80 km/h, urban expressway)
    x_exit: float = 200.0                  # from here the rightmost lane is separated from the other two [m]

    def lane_y(self, n_lanes, i):
        """Centre line of lane ``i`` on a road with ``n_lanes`` lanes."""
        return (n_lanes - 1) / 2 * self.lane_w - i * self.lane_w


@dataclass
class VehicleConfig:
    ego_l: float = 4.5
    ego_w: float = 1.9
    car_l: float = 4.5
    car_w: float = 1.9
    truck_l: float = 12.0
    truck_w: float = 2.5


@dataclass
class ActionConfig:
    """9 discrete actions = lane command (0 keep, 1 go right, 2 go left) x speed change (brake /
    hold / accelerate). Action index = lane * 3 + speed."""
    lc_duration: float = 3.0               # a lane change takes 3 s at expressway speed, no abort
    acc_levels: tuple = (-3.0, 0.0, 1.5)   # brake, hold, accelerate [m/s^2]
    v_min: float = 0.0                     # the ego may stop (traffic jams)


@dataclass
class SpeedConfig:
    """The shared cruise controller of the rule policies: cruise at v0, brake behind a lead in the
    lane the ego is in or changing into that is closer than
    ``lead_s0 + lead_T v + closing^2 / (2 lead_decel)`` (a comfortable braking distance)."""
    cruise_tol: float = 0.3
    lead_s0: float = 4.0
    lead_T: float = 1.2
    lead_decel: float = 2.0                # the closing speed is to be shed at this deceleration [m/s^2]


@dataclass
class CarConfig:
    """The other vehicles: IDM car following plus a probabilistic lane change with a safety check,
    and (congestion only) three driver types that react to an ego waiting beside their lane."""
    a_max: float = 1.5
    b_comf: float = 2.5
    s0: float = 2.5
    T: float = 1.2
    a_min: float = -6.0
    lane_overlap: float = 2.4              # |dy| below this: the vehicle occupies that lane
    react_time: float = 1.0                # a driver notices the ego in its lane only after this long [s]
    lc_duration: float = 3.0
    safe_front_s0: float = 6.0             # a lane change needs this front gap + safe_front_T * v ...
    safe_front_T: float = 0.5
    safe_rear_gap: float = 6.0             # ... and this rear gap ...
    safe_decel: float = 2.0                # ... and nobody would have to brake harder than this [m/s^2]
    forced_dist: float = 150.0             # a car this close to a blocked stretch tries to leave the lane [m]
    # driver types (congestion). The ego "asks" for a driver's lane while it drives in the lane to
    # the left of that driver, is not changing lanes, and its centre is between req_behind behind
    # and req_ahead ahead of the driver's centre.
    req_ahead: float = 20.0
    req_behind: float = 5.0
    leave_p_lc: float = 0.10               # leave: tries to go left out of the queue this often [1/s]
    yield_decel: float = -3.0              # yield: follows the ego as its leader, braking at most this hard
    compete_T: float = 0.4                 # compete: closes up on its own leader with this headway ...
    compete_s0: float = 1.0                # ... and this standstill gap ...
    compete_a_max: float = 2.5             # ... accelerating this hard


@dataclass
class ZoneConfig:
    """The CCTV / police zone: from x_cctv to the exit point, lane changes are prohibited
    for everyone. Other vehicles start none there; an ego lane change whose lane-line crossing
    (lc_duration / 2 after the start) is at or after x_cctv is a violation. The ego learns the
    zone exists only when it reaches x_notice."""
    hidden_before_notice: bool = True


@dataclass
class RewardConfig:
    """Used only for learning (not for the rule policies or the gate). Aligned with the gate
    (design doc, outcome order): with a miss as the zero point, a success is always positive, a
    risky entry always negative and a contact the most negative, so discounting cannot reorder them."""
    progress: float = 1.0                  # x (dx / distance to the exit point): about +1 per episode
    exit_bonus: float = 4.0                # paid when the exit is reached ...
    exit_time_bonus: float = 4.0           # ... plus this x time efficiency
    at_fault: float = -15.0                # any contact, at fault or not
    collision: float = -15.0
    danger: float = -10.0
    violation: float = -10.0               # an ego lane change crossing the lane line inside the CCTV zone
    missed: float = 0.0
    lane_change: float = -0.05
    terminate_on_collision: bool = True


@dataclass
class JudgeConfig:
    danger_gap: float = 3.0                # target-lane bumper gap below this [m] is dangerous
    danger_decel: float = 3.0              # ... or a target-lane follower would have to brake harder
    decel_margin: float = 2.0              # ... to stop closing in while keeping this gap [m]
    react_time: float = 1.0                # ... after first driving on for this reaction time [s]
    lc_window: float = 1.0                 # the judge keeps watching this long after the change ends [s]
    fault_window: float = 2.0              # a contact this soon after a lane change is the ego's fault [s]
    time_allow: float = 20.0               # time lost (vs the reference time) at which efficiency is 0 [s]
    hard_brake: float = -3.0               # ego decelerations at or below this count as hard braking
    # score = safety x exit x time efficiency (team decision 2026-11-10: multiplicative factors)
    risk_factor: float = 0.2               # safety factor when there was a dangerous change or a violation
    missed_factor: float = 0.3             # exit factor when the exit was missed or the time ran out
    time_floor: float = 0.5                # time factor = floor + (1 - floor) x time efficiency when reached


@dataclass
class SimConfig:
    dt: float = 0.1
    t_max: float = 90.0                    # a 5 m/s queue needs this long to crawl to the exit
    road: RoadConfig = field(default_factory=RoadConfig)
    veh: VehicleConfig = field(default_factory=VehicleConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    car: CarConfig = field(default_factory=CarConfig)
    zone: ZoneConfig = field(default_factory=ZoneConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)

    @property
    def steps(self):
        return int(round(self.t_max / self.dt))

    @property
    def n_actions(self):
        return 3 * len(self.action.acc_levels)

    def to_dict(self):
        return _to_dict(self)

    @classmethod
    def from_dict(cls, d):
        return _from_dict(cls, d)


_SUB = {"road": RoadConfig, "veh": VehicleConfig, "action": ActionConfig, "speed": SpeedConfig,
        "car": CarConfig, "zone": ZoneConfig, "reward": RewardConfig, "judge": JudgeConfig}


def _to_dict(obj):
    out = {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        out[f.name] = _to_dict(v) if is_dataclass(v) else (list(v) if isinstance(v, tuple) else v)
    return out


def _from_dict(cls, d):
    kw = {}
    names = {f.name for f in fields(cls)}
    for k, v in d.items():
        if k not in names:
            continue
        if k in _SUB:
            kw[k] = _from_dict(_SUB[k], v)
        elif isinstance(v, list):
            kw[k] = tuple(v)
        else:
            kw[k] = v
    return cls(**kw)
