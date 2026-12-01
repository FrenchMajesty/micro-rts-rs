"""Small adversarial states for native-versus-Java differential testing."""

import copy


def unit(i, kind, player, x, y, *, hp=None, cargo=0):
    return dict(
        ID=i,
        type=kind,
        player=player,
        x=x,
        y=y,
        resources=cargo,
        hitpoints=hp
        if hp is not None
        else {
            "Worker": 1,
            "Base": 10,
            "Barracks": 4,
            "Light": 4,
            "Heavy": 8,
            "Ranged": 1,
            "Resource": 1,
        }[kind],
    )


def state(units, actions=(), *, time=0, resources=(5, 5), width=8, height=8, walls=()):
    terrain = ["0"] * (width * height)
    for x, y in walls:
        terrain[y * width + x] = "1"
    return dict(
        nextUnitId=max(u["ID"] for u in units) + 1,
        gameState=dict(
            time=time,
            pgs=dict(
                width=width,
                height=height,
                terrain="".join(terrain),
                players=[dict(ID=p, resources=r) for p, r in enumerate(resources)],
                units=units,
            ),
            actions=list(actions),
        ),
    )


def pending(i, time, kind, **kwargs):
    return dict(ID=i, time=time, action=dict(type=kind, **kwargs))


def fixtures():
    """(name, initial full state, first joint vector command, cycles to compare)."""
    yield (
        "mutual_lethal",
        state([unit(0, "Worker", 0, 1, 1), unit(1, "Worker", 1, 2, 1)]),
        [[[9, 5, 0, 0, 0, 0, 0, 25]], [[10, 5, 0, 0, 0, 0, 0, 23]]],
        5,
    )
    yield (
        "contested_move",
        state([unit(0, "Worker", 0, 1, 1), unit(1, "Worker", 1, 3, 1)]),
        [[[9, 1, 1, 0, 0, 0, 0, 0]], [[11, 1, 3, 0, 0, 0, 0, 0]]],
        12,
    )
    yield (
        "spawn_move_conflict",
        state([unit(0, "Base", 0, 1, 1), unit(1, "Worker", 1, 3, 1)]),
        [[[9, 4, 0, 0, 0, 1, 3, 0]], [[11, 1, 3, 0, 0, 0, 0, 0]]],
        55,
    )
    yield (
        "harvest_last_resource",
        state(
            [
                unit(0, "Worker", 0, 1, 1),
                unit(1, "Worker", 1, 3, 1),
                unit(2, "Resource", -1, 2, 1, cargo=1),
            ]
        ),
        [[[9, 2, 0, 1, 0, 0, 0, 0]], [[11, 2, 0, 3, 0, 0, 0, 0]]],
        22,
    )
    yield (
        "production_budget",
        state(
            [
                unit(0, "Base", 0, 1, 1),
                unit(1, "Base", 0, 4, 1),
                unit(2, "Base", 1, 6, 6),
            ],
            resources=(1, 5),
        ),
        [[[9, 4, 0, 0, 0, 2, 3, 0], [12, 4, 0, 0, 0, 2, 3, 0]], []],
        52,
    )
    yield (
        "killed_producer_still_completes",
        state(
            [unit(0, "Base", 0, 1, 1, hp=1), unit(1, "Worker", 1, 2, 1)],
            [
                pending(1, 45, 5, x=1, y=1),
                pending(0, 0, 4, parameter=2, unitType="Worker"),
            ],
            time=49,
        ),
        [[], []],
        2,
    )
    yield (
        "attack_hits_vacated_cell",
        state(
            [unit(0, "Worker", 0, 1, 1), unit(1, "Worker", 1, 2, 1)],
            [pending(1, 0, 1, parameter=2), pending(0, 5, 5, x=2, y=1)],
            time=9,
        ),
        [[], []],
        2,
    )
    yield (
        "attack_before_move",
        state(
            [unit(0, "Worker", 0, 1, 1), unit(1, "Worker", 1, 2, 1)],
            [pending(0, 5, 5, x=2, y=1), pending(1, 0, 1, parameter=2)],
            time=9,
        ),
        [[], []],
        2,
    )
    yield (
        "ranged_euclidean",
        state([unit(0, "Ranged", 0, 1, 1), unit(1, "Heavy", 1, 3, 3)]),
        [[[9, 5, 0, 0, 0, 0, 0, 40]], []],
        6,
    )
    yield (
        "illegal_move_duration",
        state([unit(0, "Worker", 0, 1, 1), unit(1, "Base", 1, 6, 6)], walls=[(2, 1)]),
        [[[9, 1, 1, 0, 0, 0, 0, 0]], []],
        11,
    )
    for action_type in (1, 4):
        for edge in ("left", "right"):
            # Java reserves a raw linear index before rejecting the edge order.
            # Its row-wrapped destination conflicts with the second worker.
            units = [
                unit(0, "Worker", 0, 0 if edge == "left" else 7, 1),
                unit(
                    1,
                    "Worker",
                    0,
                    6 if edge == "left" else 1,
                    0 if edge == "left" else 2,
                ),
                unit(2, "Base", 1, 6, 6),
            ]
            direction = 3 if edge == "left" else 1
            first = [
                8 if edge == "left" else 15,
                action_type,
                direction,
                0,
                0,
                direction,
                1,
                0,
            ]
            second = [
                6 if edge == "left" else 17,
                1,
                1 if edge == "left" else 3,
                0,
                0,
                0,
                0,
                0,
            ]
            yield (
                f"edge_{edge}_{'move' if action_type == 1 else 'produce'}_reservation",
                state(units, resources=(20, 5)),
                [[first, second], []],
                12,
            )
    yield (
        "unaffordable_production_wait_duration",
        state([unit(0, "Worker", 0, 1, 1), unit(1, "Base", 1, 6, 6)], resources=(0, 5)),
        [[[9, 4, 0, 0, 0, 1, 1, 0]], []],
        201,
    )
    yield (
        "unaffordable_production_filters_following_move",
        state(
            [
                unit(0, "Worker", 0, 1, 1),
                unit(1, "Worker", 0, 4, 1),
                unit(2, "Base", 1, 6, 6),
            ],
            resources=(0, 5),
        ),
        [[[9, 4, 0, 0, 0, 1, 1, 0], [12, 1, 1, 0, 0, 0, 0, 0]], []],
        201,
    )
    yield (
        "illegal_base_attack_duration",
        state([unit(0, "Base", 0, 1, 1), unit(1, "Worker", 1, 2, 1)]),
        [[[9, 5, 0, 0, 0, 0, 0, 25]], []],
        11,
    )
    yield (
        "illegal_base_harvest_duration",
        state(
            [
                unit(0, "Base", 0, 1, 1),
                unit(1, "Worker", 1, 3, 1),
                unit(2, "Resource", -1, 2, 1, cargo=1),
            ]
        ),
        [[[9, 2, 0, 1, 0, 0, 0, 0]], []],
        11,
    )
    yield (
        "reserved_cost_and_destination",
        state(
            [
                unit(0, "Base", 0, 1, 1),
                unit(1, "Worker", 0, 3, 1),
                unit(2, "Base", 1, 6, 6),
            ],
            [pending(0, 0, 4, parameter=1, unitType="Worker")],
            time=1,
            resources=(1, 5),
        ),
        [[], []],
        52,
    )
    for remaining in (4, 5):
        yield (
            f"move_away_attack_eta_{remaining}",
            state(
                [unit(0, "Worker", 0, 1, 1), unit(1, "Worker", 1, 2, 1)],
                [pending(1, 0, 1, parameter=1)],
                time=10 - remaining,
            ),
            [[], []],
            6,
        )
    yield (
        "return_cargo",
        state(
            [
                unit(0, "Worker", 0, 1, 1, cargo=1),
                unit(1, "Base", 0, 2, 1),
                unit(2, "Base", 1, 6, 6),
            ]
        ),
        [[[9, 3, 0, 0, 1, 0, 0, 0]], []],
        12,
    )
    yield (
        "rai_byte_projection",
        state(
            [
                unit(0, "Worker", 0, 1, 1),
                unit(1, "Base", 1, 6, 6),
                unit(2, "Resource", -1, 0, 0, cargo=300),
            ]
        ),
        [[], []],
        2,
    )
    yield (
        "rectangular_walls",
        state(
            [unit(0, "Heavy", 0, 1, 1), unit(1, "Ranged", 1, 4, 2)],
            width=6,
            height=4,
            walls=[(1, 0), (2, 2)],
        ),
        [[[7, 1, 1, 0, 0, 0, 0, 0]], [[16, 1, 0, 0, 0, 0, 0, 0]]],
        12,
    )
    for kind, duration in (
        ("Base", 200),
        ("Barracks", 100),
        ("Heavy", 120),
        ("Light", 80),
        ("Ranged", 100),
    ):
        producer = "Worker" if kind in ("Base", "Barracks") else "Barracks"
        yield (
            f"produce_{kind}",
            state(
                [unit(0, producer, 0, 1, 1), unit(1, "Base", 1, 6, 6)],
                resources=(20, 5),
            ),
            [
                [
                    [
                        9,
                        4,
                        0,
                        0,
                        0,
                        2,
                        (
                            "Resource",
                            "Base",
                            "Barracks",
                            "Worker",
                            "Light",
                            "Heavy",
                            "Ranged",
                        ).index(kind),
                        0,
                    ]
                ],
                [],
            ],
            duration + 1,
        )


def verify_fixtures(engine, classpath, map_path):
    from .competition import NativeMicroRTS, JavaCompetitionOracle, compare

    results = []
    for rai in (False, True):
        with JavaCompetitionOracle(engine, classpath, map_path, rai=rai) as java:
            for name, snapshot, orders, cycles in fixtures():
                native = NativeMicroRTS(map_path, rai=rai)
                native.load(copy.deepcopy(snapshot))
                compare(native, java.request(cmd="load", snapshot=snapshot))
                for i in range(cycles):
                    native.step(orders if i == 0 else [[], []])
                    compare(
                        native,
                        java.request(cmd="step", orders=orders if i == 0 else [[], []]),
                    )
                    if native.frame[1]:
                        break
                results.append(
                    dict(
                        name=name,
                        view="rai" if rai else "gridnet",
                        compared_ticks=native.frame[0] - snapshot["gameState"]["time"],
                    )
                )
    return results
