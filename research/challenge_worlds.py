"""Exact reference worlds for independent ordinary-language challenge corpora."""

from dataclasses import dataclass
from fractions import Fraction as Q

from .rse import Record

OPENSTAX = 'https://openstax.org/books/'
SOURCES = {
    'circuits': OPENSTAX + 'university-physics-volume-2/pages/10-2-resistors-in-series-and-parallel',
    'levers': OPENSTAX + 'university-physics-volume-1/pages/12-1-conditions-for-static-equilibrium',
    'calorimetry': OPENSTAX + 'university-physics-volume-2/pages/1-4-heat-transfer-specific-heat-and-calorimetry',
}


@dataclass(frozen=True)
class World:
    fields: tuple[str, ...]
    options: tuple[tuple[int, ...], ...]
    layouts: tuple[str, str, str]
    outcomes: tuple[str, str]
    units: tuple[str, str]
    precision: tuple[int, int]
    facts: tuple[tuple[str, str, str], ...]
    roots: tuple[str, ...]
    assumption: str


WORLDS = {
    'circuits': World(
        ('source voltage in volts', 'resistance of the first resistor in ohms',
         'resistance of the second resistor in ohms', 'resistance of the third resistor in ohms'),
        (tuple(range(6, 31, 2)), *((tuple(range(2, 21, 2)),) * 3)),
        ('all three resistors in series', 'all three resistors in parallel',
         'the first resistor in series with a parallel branch containing the other two resistors'),
        ('supply current', 'voltage across the first resistor'), ('amperes', 'volts'), (2, 2),
        (('source-voltage', 'An ideal supply maintains a voltage difference between its two terminals.', 'current'),
         ('resistor', 'A resistor relates the voltage across it to the current through it.', 'equivalent-resistance'),
         ('current', 'Charge conservation makes currents entering and leaving a junction equal in total.', 'voltage-drop'),
         ('equivalent-resistance', 'Series resistances add and parallel conductances add.', 'current'),
         ('voltage-drop', 'Voltage drops along a path depend on the current and the resistance of each element.', '')),
        ('source-voltage', 'resistor'), 'The source and connecting wires are ideal. The resistors obey Ohm’s law.'),
    'levers': World(
        ('first downward load in newtons', 'second downward load in newtons', 'third downward load in newtons',
         'first arm length in meters', 'second arm length in meters', 'third arm length in meters'),
        ((tuple(range(2, 14)),) * 3 + (tuple(range(1, 9)),) * 3),
        ('the first and second loads lie left of the pivot and the third lies right',
         'the first load lies left of the pivot and the other loads lie right',
         'the first and third loads lie right of the pivot and the second lies left'),
        ('clockwise moment of the loads', 'upward reaction at the pivot'), ('newton meters', 'newtons'), (0, 0),
        (('pivot', 'A pivot defines the axis about which moments are measured.', 'moment'),
         ('load', 'A vertical load contributes to the support reaction and can exert a moment about the pivot.', 'vertical-equilibrium'),
         ('moment', 'A perpendicular force produces a moment equal to force times the lever arm.', 'lever-arm'),
         ('vertical-equilibrium', 'A stationary beam has zero total vertical force.', 'moment'),
         ('lever-arm', 'Lever arms on opposite sides give opposite signs for the same downward force.', '')),
        ('pivot', 'load'), 'The beam is massless and held horizontal by an external pure couple and an ideal pivot.'),
    'calorimetry': World(
        ('first sample heat capacity in joules per degree', 'second sample heat capacity in joules per degree',
         'third sample heat capacity in joules per degree', 'first sample temperature in degrees Celsius',
         'second sample temperature in degrees Celsius', 'third sample temperature in degrees Celsius'),
        ((tuple(range(3, 17)),) * 3 + (tuple(range(54, 89, 2)), tuple(range(8, 39, 2)), tuple(range(12, 49, 2)))),
        ('the vessel has negligible heat capacity', 'the vessel has heat capacity 5 joules per degree at 20 degrees Celsius',
         'the vessel has heat capacity 10 joules per degree at 30 degrees Celsius'),
        ('equilibrium temperature', 'heat released by the first sample'), ('degrees Celsius', 'joules'), (2, 2),
        (('vessel', 'An insulated vessel prevents heat exchange with its surroundings.', 'energy-balance'),
         ('heat-capacity', 'Heat capacity is the energy needed for a unit change in the sample temperature.', 'heat-transfer'),
         ('energy-balance', 'Heat released by warmer material balances heat gained by cooler material.', 'equilibrium'),
         ('heat-transfer', 'Without phase changes the energy transferred is capacity times temperature change.', 'energy-balance'),
         ('equilibrium', 'Thermal contact continues until the participating materials have a common temperature.', '')),
        ('vessel', 'heat-capacity'), 'The vessel is insulated and no sample changes phase. All stated heat capacities are constant.'),
}


def bank(world: World) -> dict[str, Record]:
    return {key: Record(key, fact, (link,) if link else ()) for key, fact, link in world.facts}


def _node_voltages(voltage: int, edges: tuple[tuple[int, int], ...], resistors: tuple[int, ...]) -> tuple[Q, Q]:
    """Independent exact circuit reference using node-current balance."""
    internal = sorted(set(node for edge in edges for node in edge) - {0, 1})
    columns = {node: index for index, node in enumerate(internal)}
    matrix = [[Q(0) for _ in range(len(internal) + 1)] for _ in internal]
    for (a, b), resistor in zip(edges, resistors, strict=True):
        g = Q(1, resistor)
        for here, there in ((a, b), (b, a)):
            if here not in columns:
                continue
            row = matrix[columns[here]]
            row[columns[here]] += g
            if there in columns:
                row[columns[there]] -= g
            elif there == 1:
                row[-1] += g * voltage
    for index in range(len(internal)):
        row = matrix[index]
        divisor = row[index]
        matrix[index] = normalized = [part / divisor for part in row]
        for other, other_row in enumerate(matrix):
            if other != index:
                factor = other_row[index]
                matrix[other] = [a - factor * b for a, b in zip(other_row, normalized, strict=True)]
    nodes = {0: Q(0), 1: Q(voltage), **{node: matrix[index][-1] for node, index in columns.items()}}
    supply = sum(abs(nodes[a] - nodes[b]) / resistor for (a, b), resistor in zip(edges, resistors, strict=True)
                 if 1 in (a, b))
    a, b = edges[0]
    return Q(supply), abs(nodes[a] - nodes[b])


def measured(domain: str, layout: int, values: tuple[int, ...]) -> tuple[Q, Q]:
    """Compute both outputs and assert an independent physical identity or solver."""
    if domain == 'circuits':
        voltage, r1, r2, r3 = values
        equivalent = (r1 + r2 + r3, 1 / (Q(1, r1) + Q(1, r2) + Q(1, r3)),
                      r1 + Q(r2 * r3, r2 + r3))[layout]
        current = Q(voltage) / equivalent
        result = (current, Q(voltage) if layout == 1 else current * r1)
        edges = (((1, 2), (2, 3), (3, 0)), ((1, 0), (1, 0), (1, 0)),
                 ((1, 2), (2, 0), (2, 0)))[layout]
        reference = _node_voltages(voltage, edges, (r1, r2, r3))
    elif domain == 'levers':
        forces, distances = values[:3], values[3:]
        signs = ((-1, -1, 1), (-1, 1, 1), (1, -1, 1))[layout]
        result = (Q(sum(x * f * d for x, f, d in zip(signs, forces, distances, strict=True))), Q(sum(forces)))
        # Solve equilibrium with the compensating couple after moving the origin
        # one meter right. The pivot reaction contributes its own moment then.
        reaction = -sum(-force for force in forces)
        moved = sum((x * d - 1) * f for x, f, d in zip(signs, forces, distances, strict=True))
        reference = Q(moved + reaction), Q(reaction)
    elif domain == 'calorimetry':
        capacities, temperatures = values[:3], values[3:]
        vessel_c, vessel_t = ((0, 0), (5, 20), (10, 30))[layout]
        total_energy = sum(c * t for c, t in zip(capacities, temperatures, strict=True)) + vessel_c * vessel_t
        equilibrium = Q(total_energy, sum(capacities) + vessel_c)
        result = equilibrium, capacities[0] * (temperatures[0] - equilibrium)
        # Balance heat lost by the warm sample against gains, using its initial
        # temperature as the energy reference for every other participant.
        c0, c1, c2 = capacities
        t0, t1, t2 = temperatures
        loss = Q(c0 * (c1 * (t0 - t1) + c2 * (t0 - t2) + vessel_c * (t0 - vessel_t)), c0 + c1 + c2 + vessel_c)
        reference = t0 - loss / c0, loss
    else:
        raise KeyError(domain)
    if result != reference:
        raise AssertionError(f'physical reference disagrees in {domain}')
    return result


def display(value: Q, precision: int) -> str:
    factor = 10**precision
    sign = '-' if value < 0 else ''
    rounded = round(abs(value) * factor)
    return f'{sign}{rounded // factor}.{rounded % factor:0{precision}d}' if precision else f'{sign}{rounded}'


def context(domain: str, layout: int, values: tuple[int, ...], *, evaluation: bool, variant: int = 0) -> str:
    world = WORLDS[domain]
    pairs = tuple(zip(world.fields, values, strict=True))
    setup = world.layouts[layout]
    if evaluation:
        clauses = ' '.join(f'The {key} was {value}.' for key, value in pairs[::-1])
        return f'An inspection gives this arrangement. {setup.capitalize()}. {world.assumption} {clauses}'
    if variant % 2:
        clauses = ', '.join(f'{key} of {value}' for key, value in pairs)
        return f'Laboratory notes list a {clauses}. In this setup, {setup}. {world.assumption}'
    clauses = ' '.join(f'The {key} is {value}.' for key, value in pairs)
    return f'The apparatus is arranged with {setup}. {clauses} {world.assumption}'


def observation(domain: str, layout: int, values: tuple[int, ...], variant: int) -> str:
    world = WORLDS[domain]
    outcome = measured(domain, layout, values)
    facts = ' '.join(f'The {name} is {display(value, digits)} {unit}.'
                     for name, value, digits, unit in zip(world.outcomes, outcome, world.precision, world.units, strict=True))
    return f'{context(domain, layout, values, evaluation=False, variant=variant)} {facts}'
