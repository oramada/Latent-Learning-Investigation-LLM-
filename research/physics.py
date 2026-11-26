"""Idealized apparatus and independently checkable reference outcomes for ordinary prose."""

from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import combinations, product
from random import Random

G = Fraction(981, 100)
SOURCE_URLS = {
    'work_energy': 'https://openstax.org/books/university-physics-volume-1/pages/7-3-work-energy-theorem',
    'spring_work': 'https://openstax.org/books/university-physics-volume-1/pages/7-key-equations',
    'spring_force': 'https://openstax.org/books/university-physics-volume-1/pages/5-6-common-forces',
    'coasting_stop': 'https://openstax.org/books/college-physics/pages/7-2-kinetic-energy-and-the-work-energy-theorem',
}
SPEED_TOLERANCE = Decimal('0.05')
DISTANCE_TOLERANCE = Decimal('0.05')
COMPONENT_FIELDS = (
    ('ramp', 'drop', 'ramp drop', 'm'),
    ('spring', 'compression', 'spring compression', 'm'),
    ('push', 'push_force', 'pushing force', 'N'),
)
SETTINGS = {
    'mass': (Fraction(1), Fraction(2), Fraction(3), Fraction(4)),
    'entry_speed': (Fraction(1), Fraction(2), Fraction(3)),
    'brake': (Fraction(2), Fraction(4), Fraction(6), Fraction(8)),
    'drop': (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)),
    'compression': (Fraction(1, 10), Fraction(1, 5), Fraction(3, 10), Fraction(2, 5)),
    'push_force': (Fraction(2), Fraction(4), Fraction(6), Fraction(8)),
}
PARAMETERS = {
    'mass': ('cart mass', 'kg'), 'entry_speed': ('approach speed', 'm/s'), 'brake': ('braking force', 'N'),
    **{field: (label, units) for _, field, label, units in COMPONENT_FIELDS},
}
STIFFNESS = Fraction(80)
PUSH_TRAVEL = Fraction(1, 2)


@dataclass(frozen=True, slots=True)
class Apparatus:
    """Rolling inertia and launch-track losses are omitted; drag is confined to a level strip."""
    mass: Fraction
    entry_speed: Fraction
    brake: Fraction
    drop: Fraction = Fraction()
    compression: Fraction = Fraction()
    push_force: Fraction = Fraction()

    def __post_init__(self):
        if min(self.mass, self.brake) <= 0 or min(self.entry_speed, self.drop, self.compression, self.push_force) < 0:
            raise ValueError('invalid idealized apparatus parameters')

    @property
    def family(self) -> tuple[str, ...]:
        return tuple(kind for kind, field, _, _ in COMPONENT_FIELDS if getattr(self, field))

    @property
    def fields(self) -> tuple[str, ...]:
        return ('mass', 'entry_speed', 'brake', *(field for _, field, _, _ in COMPONENT_FIELDS if getattr(self, field)))


def _profile(speed_squared: Fraction, stop: Fraction) -> tuple[Decimal, Decimal]:
    def decimal(value):
        return Decimal(value.numerator) / Decimal(value.denominator)
    with localcontext() as context:
        context.prec = 40
        return decimal(speed_squared).sqrt(), decimal(stop)


def outcome(device: Apparatus) -> tuple[Decimal, Decimal]:
    """Primary reference from conservation of energy and the work on the brake strip."""
    energy = (device.mass * device.entry_speed ** 2 / 2 + device.mass * G * device.drop
              + STIFFNESS * device.compression ** 2 / 2 + device.push_force * PUSH_TRAVEL)
    return _profile(2 * energy / device.mass, energy / device.brake)


def kinematic_reference(device: Apparatus) -> tuple[Decimal, Decimal]:
    """Stage-wise Newton-force check, including the integral of the linear spring acceleration."""
    squared_speed = device.entry_speed ** 2
    if device.drop:
        # A straight ramp with sin(theta)=1/2 and track length twice the drop.
        acceleration = G / 2
        squared_speed += 2 * acceleration * (2 * device.drop)
    if device.compression:
        # Integrate dv^2/dx = 2a(x) from maximally compressed to relaxed.
        start, end = -device.compression, Fraction()
        squared_speed -= STIFFNESS * (end * end - start * start) / device.mass
    if device.push_force:
        acceleration = device.push_force / device.mass
        squared_speed += 2 * acceleration * PUSH_TRAVEL
    stopping_acceleration = -device.brake / device.mass
    return _profile(squared_speed, -squared_speed / (2 * stopping_acceleration))


def _show(number: Fraction | Decimal) -> str:
    value = Decimal(number.numerator) / Decimal(number.denominator) if isinstance(number, Fraction) else number
    return format(value.quantize(Decimal('0.01')).normalize(), 'f')


def _format_outcome(values: tuple[Decimal, Decimal]) -> str:
    return f'{_show(values[0])} m/s at the strip and {_show(values[1])} m before rest'


def describe(device: Apparatus, style: str, *, component_layout: bool = True) -> str:
    if style not in {'log', 'classroom', 'technician', 'field', 'notebook', 'commissioning'}:
        raise ValueError('unknown authored source family')
    mass = _show(device.mass)
    speed = _show(device.entry_speed)
    brake = _show(device.brake)
    openings = {
        'log': f'A cart of mass {mass} kg arrives at {speed} m/s.',
        'classroom': f'Consider a {mass} kg cart entering the launch track at {speed} m/s.',
        'technician': f'The starting speed of the {mass} kg trolley is {speed} m/s.',
        'field': f'The field sheet lists {speed} m/s for the approach and {mass} kg for the trolley.',
        'notebook': f'We sent a trolley of mass {mass} kg onto a track. It entered at {speed} m/s.',
        'commissioning': f'At entry the test cart traveled at {speed} m/s and had mass {mass} kg.',
    }
    if component_layout:
        stage_descriptions = []
        if device.drop:
            stage_descriptions.append(f'a smooth ramp drops {_show(device.drop)} m')
        if device.compression:
            stage_descriptions.append(f'a spring of stiffness 80 N/m releases from {_show(device.compression)} m of compression')
        if device.push_force:
            stage_descriptions.append(f'a steady push of {_show(device.push_force)} N acts over 0.5 m')
        stage_order = f' Along the launch track, {", then ".join(stage_descriptions)}.' if stage_descriptions else ''
    else:
        stage_order = ''
    return (f'{openings[style]}{stage_order} A level brake strip follows. Its opposing force is {brake} N.'
            ' Ignore rolling inertia and all other losses.')


def observation(device: Apparatus, style: str) -> str:
    return f'{describe(device, style)} The cart reached {_format_outcome(outcome(device))}.'


@dataclass(frozen=True, slots=True)
class Adjustment:
    field: str
    setting: Fraction

    def describe(self) -> str:
        concept, unit = PARAMETERS[self.field]
        return f'The {concept} was changed to {_show(self.setting)} {unit}.'


def distinguishable(left: tuple[Decimal, Decimal], right: tuple[Decimal, Decimal]) -> bool:
    # Apply the tolerances to numbers as presented, allowing each profile its own uncertainty band.
    left = tuple(Decimal(_show(value)) for value in left)
    right = tuple(Decimal(_show(value)) for value in right)
    return any(abs(a - b) > 2 * tolerance for a, b, tolerance in
               zip(left, right, (SPEED_TOLERANCE, DISTANCE_TOLERANCE)))


@dataclass(frozen=True, slots=True)
class Diagnosis:
    apparatus: Apparatus
    style: str
    factual: tuple[Decimal, Decimal]
    observed: tuple[Decimal, Decimal]
    adjustments: tuple[Adjustment, Adjustment, Adjustment]
    label: int

    @property
    def alternatives(self) -> tuple[Adjustment, Adjustment, Adjustment]:
        return self.adjustments

    def prompt(self, adjustment: Adjustment, *, candidate_only: bool = False,
               hide_wiring: bool = False) -> str:
        if candidate_only:
            return adjustment.describe()
        return (f'{describe(self.apparatus, self.style, component_layout=not hide_wiring)}'
                f' The first run measured {_format_outcome(self.factual)}.'
                f' The second run measured {_format_outcome(self.observed)}. {adjustment.describe()}')


def diagnosis(device: Apparatus, style: str, rng: Random) -> Diagnosis | None:
    factual = outcome(device)
    potential = []
    for field in device.fields:
        for value in SETTINGS[field]:
            if value != getattr(device, field):
                change = Adjustment(field, value)
                modified = replace(device, **{field: value})
                reference = outcome(modified)
                if reference != kinematic_reference(modified):
                    raise AssertionError('outcomes disagree across reference methods')
                if distinguishable(factual, reference):
                    potential.append((change, reference))
    admissible = [triple for triple in combinations(potential, 3)
                  if len({change.field for change, _ in triple}) == 3
                  and all(distinguishable(first[1], second[1]) for first, second in combinations(triple, 2))]
    if not admissible:
        return None
    selected = list(rng.choice(admissible))
    observed_change, observed = rng.choice(selected)
    rng.shuffle(selected)
    changes = tuple(item[0] for item in selected)
    return Diagnosis(device, style, factual, observed, changes, changes.index(observed_change))


def configuration_space(families: tuple[tuple[str, ...], ...]):
    for family in families:
        if set(family) - {kind for kind, _, _, _ in COMPONENT_FIELDS}:
            raise ValueError('unknown physical configuration family')
        fields = ('mass', 'entry_speed', 'brake', *(field for kind, field, _, _ in COMPONENT_FIELDS if kind in family))
        for values in product(*(SETTINGS[field] for field in fields)):
            yield Apparatus(**dict(zip(fields, values)))
