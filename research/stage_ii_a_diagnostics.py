"""Exact development diagnostics for teacher semantics and routed composition."""

import argparse
import gzip
import json
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

from .masked_exposure import Layout, observe, recover


def teacher_fixture(q: int) -> dict:
    layout = Layout(((0, 0), (0, 1), (1, 0), (1, 1)), (2, 2), 2)
    minimum_distance = Fraction(q - 1, q)
    semantic_errors = decoded_errors = 0
    squared_loss = Fraction()
    cases = 0
    for library in product(range(q), repeat=2):
        for start in range(layout.start_count):
            for a, b in product(range(q), repeat=2):
                transcript = observe(layout, q, library, (start,), (((a,), (b,)),))
                truth = recover(layout, q, transcript)
                # This teacher retains only the first coordinate when available.
                teacher = (truth[0], None)
                # The frozen readout can also miss a value the teacher retained.
                first = transcript[0].values[0]
                decoded = (None if first == 0 else teacher[0], None)
                semantic_errors += teacher != truth
                decoded_errors += decoded != truth
                squared_loss += minimum_distance * (teacher != decoded)
                cases += 1
    eta = Fraction(semantic_errors, cases)
    error = Fraction(decoded_errors, cases)
    loss = squared_loss / cases
    bound = eta + 4 * loss / minimum_distance
    if error > bound:
        raise ValueError('teacher composition inequality failed on the finite fixture')
    return {
        'alphabet': q, 'cases': cases, 'teacher_semantic_error': str(eta),
        'squared_teacher_code_prediction_error': str(loss), 'minimum_code_distance_squared': str(minimum_distance),
        'decoded_semantic_error': str(error), 'bound_before_probability_cap': str(bound),
    }


PARENTS = ((), (), (0, 1), (0, 2))


def operation(i: int, inputs: tuple[int, int], parents: tuple[int, ...], q: int,
              *, approximate: bool) -> int:
    if i < 2:
        return inputs[i]
    left, right = parents
    # Inject a known local failure on a subset of reference parent inputs.
    if approximate and i == 2 and right == q - 1:
        return left
    return (left + right) % q


def composition_fixture(q: int, traces: list[dict] | None = None) -> dict:
    deltas = {
        'observational': (),
        'upstream-single': (0,),
        'intermediate-single': (2,),
        'upstream-joint': (0, 1),
        'upstream-and-intermediate-joint': (0, 2),
    }
    report = {}
    for scenario, intervened in deltas.items():
        counts: Counter[str] = Counter()
        for inputs in product(range(q), repeat=2):
            for values in product(range(q), repeat=len(intervened)):
                fixed = dict(zip(intervened, values, strict=True))
                reference: list[int] = []
                deployed: list[int] = []
                local_outputs: list[int] = []
                error_bounds: list[int] = []
                survived = True
                for i, indices in enumerate(PARENTS):
                    ref_parents = tuple(reference[j] for j in indices)
                    actual_parents = tuple(deployed[j] for j in indices)
                    if i in fixed:
                        exact_value = local = actual = fixed[i]
                    else:
                        exact_value = operation(i, inputs, ref_parents, q, approximate=False)
                        local = operation(i, inputs, ref_parents, q, approximate=True)
                        actual = operation(i, inputs, actual_parents, q, approximate=True)
                    residual = int(exact_value != local)
                    reference.append(exact_value)
                    deployed.append(actual)
                    local_outputs.append(local)
                    # The discrete discrepancy has a per-parent edge bound of one.
                    error_bounds.append(0 if i in fixed else residual + sum(error_bounds[j] for j in indices))
                    if int(exact_value != actual) > error_bounds[-1]:
                        raise ValueError('recursive abstraction bound failed')
                    counts[f'node_{i}_local_residual'] += residual
                    counts[f'node_{i}_realized_error'] += int(exact_value != actual)
                    counts[f'node_{i}_propagated_bound'] += error_bounds[-1]
                    survived = survived and exact_value == actual
                    counts[f'prefix_{i}_success'] += int(survived)
                local_failure = any(operation(i, inputs, tuple(reference[j] for j in PARENTS[i]), q,
                                              approximate=True) != reference[i]
                                    for i in range(4) if i not in fixed)
                if deployed[-1] != reference[-1] and not local_failure:
                    raise ValueError('root error without a reference-parent witness')
                left = fixed.get(0, inputs[0])
                right = fixed.get(1, inputs[1])
                intermediate = fixed.get(2, (left + right) % q)
                routed = (left + intermediate) % q
                counts['routed_recalled_primitive_success'] += int(routed == reference[-1])
                counts['direct_constant_success'] += int(reference[-1] == 0)
                counts['cases'] += 1
                if traces is not None:
                    traces.append({'alphabet': q, 'scenario': scenario, 'inputs': inputs, 'do': fixed,
                                   'reference': reference, 'on_reference_parents': local_outputs,
                                   'deployed': deployed, 'propagated_bounds': error_bounds,
                                   'routed_root': routed, 'direct_root': 0})
        cases = counts.pop('cases')
        report[scenario] = {'cases': cases, 'means': {k: str(Fraction(v, cases)) for k, v in counts.items()}}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path)
    args = parser.parse_args()
    traces = [] if args.traces is not None else None
    result = {'scope': 'exhaustive development fixtures with fixed synthetic teacher and policies',
              'teacher': [teacher_fixture(q) for q in (2, 5)],
              'composition': {q: composition_fixture(q, traces) for q in (2, 5)}}
    if traces is not None:
        encoded = ''.join(json.dumps(row, separators=(',', ':')) + '\n' for row in traces).encode()
        args.traces.write_bytes(gzip.compress(encoded, mtime=0))
    print(json.dumps(result, indent=2) + '\n', end='')


if __name__ == '__main__':
    main()
