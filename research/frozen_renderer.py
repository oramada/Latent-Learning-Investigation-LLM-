"""Six separately written fact-preserving query families and audited decoding."""

import re

LEAVES=('amber','blue','copper','green')
NAMES=tuple(f's{i:02d}' for i in range(16))
DEVICE=(
    'Read the device. Amber {a}; blue {b}; copper {c}; green {d}. Predict the final reading.',
    'Run one trial with sources set as follows: amber {a}; blue {b}; copper {c}; green {d}. What does the meter show?',
    'At the meter, predict the outcome after {d} is sent through green, {c} through copper, {b} through blue, and {a} through amber.',
    'Use the following settings for a counterfactual run. Green is now {d}, while blue is {b}, amber is {a}, and copper is {c}.',
    'Suppose the copper channel receives {c} and amber receives {a}. Send {d} to green and {b} to blue. Report the result.',
    'The intervention sets the four channels to {a} (amber), {c} (copper), {b} (blue), and {d} (green). Read the output.',
    'Outcome requested. For blue use setting {b}. For green use setting {d}. For copper use setting {c}. For amber use setting {a}.',
    'Give the meter reading if {c} feeds copper, {a} feeds amber, {d} feeds green and {b} feeds blue.',
    'Final output after applying {b} to blue and {a} to amber, with {d} at green and {c} at copper.',
    'Please report the resulting level. Enter {d} on green and {b} on blue. The copper and amber settings are {c} and {a}, respectively.',
)
MAZE=(
    'Start at {a}; go to {b}; avoid {c}. Choose the first move.',
    'The current cell is {a}; the goal cell is {b}; the forbidden cell is {c}. Give the initial move.',
    'To reach {b}, depart from {a}. Keep clear of {c}. Which action comes first?',
    'Keep {c} off the route. From {a}, make your first move toward {b}.',
    'Imagine {c} closed. At {a}, what opening move leads most directly to {b}?',
    'Starting {a}, destination {b}. Routes cannot enter {c}. Report a first move.',
    'A route must end at {b} and avoid {c}. Your current position is {a}. Start the route.',
    'Do not visit {c}. Move from {a} toward the destination {b}. Name move one.',
    'The target is {b}. Begin in {a}, with a detour around {c}. Which move initiates the route?',
    'Give the first action needed. Cell {c} is excluded, the destination is {b}, and the departure cell is {a}.',
)
PORT=(
    'Which source feeds the second input of the first gate?',
    'Name the source on input two of gate one.',
    'At the first gate, identify the channel connected to its second socket.',
    'Diagnose the second connection on gate one. Name its channel.',
    'Which channel supplies the first operation at its second inlet?',
    'Trace inlet two on the first operation back to the source.',
    'For the first stage, report the source attached to input number two.',
    'Identify the source feeding the second port on gate one.',
    'Report the feed entering port two of the original first stage.',
    'One ordered connection is unknown. Return the source feeding the second slot of the first gate.',
)
FAMILIES=('familiar','dev','test-a','test-b','test-c','test-d','test-e','test-f','fresh-a','fresh-b')


def values(domain, query, task):
    if domain=='device':
        return tuple(query['values']) if task=='effect' else ()
    return query['start'],query['goal'],query['avoid'] if task=='avoidance' else 16


def render(domain, query, task, family):
    x=values(domain,query,task)
    if family=='canonical':
        return ' '.join(map(str,x)) if x else '0 1'
    i=FAMILIES.index(family)
    if domain=='device' and task=='structure':
        return PORT[i]
    table=DEVICE if domain=='device' else MAZE
    if domain=='maze':
        x=(*[NAMES[index] for index in x[:2]],NAMES[x[2]] if x[2]<16 else 'none')
    return table[i].format(**dict(zip('abcd',x)))


def audit(domain,text,query,task,family):
    x=values(domain,query,task)
    if family=='canonical':
        if tuple(map(int,text.split()))!=(x or (0,1)):
            raise ValueError('Canonical rendering changed the query')
        return
    i=FAMILIES.index(family)
    if domain=='device' and task=='structure':
        if text!=PORT[i] or (query['ordered_gate'],query['ordered_input'])!=(0,1):
            raise ValueError('Port question changed')
        return
    source=(DEVICE if domain=='device' else MAZE)[i]
    exp=re.escape(source)
    for slot in 'abcd'[:len(x)]:
        exp=exp.replace(re.escape('{'+slot+'}'),f'(?P<{slot}>[0-4])' if domain=='device' else f'(?P<{slot}>s[0-1][0-9]|none)')
    match=re.fullmatch(exp,text)
    if not match:
        raise ValueError(f'Invalid wording {family}')
    f=lambda v: int(v) if domain=='device' else 16 if v=='none' else NAMES.index(v)
    decoded=tuple(f(match.group(k)) for k in 'abcd'[:len(x)])
    if decoded!=x:
        raise ValueError(f'Rendered query changed from {x} to {decoded}')
