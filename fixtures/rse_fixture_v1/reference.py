"""Deterministic RSE reference fixture; Python 3.9+, standard library only."""
import json, sys
from collections import deque, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

def rse(text, cfg, order='tree', budget=None, depth=None):
    if order not in ('tree', 'level', 'canonical'):
        raise ValueError('unknown order')
    vocab = {t: i for i, t in enumerate(cfg['vocab'])}
    bank = cfg['bank']
    source = text.split()
    roots = [cfg['resolver'][t] for t in source if t in cfg['resolver']]
    reserved = {'<R>', '<D>', '<L>', '<I>', '</R>', '<EOS>'}
    if reserved.intersection(source):
        raise ValueError('reserved token in source')
    N = cfg['depth'] if depth is None else depth
    b = cfg['budget'] if budget is None else budget
    if min(N, b) < 0 or len(source) + 1 > cfg['context']:
        raise ValueError('invalid budget, depth or source length')
    b = min(b, cfg['context'] - len(source) - 1)
    initial = b
    queue = deque((w, 1, None) for w in roots)
    records, children, events = {}, defaultdict(list), []
    while queue:
        w, n, parent = queue.popleft()
        if n > N or w in records or w not in bank:
            continue
        item = bank[w]
        block = ['<R>', w, '<D>'] + item['definition'].split() + ['<L>']
        for j, link in enumerate(item['links']):
            block += (['<I>'] if j else []) + [link]
        block += ['</R>']
        if len(block) > b:
            events.append([w, 'skip_budget', len(block), b])
            continue
        records[w] = block
        children[parent].append(w)
        b -= len(block)
        events.append([w, 'accept', len(block), b])
        if n < N:
            queue.extend((u, n + 1, w) for u in item['links'])
    def preorder(parent):
        for w in children[parent]:
            yield w
            yield from preorder(w)
    ids = list(preorder(None)) if order == 'tree' else sorted(records) if order == 'canonical' else list(records)
    tokens = source + [t for w in ids for t in records[w]] + ['<EOS>']
    return {'accepted': list(records), 'order': ids, 'events': events,
            'auxiliary_tokens': initial-b, 'tokens': tokens,
            'token_ids': [vocab[t] for t in tokens]}

def main():
    cfg = json.loads((HERE/'config.json').read_text())
    fixtures = json.loads((HERE/'fixtures.json').read_text())
    from collections import Counter
    for f in fixtures:
        outputs = {}
        for order in ('tree','level','canonical'):
            out = rse(f['text'], cfg, order, f['budget'], f['depth'])
            assert out == f['expected'][order], (f['name'], order, out)
            outputs[order] = out
        assert Counter(outputs['tree']['token_ids']) == Counter(outputs['level']['token_ids']) == Counter(outputs['canonical']['token_ids'])
        print(f"PASS {f['name']}: {outputs['tree']['auxiliary_tokens']} auxiliary, {len(outputs['tree']['tokens'])} total tokens")
    if len(sys.argv)>1:
        print(json.dumps(rse(' '.join(sys.argv[1:]), cfg), indent=2))

if __name__ == '__main__':
    main()
