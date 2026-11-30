"""Read-only validation gate for the team's historical IDs and nested folds."""
import argparse
from collections import Counter

from ..common import read
from .protocol import load


def check(doc, bundle):
    def keys(mapping):
        if any(not isinstance(k,str) or not k.isdecimal() or str(int(k))!=k for k in mapping):
            raise ValueError('Expected canonical historical decimal ID keys')
        return set(mapping)
    ids={str(r['original_id']) for r in doc['train']}
    valid,excluded=bundle['accepted'],bundle['excluded']
    usable,removed=keys(valid),keys(excluded)
    if (usable & removed or usable | removed != ids or len(usable)!=1988 or len(removed)!=12
            or any(not str(v).strip() for v in excluded.values())):
        raise ValueError('Accepted/excluded lists do not reproduce the original cohort')
    if any(not lv or any(type(v) is not int or not 1<=v<=5 for v in lv) for lv in valid.values()):
        raise ValueError('Missing or invalid per-step historical labels')
    if sum(map(len,valid.values()))!=7791:
        raise ValueError('Historical step count differs')
    folds=bundle['folds']
    if len(folds)!=5 or not bundle.get('sklearn_version'):
        raise ValueError('Historical fold or version missing')
    held=Counter()
    for f in folds:
        test,train,a,b=(set(f[k]) for k in ('test','train','inner_train','inner_validation'))
        if (any(len(set(f[k]))!=len(f[k]) for k in ('test','train','inner_train','inner_validation'))
                or not all((test,train,a,b)) or test & train or test | train!=usable
                or a & b or a | b!=train):
            raise ValueError('Leaking or incomplete historical fold')
        held.update(test)
    if held!=dict.fromkeys(usable,1):
        raise ValueError('Outer held-out IDs must occur exactly once')
    return dict(accepted=1988,excluded=12,steps=7791,folds=5)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest')
    p.add_argument('bundle')
    a=p.parse_args()
    print(check(load(a.manifest),read(a.bundle)))
