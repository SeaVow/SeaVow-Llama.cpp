"""One promoted K plus two lower-bit V layers. The extra V pays for RAT padding."""
from pathlib import Path
import sys
import moe_vem_budget as budget
from moe_vem_budget import ROOT, exp, family, lab, f, read, freeze, PROFILES, verify

OUT = ROOT/'vem-strict'
ORIGINAL = f.audit


def audit(profile,log,slots=512):
    cfg = read(profile)
    if profile.stem=='vem-prev': return ORIGINAL(profile,log,slots)
    layers = cfg['layers'].values()
    if (sum(l['v_type']=='vem' for l in layers)!=9 or sum(l['k_groups'][0]['type']=='rat' for l in layers)!=1):
        raise ValueError(profile)
    payload = slots*6016
    allocated = payload+7168+128
    if allocated>6048*slots+7168 or allocated>cfg['budget']['b_per_token_max']*slots: raise ValueError(profile)
    expected = (f'AP_AUDIT cache=full layers=28 groups=28 slots={slots} payload={payload} allocated={allocated} '
                'encoder=cuda_cd_v2 query_pct=25 gate_pct=0 key_mse_slack_pct=15')
    if not any(s.endswith(expected) for s in log.splitlines()): raise ValueError((profile,expected))
    return expected


def setup():
    verify.setup()
    OUT.mkdir(exist_ok=True)
    lab.LAB = exp.OUT = f.OUT = family.OUT = budget.OUT = OUT
    f.audit = family.audit = f.timing.audit = f.keys.audit = audit
    profiles = {'vem-prev':freeze(OUT/'vem-prev.json',read(PROFILES['vem']))}
    deltas = read(family.V4/'selection.json')['deltas']
    for key in (18,20,26):
        for second in (12,16):
            cfg = read(PROFILES['vem'])
            cfg['layers'][str(key)]['k_groups'][0]['type'] = 'rat'
            for value in (8,second):
                cfg['layers'][str(value)].update(v_type='vem',v_reviewed=True,v_delta_kld=deltas[str(value)])
            cfg['audit'] = dict(b_per_token_predicted=6016,b_eff_predicted=6016/1792)
            name = f'vem-k{key}v8-{second}'
            profiles[name] = freeze(OUT/f'{name}.json',cfg)
    test = freeze(OUT/'tern.json',list(budget.cases()))
    replay = freeze(OUT/'replay.json',read(ROOT/'family2/replay.json'))
    files = [Path(__file__),Path(budget.__file__),Path(verify.__file__),Path(f.__file__),Path(exp.__file__),verify.OUT/'plan.json',
             test,replay,*profiles.values(),*exp.CAL,*exp.HOLD,family.V4/'selection.json']
    freeze(OUT/'plan.json',{str(p):lab.digest(p) for p in files})
    return profiles


if __name__=='__main__':
    profiles = setup()
    for task in sys.argv[1:]:
        lab.LAB = OUT
        if task=='screen':
            budget.select(profiles)
            continue
        chosen = f.chosen(profiles)
        group = dict(ina='ina',**chosen)
        if task=='quality': exp.report(exp.fresh('quality',group,lab.CORPORA,8,3),'quality')
        elif task=='hold': exp.report(exp.fresh('hold',group,exp.HOLD,8,3),'hold')
        elif task=='keys':
            f.retrieve('tern',dict(f16='f16',**group))
            freeze(OUT/'plover.json',read(ROOT/'warp-grid/plover.json'))
            f.retrieve('plover',group)
        elif task=='time': f.timing.show(f.timing.trace(OUT/'paired',chosen))
        else: raise SystemExit(task)
