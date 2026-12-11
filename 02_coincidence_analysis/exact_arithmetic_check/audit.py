from pathlib import Path
from collections import Counter
from fractions import Fraction as F
import sys,json,hashlib
import os
# root of the original project layout (see README, 'Paths'); set C_DIRECTION_ROOT to run
base=Path(os.environ.get('C_DIRECTION_ROOT', '.'))
sys.path.insert(0,str(base/'wp3'))
import challenger as C
src=base/'论文/创新性复核_20261115/诊断_WP3/out'
counts=Counter();cases=[];mechanism=Counter();hashes={};witness=[]
def realf(x,m,p):
 x=F(x)
 if m=='logistic':return F(p)*x*(1-x)
 if m=='tent':return x/F(p) if x<F(p) else (1-x)/(1-F(p))
 y=3*x;return y-y.numerator//y.denominator
def branch(x,m,p):return int(x>=.5) if m=='logistic' else (int(x>=p) if m=='tent' else int(3*F(x)))
for f in sorted(src.glob('*_n*.jsonl')):
 if f.name.startswith('intervals'):continue
 hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
 m,ps,ns=f.stem.split('_');p=None if ps=='none' else float(ps);n=int(ns[1:])
 for line in f.read_text().splitlines():
  r=json.loads(line);counts['samples']+=1
  if r['value'] is None:continue
  assert r['exact']==(F(r['value'])==F(r['x1']))
  full=all(r['seg_ok']);merged=r['merge_t'] is not None and r['merge_t']<n
  counts['m3_vs_merge_mismatch']+=r['m3_16']!=merged
  for k in [4,8,16]:
   counts[f'prefix{k}_but_not_all8']+=r['k_seg1']>=k and not full
  if r['k_seg1']>=4 and not full:cases.append({'cell':f.stem,'i':r['i'],'k_seg1':r['k_seg1'],'merge_t':r['merge_t']})
  if not full:counts['max_failed_prefix']=max(counts['max_failed_prefix'],r['k_seg1'])
  if r['m3_16'] and not r['exact']:
   counts['nonexact_prediction_success']+=1
   x,v=r['x1'],r['value'];t=r['merge_t'];assert 0<t<n
   for _ in range(t-1):x=float(C.step_binary64(x,m,p));v=float(C.step_binary64(v,m,p))
   assert x!=v and float(C.step_binary64(x,m,p))==float(C.step_binary64(v,m,p))
   d=realf(x,m,p)-realf(v,m,p)
   cross=branch(x,m,p)!=branch(v,m,p)
   key=('cross_branch' if cross else 'same_branch')+('_real_equal' if d==0 else '_real_different');mechanism[key]+=1
   witness.append({'cell':f.stem,'i':r['i'],'merge_t':t,'before_x_hex':x.hex(),'before_v_hex':v.hex(),'parameter_hex':None if p is None else p.hex(),'class':key,'exact_real_image_difference':str(d)})
intervals=[json.loads(l) for l in (src/'intervals_logistic_3.99_n64.jsonl').read_text().splitlines()]
iv=Counter()
for r in intervals:
 iv['rows']+=1;iv['reproduced']+=r['reproduced']
 if r['m2'] and not r['m1']:
  iv['m2_not_m1']+=1;iv['exact_subset']+=r['exact'];iv['outside_le4']+=r['ulp_outside']<=4;iv['outside_le1000']+=r['ulp_outside']<=1000
out=Path(__file__).parent
result={'method':'Read stored diagnostics; independently replay each of 1150 merge prefixes and evaluate ideal one-step formulas with exact rational arithmetic, using exact binary64 parameter values. Not a rerun of recovery or full 12000-sample truth regeneration.','counts':dict(counts),'prefix4_counterexamples':cases,'merge_mechanisms':dict(mechanism),'interval_counts':dict(iv),'diagnostic_input_sha256':hashes,'challenger_sha256':hashlib.sha256((base/'wp3/challenger.py').read_bytes()).hexdigest()}
(out/'复审核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
(out/'合并前精确算术核对.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in witness))
print(json.dumps({k:v for k,v in result.items() if k not in ['diagnostic_input_sha256']},ensure_ascii=False,indent=2))
