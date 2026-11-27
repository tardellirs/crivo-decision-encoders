#!/bin/bash
# Revision 1 audit: contam.py with the substring check, 4 families x 2 benchmarks (+ hits for allmixes)
cd ~/pareto/data
C=~/pareto/paper/exp/common/contam.py; export PYTHONHASHSEED=0; O=~/exp/audit
for T in s1arena btzsc; do
  TG=~/$T/targets.jsonl
  ~/venv/bin/python $C --targets $TG --train $(ls mix*.gz long_v3.jsonl.gz | grep -v minimix) --out $O/${T}_audit_allmixes.json --hits_out $O/${T}_hits_allmixes.jsonl --workers 15 > $O/${T}_allmixes.log 2>&1
  ~/venv/bin/python $C --targets $TG --train mix400_s1.train.jsonl.gz mix400_s2.train.jsonl.gz mix400_s3.train.jsonl.gz mix400_s1.dev.jsonl.gz mix400_s2.dev.jsonl.gz mix400_s3.dev.jsonl.gz --out $O/${T}_audit_v2family.json --hits_out $O/${T}_hits_v2family.jsonl --workers 15 > $O/${T}_v2family.log 2>&1
  ~/venv/bin/python $C --targets $TG --train mix32_s1.train.jsonl.gz mix32_s2.train.jsonl.gz mix32_s1.dev.jsonl.gz long_v3.jsonl.gz --out $O/${T}_audit_32mv1.json --workers 15 > $O/${T}_32mv1.log 2>&1
  ~/venv/bin/python $C --targets $TG --train mix_v1.train.jsonl.gz mix_v2c.train.jsonl.gz mix_v3.train.jsonl.gz mix_v1.dev.jsonl.gz mix_v2c.dev.jsonl.gz mix_v3.dev.jsonl.gz --out $O/${T}_audit_150mv1.json --hits_out $O/${T}_hits_150mv1.jsonl --workers 15 > $O/${T}_150mv1.log 2>&1
done
touch $O/ALLDONE
