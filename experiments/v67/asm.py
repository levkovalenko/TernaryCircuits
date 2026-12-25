"""Static count of stack operands in vector instructions, including prologues."""
import re
import subprocess
import sys
from pathlib import Path
src=subprocess.check_output(['objdump','-dC','--no-show-raw-insn',sys.argv[1]],text=True)
name=None
stats={}
for line in src.splitlines():
    if re.match('^[a-f0-9]+ <',line):
        match=re.search(r'tc17::update(6[67])<([^>]+)>',line)
        name='v'+match.group(1)+' '+match.group(2).replace(', ',',') if match and 'clone' not in line else None
        if name:
            stats[name]=[0,0,0]
    elif name and 'zmm' in line:
        stats[name][0]+=1
        stats[name][1]+=int('vpdpbusd' in line)
        stats[name][2]+=int('(%rsp' in line or '(%rbp' in line)
print('version template zmm_instructions dpbusd stack_candidates')
for k in sorted(stats):
    print(k,*stats[k])
