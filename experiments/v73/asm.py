"""Static x86 instruction census on isolated decode functions."""
from collections import Counter
import re
import subprocess
text=subprocess.check_output(['objdump','-Cd','--no-show-raw-insn','cache/asm'],text=True)
print('mode vpdpbusd vpermb vpermi2b+vpermt2b vpand* vpternlog*')
for mode,needle in [('control','<void tc17::seven42<1>'),('shared','<void tc17::split73<false>'),('direct','<void tc17::split73<true>')]:
    parts=[s for s in text.split('\n\n') if needle in s.split('\n')[0] and 'clone' not in s.split('\n')[0]]
    assert len(parts)==1
    counts=Counter(re.findall(r'^\s*[0-9a-f]+:\s+(\w+)',parts[0],re.M))
    assert counts['vpdpbusd']==32,counts
    def total(prefix):
        return sum(v for k,v in counts.items() if k.startswith(prefix))
    print(mode,counts['vpdpbusd'],counts['vpermb'],counts['vpermi2b']+counts['vpermt2b'],total('vpand'),total('vpternlog'))
