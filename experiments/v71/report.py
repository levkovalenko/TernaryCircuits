from pathlib import Path
import sys
root=Path.cwd()
sys.path.insert(0,str(root.parent))
from v68.report import cli
if __name__=='__main__':
    if root.name=='v71':
        cli(root,['v46','v71'],30,1)
    else:
        assert root.name=='v72'
        cli(root,['v57','v72'],28,1)
