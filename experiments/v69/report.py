from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from v68.report import cli
if __name__=='__main__':
    cli(root,['v57','v69'],28,1)
