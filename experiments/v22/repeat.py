"""Re-load the fastest new implementation and both controls in reverse order."""
import os
import sys
import hashlib
from pathlib import Path
from measure import HERE,trial
from report import selected


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    model=Path(sys.argv[1]).resolve()
    os.chdir(HERE)
    with model.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()=="929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"
    for mode in selected():
        trial(model,mode,int(os.environ.get("CPU","2")),"repeat-"+mode)
    trial(model,"circuit",int(os.environ.get("CPU","2")))
