from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
import sys

here = Path(__file__).resolve().parent
spec = spec_from_file_location("paired", here.parent / "v25/report.py")
paired = module_from_spec(spec)
spec.loader.exec_module(paired)
paired.report(here, "v19 bool26 bool26 v19".split() * 3, "--collect" in sys.argv)
