import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"v29"))
from adder import choose

if __name__=="__main__":
    choose("lut3",__file__)
