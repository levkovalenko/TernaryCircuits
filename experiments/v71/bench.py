from pathlib import Path
import subprocess
import sys
exp=Path(__file__).resolve().parents[1]
src=subprocess.check_output([sys.executable,exp/'v68/bench.py'],text=True)
control,trial={'v71':('v46','v71'),'v72':('v57','v72')}[Path.cwd().name]
assert src.count('pass<2;pass++){')==1 and src.count('"rev4"')==1
if trial=='v71':
    # Export an independent decode fixture without affecting the measured calls.
    anchor='    std::vector<llama_token> ids(16);'
    assert src.count(anchor)==1
    src=src.replace(anchor,'''    {
        std::ofstream state("cache/context.bin",std::ios::binary);
        if(!state.write((char*)states[1].data(),states[1].size())) return 15;
    }
'''+anchor)
print(src.replace('pass<2;pass++){','pass<1;pass++){').replace('"v46","v68"',f'"{control}","{trial}"').replace('"rev4"','"adaptive"'))
