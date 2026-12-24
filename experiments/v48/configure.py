"""Instrument the same V47 dispatch, storing timings in memory until each step ends."""
from pathlib import Path
import subprocess
import sys
tree=Path(sys.argv[1]).resolve()
subprocess.run([sys.executable,Path(__file__).resolve().parents[1]/'v47/configure.py',tree],check=True)
p=tree/'ggml/src/ggml-cpu/apply.hpp'
s=p.read_text()
a=s.index('    auto quant=')
s=s[:a]+'''    static int idx=0;
    static const char *names[401];
    static long long times[401];
    const char *profile=std::getenv("TC_TRACE");
    bool capture=profile && *profile=='c';
    auto begin=std::chrono::steady_clock::now();
'''+s[a:]
a=s.index('        int nt=rows/16;')
s=s[:a]+'''        if(capture){
            static_assert(sizeof(block_q8_0)==34);
            static FILE *trace=fopen("cache/q8.bin","wb");
            GGML_ASSERT(n==1 && trace && x->ne[1]==1 && x->ne[2]==1);
            GGML_ASSERT(fwrite(q,sizeof(*q),4*ng,trace)==size_t(4*ng));
            if(idx==400) fflush(trace);
        }
'''+s[a:]
a=s.index('    static int calls=')
s=s[:a]+'''    if(profile){
        times[idx]=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-begin).count();
        names[idx++]=w->name;
        if(idx==401){
            static FILE *log=fopen("cache/profile.csv","w");
            GGML_ASSERT(log);
            for(int j=0;j<401;j++) fprintf(log,"%s,%s,%lld\\n",profile,names[j],times[j]);
            fflush(log);
            idx=0;
        }
    }
'''+s[a:]
p.write_text(s)
