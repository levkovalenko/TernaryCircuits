"""Reuse the verified V28 decoder, preserve raw (signed) octet frequencies."""
from pathlib import Path
src=(Path(__file__).resolve().parents[1]/"v28/scan.cpp").read_text()
a=src.index('    cout<<"name')
b=src.index('    while(cin',a)
src=src[:a]+src[b:]
src=src.replace('vector<Bits> seen(ng*16);','array<uint32_t,6561> hist{};')
a=src.index('                    int id=tag[t]')
b=src.index('                }',a)
src=src[:a]+'                    ++hist[t];\n'+src[b:]
a=src.index('        int full=')
b=src.index('    assert(!fclose',a)
print(src[:a]+'''        assert(fwrite(hist.data(),4,6561,sets)==6561);
        cout<<name<<endl;
    }
'''+src[b:])
