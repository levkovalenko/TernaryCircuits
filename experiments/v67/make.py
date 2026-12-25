from pathlib import Path
here=Path(__file__).resolve().parent
src=(here.parent/'v66/sweep.cpp').read_text()
a=src.index('    {"v46"')
b=src.index('};',a)
names=[('v46','ref66'),('f4s32','tensor66<4,false,true,32>')]
for width in [2,4,8]:
    for use_asm in [0,1]:
        name=('u' if use_asm else 'c')+str(width)
        names.append((name,f'tensor67<{width},false,{use_asm},32>'))
names.append(('rev4','tensor67<4,true,1,32>'))
print(src[:a]+''.join('    {"'+k+'",'+v+'},\n' for k,v in names)+src[b:])
