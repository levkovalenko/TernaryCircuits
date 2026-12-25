"""One panel per prompt. No interpolation between different approximation methods."""
import math
from xml.sax.saxutils import escape
from audit import ALL, OUT, read
from corpus import load

palette = dict(prism="#64748b",v42="#1d4ed8",v79="#b45309",v83="#00796b")
labels = dict(prism="Prism",v42="V42",v79="V79 eighth",v83="V83")


def fmt(x,d=2):
    return f"{x:.{d}f}".replace(".",",")


def text(x,y,value,size=14,color="#223451",anchor="start",bold=False):
    print(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
          f'text-anchor="{anchor}" font-weight="{600 if bold else 400}">{escape(value)}</text>')


def marker(arm,x,y,correct):
    col=palette[arm]
    print(f'<g transform="translate({x:.2f},{y:.2f})" stroke="{col}" stroke-width="2.2" fill="{col if correct else "white"}">')
    print(dict(prism='<path d="M0 -7L7 0L0 7L-7 0Z"/>',v42='<circle r="5.6"/>',
               v79='<path d="M0 -7L7 5L-7 5Z"/>',v83='<rect x="-5" y="-5" width="10" height="10"/>')[arm])
    print('</g>')


def axis_cap(value):
    factor=10**math.floor(math.log10(max(value,1e-8)))
    return math.ceil(1.16*max(value,1e-8)/factor*2)*factor/2


def plot():
    comp={(r["task"],r["arm"]):r for r in read(OUT/"compare.csv")
          if r["path"]=="fixed" and r["clock"]=="busy"}
    answers={(r["task"],r["arm"]):r for r in read(OUT/"answers.csv")}
    xmax=math.ceil(1.05*max(float(x["maximum"]) for x in comp.values()))
    print('<svg xmlns="http://www.w3.org/2000/svg" width="1032" height="1146" viewBox="0 0 1032 1146">')
    print('<title>Скорость на фиксированной истории и NLL восьми ответов</title>')
    print('<rect width="100%" height="100%" fill="#f3f6fa"/><g font-family="DejaVu Sans, sans-serif">')
    text(28,38,"Скорость генерации и вероятность правильного ответа",24,bold=True)
    text(28,67,"Горизонталь — токены/с занятого CPU. Вертикаль — NLL, нат/токен. Правее и ниже лучше.",16)
    text(28,91,"Масштаб NLL свой у каждой задачи. Полоса показывает минимум и максимум скорости.",15)
    for i,arm in enumerate(ALL):
        marker(arm,34+i*132,122,True)
        text(50+i*132,127,labels[arm],15,palette[arm],bold=True)
    text(548,127,"Заливка — верный свободный ответ с EOG.",15)
    for i,key in enumerate(load()):
        left=20+(i%2)*501
        top=146+(i//2)*246
        ymax=axis_cap(max(float(answers[key,a]["nll"]) for a in ALL))
        prec=max(2,1-int(math.floor(math.log10(ymax))))
        print(f'<rect x="{left}" y="{top}" width="490" height="233" rx="8" fill="white"/>')
        text(left+18,top+27,key,18,bold=True)
        text(left+468,top+27,f'Шагов генерации — {int(answers[key,"v42"]["targets"])-1}',13,"#526580","end")
        x0=left+84
        y0=top+194
        width=377
        height=142
        for frac in [0,.5,1.0]:
            yy=y0-height*frac
            print(f'<path d="M{x0} {yy}h{width}" stroke="#d7e0eb"/>')
            text(x0-10,yy+4,fmt(ymax*frac,prec),12,"#536881","end")
        for tick in range(xmax+1):
            xx=x0+tick*width/xmax
            print(f'<path d="M{xx:.2f} {y0}v-{height}" stroke="#e0e6ef"/>')
            text(xx,y0+22,str(tick),12,"#536881","middle")
        for arm in ALL:
            c=comp[key,arm]
            ans=answers[key,arm]
            nll=float(ans["nll"])
            y=y0-height*nll/ymax
            lo,x,hi=[x0+width*float(c[f])/xmax for f in ("minimum","median","maximum")]
            print(f'<g><title>{labels[arm]} · {fmt(float(c["median"]),3)} ток/с · NLL {fmt(nll,5)}</title>')
            print(f'<path d="M{lo:.2f} {y:.2f}H{hi:.2f}" stroke="{palette[arm]}" stroke-width="2" opacity=".65"/>')
            marker(arm,x,y,int(ans["correct"]))
            print('</g>')
    print('</g></svg>')


if __name__=="__main__":
    plot()
