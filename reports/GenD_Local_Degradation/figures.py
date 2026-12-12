"""Draw the four quantitative figures with Times labels. Captions live in main.tex."""
import json, shutil, subprocess
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as color
root=Path(__file__).resolve().parent
data=json.loads((root/'plot_data.json').read_text())
out=root/'figures'
out.mkdir(exist_ok=True)
ink='#233D51'
teal='#137D75'
red='#B14635'
gray='#B6C7CE'
light='#DAE4E7'
w=252
def start(name,height):
    global c,h,filename
    h=height
    filename=out/(name+'.pdf')
    c=Canvas(str(filename),pagesize=(w,h),invariant=True,initialFontName='Times-Roman')
    c.setTitle(name)
def end():
    c.showPage()
    c.save()
    if shutil.which('gs'):
        tmp=filename.with_suffix('.tmp')
        subprocess.run(['gs','-q','-sDEVICE=pdfwrite','-dBATCH','-dNOPAUSE',
             '-dEmbedAllFonts=true','-dSubsetFonts=true','-dAutoRotatePages=/None',
             '-sOutputFile='+str(tmp),'-c','<</NeverEmbed []>> setdistillerparams',
             '-f',str(filename)],check=True)
        tmp.replace(filename)
def tx(x,y,s,size=8,col=ink,align='c',bold=False):
    c.setFont('Times-Bold' if bold else 'Times-Roman',size)
    c.setFillColor(color(col))
    {'c':c.drawCentredString,'l':c.drawString,'r':c.drawRightString}[align](x,h-y-size*.32,str(s))
def ln(x,y,a,b,col=light,lw=.5,dash=None):
    c.setDash(dash or [])
    c.setStrokeColor(color(col))
    c.setLineWidth(lw)
    c.line(x,h-y,a,h-b)
def mark(x,y,col,d=False,r=2.35):
    c.setFillColor(color(col))
    if d:
        c.saveState()
        c.translate(x,h-y)
        c.rotate(45)
        c.rect(-r*.83,-r*.83,r*1.66,r*1.66,fill=1,stroke=0)
        c.restoreState()
    else: c.circle(x,h-y,r,stroke=0,fill=1)
start('example',135)
Y=lambda p:102-140*p
for v in [0,.25,.5]:
    ln(24,Y(v),250,Y(v),red if v==.5 else light,.7,[3,2] if v==.5 else [])
    tx(19,Y(v),f'{v:.2f}',8,ink,'r')
for j,(m,a,b) in enumerate(sorted(data['example'],reverse=True)):
    x=43+37.5*j
    ln(x,Y(a),x,Y(b),gray,1.4)
    mark(x,Y(a),red if a>=.5 else ink)
    mark(x,Y(b),teal,True)
    tx(x,Y(a)+(-7 if a>=.5 else 8),f'{a:.3f}',8.2,red if a>=.5 else ink,bold=True)
    tx(x,Y(b)+8,f'{b:.3f}',8.2,teal)
    tx(x,117,' & '.join(str(i+1) for i,v in enumerate(m) if v=='1'),8.3)
tx(137,130,'Blurred frame pair',8.7)
mark(51,7,ink)
tx(57,7,'GenD',8.2,ink,'l')
mark(90,7,teal,True)
tx(96,7,'Mask adapter',8.2,ink,'l')
mark(155,7,red)
tx(161,7,'False positive',8.2,ink,'l')
end()

def scale(x0,x1,low,high,ticks,y0=5,y1=85):
    pos=lambda t:x0+(x1-x0)*(t-low)/(high-low)
    for t in ticks:
        x=pos(t)
        ln(x,y0,x,y1,gray if t==0 else light,.8 if t==0 else .48)
        tx(x,y1+7,t,7.8)
    return pos

start('paired',113)
for j,(L,R,items) in enumerate([(32,138,[75,80,85,90]),(150,250,[0,5,10,15,20])]):
    X=scale(L,R,*[(69,95),(-2,24)][j],items,y0=4,y1=81)
    for i,(k,rec) in enumerate(data['paired'].items()):
        y=16+26*i
        if not j:tx(26,y,['Blur','JPEG','Resize'][i],8.3,ink,'r')
        a,b=[rec[n][j+1]*100 for n in ('GenD','Adapter')]
        ln(X(a),y,X(b),y,gray,1.65)
        for v,col,d in [(a,ink,False),(b,teal,True)]:
            mark(X(v),y,col,d)
            left=v==min(a,b)
            tx(X(v)+(-4 if left else 4),y,f'{v:.1f}',7.85,col,'r' if left else 'l')
mark(73,105,ink)
tx(79,105,'GenD',8.5,ink,'l')
mark(131,105,teal,True)
tx(137,105,'Mask adapter',8.5,ink,'l')
end()

pairs=['Blur + JPEG','Blur + resize','JPEG + resize']
start('intervals',109)
for j,metric in enumerate(['mean_mask_accuracy','strict_worst_position_accuracy']):
    X=scale(52+j*104,144+j*104,-5.3,11.6,[-5,0,5,10],y0=3,y1=81)
    col=[ink,teal][j]
    for i,row in enumerate(data['mixed'].values()):
        y=18+27*i
        if not j:tx(48,y,pairs[i],8.1,ink,'r')
        v,l,u=[100*n for n in row[metric]]
        ln(X(l),y,X(u),y,col,1)
        for e in [l,u]:ln(X(e),y-3,X(e),y+3,col,.85)
        mark(X(v),y,col,d=bool(j))
        tx(X(v)+1,y-8,f'{v:+.2f}',8.1,col,bold=True)
tx(150,102,'Difference (percentage points)',8.5)
end()

start('errors',112)
for j in [0,1]:
    hi=[7.2,31][j]
    X=scale(53+j*104,145+j*104,0,hi,[[0,2,4,6],[0,10,20,30]][j],y0=2,y1=81)
    for i,row in enumerate(data['mixed'].values()):
        y=15+26*i
        if not j:tx(48,y,pairs[i],8.1,ink,'r')
        for method,dy,col in [('uniform',-4.5,ink),('learned',4.5,teal)]:
            v=100*(row[method][4] if j else 1-row[method][3])
            ln(X(0),y+dy,X(v),y+dy,col,6.5)
            tx(X(v)+2,y+dy,f'{v:.1f}',7.8,col,'l')
for x,col,s in [(60,ink,'Equal weights'),(139,teal,'Learned weights')]:
    ln(x,104,x+10,104,col,5)
    tx(x+14,104,s,8.5,ink,'l')
end()
