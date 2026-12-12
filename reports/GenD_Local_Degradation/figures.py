"""Draw the four quantitative figures with Times labels. Captions live in main.tex."""
import json, shutil, subprocess
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor as color
root=Path(__file__).resolve().parent
data=json.loads((root/'plot_data.json').read_text())
out=root/'figures'
out.mkdir(exist_ok=True)
# Light fills come from the encoder, classifier, scorer and decision nodes in Figure 2.
ink='#253741'
gray='#B6C7CE'
light='#D9E3E6'
blue=('#A9D9E2','#32798B')
mint=('#BCE4DB','#30796D')
rose=('#F6C5BE','#A55148')
gold=('#FFE09D','#976618')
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
def block(x,y,width,height,fill,stroke=None,lw=.55):
    c.setFillColor(color(fill))
    c.setDash([])
    c.setLineWidth(lw)
    if stroke: c.setStrokeColor(color(stroke))
    c.rect(x,h-y-height,width,height,stroke=int(stroke is not None),fill=1)

def mark(x,y,palette,diamond=False,r=2.65):
    fill,stroke=palette
    c.saveState()
    c.setDash([])
    c.setLineWidth(.85)
    c.setFillColor(color(fill))
    c.setStrokeColor(color(stroke))
    c.translate(x,h-y)
    if diamond:
        c.rotate(45)
        c.rect(-r*.83,-r*.83,r*1.66,r*1.66,fill=1,stroke=1)
    else:
        c.circle(0,0,r,stroke=1,fill=1)
    c.restoreState()

# Figure 1. Keep the original paired observations and threshold visible.
start('example',135)
Y=lambda p:101-138*p
for v in [0,.25,.5]:
    ln(24,Y(v),250,Y(v),rose[1] if v==.5 else light,.7,[3,2] if v==.5 else [])
    tx(19,Y(v),f'{v:.2f}',8,ink,'r')
for j,(m,a,b) in enumerate(sorted(data['example'],reverse=True)):
    x=43+37.5*j
    ln(x,Y(a),x,Y(b),gray,1.05)
    pal=rose if a>=.5 else blue
    mark(x,Y(a),pal)
    mark(x,Y(b),mint,True)
    block(x-10,Y(a)+(-7.8 if a>=.5 else 8.5)-3.5,20,7,'#FFFFFF')
    block(x-10,Y(b)+5.1,20,7,'#FFFFFF')
    tx(x,Y(a)+(-7.8 if a>=.5 else 8.5),f'{a:.3f}',8.2,pal[1],bold=True)
    tx(x,Y(b)+8.6,f'{b:.3f}',8.2,mint[1])
    tx(x,117,' & '.join(str(i+1) for i,v in enumerate(m) if v=='1'),8.3)
tx(137,130,'Blurred frame pair',8.7)
for x,pal,desc in [(51,blue,'GenD'),(90,mint,'Mask adapter'),(155,rose,'False positive')]:
    mark(x,7,pal,pal==mint)
    tx(x+6,7,desc,8.2,ink,'l')
end()

# Figure 3. Independent, linear colour scales for two metrics with distinct ranges.
def shade(a,b,t):
    assert 0 <= t <= 1
    return '#'+''.join(f'{round((1-t)*int(a[i:i+2],16)+t*int(b[i:i+2],16)):02X}' for i in (1,3,5))

start('paired',113)
conditions=[('blur','Blur'),('jpeg','JPEG'),('resize','Resize')]
for row,(_,name) in enumerate(conditions):
    tx(28,14+23*row,name,8.6,ink,'r')
for panel,(lo,hi,pale,strong) in enumerate([(70,90,'#F1FAF8','#91CFC1'),(0,20,'#FFF7F4','#EFAAA0')]):
    left=33+112*panel
    for col,(method,label) in enumerate([('GenD','GenD'),('Adapter','Adapter')]):
        x=left+53*col
        tx(x+25.5,79,label,8.7)
        for row,(condition,_) in enumerate(conditions):
            v=100*data['paired'][condition][method][panel+1]
            y=3.5+23*row
            block(x,y,51,21,shade(pale,strong,(v-lo)/(hi-lo)))
            tx(x+25.5,y+10.5,f'{v:.2f}',9.35,ink,bold=True)
    # Continuous key, with the end and midpoint values printed below.
    c.saveState()
    clip=c.beginPath()
    clip.rect(left+4,h-95.6,96,5.6)
    c.clipPath(clip,stroke=0,fill=0)
    c.linearGradient(left+4,0,left+100,0,[color(pale),color(strong)])
    c.restoreState()
    for off,t in [(4,lo),(52,(hi+lo)/2),(100,hi)]:
        ln(left+off,95.6,left+off,98.2,ink,.48)
        tx(left+off,104.3,f'{t:g}',7.8)
end()

# Figure 4. Preserve the paired bootstrap endpoints and a common, explicit zero.
pairs=[('seen_blur_jpeg','Blur + JPEG'),('unseen_blur_resize','Blur + resize'),
       ('unseen_jpeg_resize','JPEG + resize')]
start('intervals',109)
for j,metric in enumerate(['mean_mask_accuracy','strict_worst_position_accuracy']):
    pal=[blue,mint][j]
    X=lambda value:53+103*j+(value+5.3)*92/16.9
    for t in [-5,0,5,10]:
        x=X(t)
        ln(x,2,x,81,'#6C8088' if t==0 else light,.72 if t==0 else .45,[2,1.8] if t==0 else [])
        tx(x,88,t,7.8)
    for i,(key,desc) in enumerate(pairs):
        y=17+27*i
        if not j: tx(48,y,desc,8.1,ink,'r')
        v,l,u=[100*n for n in data['mixed'][key][metric]]
        assert l<=v<=u
        ln(X(l),y,X(u),y,pal[0],3.1)
        ln(X(l),y,X(u),y,pal[1],.78)
        for edge in [l,u]: ln(X(edge),y-3.4,X(edge),y+3.4,pal[1],.95)
        mark(X(v),y,pal,diamond=bool(j),r=3.25)
        block(X(v)-10,y-13.1,20,7,'#FFFFFF')
        tx(X(v),y-9.6,f'{v:+.2f}',8.25,ink,bold=True)
tx(150,102,'Difference (percentage points)',8.5)
end()

# Figure 5. Place each pair of methods next to one another on a zero baseline.
start('errors',112)
for j,(limit,step) in enumerate([(6,2),(30,10)]):
    left=15+j*128
    Y=lambda v:69-61*v/limit
    for t in range(0,limit+1,step):
        ln(left,Y(t),left+108,Y(t),gray if t==0 else light,.65 if t==0 else .5)
        tx(left-4,Y(t),t,7.75,ink,'r')
    for i,(key,desc) in enumerate(pairs):
        rec=data['mixed'][key]
        x=left+18+36*i
        top,bottom=desc.split(' + ')
        tx(x,76,top+' +',7.7)
        tx(x,84.6,bottom,7.7)
        for method,dx,pal in [('uniform',-7.4,gold),('learned',7.4,rose if j else mint)]:
            v=100*(rec[method][4] if j else 1-rec[method][3])
            assert 0<=v<=limit
            block(x+dx-6.2,Y(v),12.4,69-Y(v),*pal)
            block(x+dx-6.8,Y(v)-8.9,13.6,6.5,'#FFFFFF')
            tx(x+dx,Y(v)-5.6,f'{v:.1f}',7.25,ink)
for x,pal,s in [(8,gold,'Equal weights'),(74,mint,'Learned (misses)'),(151,rose,'Learned (false alarms)')]:
    block(x,98,9,6,*pal)
    tx(x+12,101,s,8.15,ink,'l')
end()
