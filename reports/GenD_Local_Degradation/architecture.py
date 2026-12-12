"""Draw both independent experiments using Python. All coordinates are in diagram units."""
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
from PIL import Image, ImageFilter
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

root = Path(__file__).resolve().parent / 'figures'
root.mkdir(exist_ok=True)
W,H = 1080,461
c=canvas.Canvas(str(root/'design.pdf'),pagesize=(W,H),invariant=True,initialFontName='Times-Roman')
c.setTitle('GenD residual adaptation and learned frame weighting')
ink='#253741'
blue='#32798B'
gold='#B6802C'
coral='#B35B50'
teal='#398A81'
black='#19282D'
roman,italic,bold='Times-Roman','Times-Italic','Times-Bold'
c.setLineCap(1)
c.setLineJoin(1)

def label(x,y,s,sz=20,font=roman,color=black):
    c.setFont(font,sz)
    c.setFillColor(HexColor(color))
    c.drawCentredString(x,H-y-sz*.32,s)
def sub(x,y,name,idx,sz=22):
    label(x-4,y,name,sz,italic)
    label(x+sz*.22,y+sz*.25,str(idx),sz*.69,italic if idx=='i' else roman)
def style(col=ink,width=1.8,fill=None,dash=None):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(width)
    c.setDash(dash or [])
    if fill: c.setFillColor(HexColor(fill))
def rect(x,y,w,h,fc,ec=ink,r=6,lw=1.6,dash=None):
    style(ec,lw,fc,dash)
    c.roundRect(x,H-y-h,w,h,r,stroke=1,fill=1)
def poly(points,fc,ec=ink,lw=1.8):
    style(ec,lw,fc)
    p=c.beginPath()
    p.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]:p.lineTo(x,H-y)
    p.close()
    c.drawPath(p,stroke=1,fill=1)
def dot(x,y,r=3.3,fc=ink,ec=ink,lw=1.4):
    style(ec,lw,fc)
    c.circle(x,H-y,r,stroke=1,fill=1)
def wire(*pts,tip=True,color=ink,width=2,dash=None):
    style(color,width,dash=dash)
    for (x,y),(a,b) in zip(pts,pts[1:]):c.line(x,H-y,a,H-b)
    if tip:
        x,y=pts[-1]
        u,v=pts[-2]
        dx,dy=x-u,y-v
        n=(dx**2+dy**2)**.5
        dx,dy=dx/n,dy/n
        poly([(x,y),(x-9*dx-4*dy,y-9*dy+4*dx),(x-9*dx+4*dy,y-9*dy-4*dx)],color,color,.6)

# Illustrative image only. This is the Grace Hopper sample shipped with Matplotlib.
# Showing the same face four times isolates the transformation visually.
photo=Image.open(Path(mpl.get_data_path())/'sample_data'/'grace_hopper.jpg').convert('RGB')
face=photo.crop((128,86,398,356)).resize((144,144))
stream=BytesIO()
face.save(stream,'JPEG',quality=30,subsampling=2)
jpeg=Image.open(BytesIO(stream.getvalue())).convert('RGB')

blur=face.filter(ImageFilter.GaussianBlur(3.2))
def inputs(y,last):
    for n,(tag,im) in enumerate([("Clean",face),("Blur",blur),last,("Clean",face)]):
        x=4+66*n
        rect(x,y-43,61,86,"#FFFFFF",blue if tag=="Clean" else gold,5,1.5)
        c.drawImage(ImageReader(im),x+3,H-y-14,55,54)
        label(x+30.5,y+28,tag,19)
    wire((264,y),(293,y))
    poly([(295,y-60),(392,y-40),(392,y+40),(295,y+60)],'#A9D9E2')
    label(343,y-13,'GenD',24,bold)
    label(343,y+15,'Frozen',20,italic)
    wire((392,y),(437,y))
    sub(416,y-21,'z','i',24)
def adapter(y,name,units):
    rect(439,y-68,209,136,'#EFF8FA',blue,11,1.85,[6,4])
    label(543,y-46,'Adapter '+name,23,bold,blue)
    wire((439,y),(469,y),tip=False)
    dot(457,y)
    wire((457,y),(457,y-26),(617,y-26),(617,y-19))
    poly([(470,y-21),(495,y-10),(495,y+10),(470,y+21)],'#8ECCD9')
    wire((495,y),(526,y))
    poly([(528,y-10),(553,y-21),(553,y+21),(528,y+10)],'#FFDA7E')
    wire((553,y),(597,y))
    dot(617,y,18,'#FFFFFF')
    label(617,y,'+',28,bold)
    label(543,y+43,str(units)+' units, L2 norm',20)
    wire((635,y),(675,y),tip=False)
def box(x,y,w,h,text,fill,edge):
    rect(x,y-h/2,w,h,fill,edge,7,1.6)
    label(x+w/2,y,text,21,bold,edge)
def heading(x,y,t,color):
    c.setFont(bold,24)
    c.setFillColor(HexColor(color))
    c.drawString(x,H-y-7,t)
heading(4,20,"A    Residual adaptation",blue)
heading(4,227,"B    Frame weighting",teal)
label(891,20,'One degradation, six placements',21,italic)
label(891,227,'Two degradations, twelve placements',21,italic)
style('#C5D6DA',1.6)
c.line(3,H-197,1077,H-197)
inputs(115,('Blur',blur))
adapter(115,'A',128)
wire((675,115),(704,115))
box(706,115,135,57,'Classifier A','#FFF4D8','#896019')
wire((841,115),(901,115))
sub(870,93,'p','i',24)
box(903,115,172,57,'Equal weights','#E1F3EF','#286F66')
inputs(337,('JPEG',jpeg))
adapter(337,'B',64)
dot(675,337)
wire((675,337),(675,291),(704,291))
wire((675,337),(675,386),(704,386))
box(706,291,135,54,'Classifier B','#FFF4D8','#896019')
box(706,386,135,54,'Scorer','#FCE5E0','#9E4B43')
wire((841,291),(873,291),(873,274),(901,274))
wire((873,291),(873,337),(901,337))
wire((873,337),(873,400),(901,400))
dot(873,291);dot(873,337)
sub(869,253,'p','i',23)
wire((841,386),(854,386),(854,445),(989,445),(989,423),color=coral)
sub(917,427,'w','i',23)
box(903,274,172,43,'Equal','#E1F3EF','#286F66')
box(903,337,172,43,'Confidence','#E1F3EF','#286F66')
box(903,400,172,43,'Learned','#FCE5E0','#9E4B43')
c.showPage()
c.save()
if __name__=='__main__':
    # Resolve Times-Roman to embedded outlines for PDF readers without core fonts.
    import shutil, subprocess
    if shutil.which('gs'):
        out=root/'embedded.pdf'
        subprocess.run(['gs','-q','-sDEVICE=pdfwrite','-dBATCH','-dNOPAUSE',
                        '-dEmbedAllFonts=true','-dSubsetFonts=true','-dAutoRotatePages=/None',
                        '-sOutputFile='+str(out),'-c','<</NeverEmbed []>> setdistillerparams',
                        '-f',str(root/'design.pdf')],check=True)
        out.replace(root/'design.pdf')
    import fitz
    doc=fitz.open(root/'design.pdf')
    doc[0].get_pixmap(matrix=fitz.Matrix(3,3)).save(root/'model.png')
