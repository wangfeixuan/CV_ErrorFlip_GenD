"""Draw the HDA computation graph using Python. All coordinates are in diagram units."""
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageFilter
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

root = Path(__file__).resolve().parent / 'figures'
root.mkdir(exist_ok=True)
W,H = 1268,464
c=canvas.Canvas(str(root/'horizontal.pdf'),pagesize=(W,H),invariant=True,initialFontName='Times-Roman')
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

# Use only an illustrative face. No evaluation data are loaded here.
source = root/'portrait.png'
if source.exists():
    face=Image.open(source).convert('RGB').resize((256,256),Image.Resampling.LANCZOS)
else:
    import matplotlib as mpl
    photo=Image.open(Path(mpl.get_data_path())/'sample_data'/'grace_hopper.jpg').convert('RGB')
    face=photo.crop((128,86,398,356)).resize((256,256),Image.Resampling.LANCZOS)

# Apply degradations to thumbnail-sized inputs for visibility in the paper.
# These pictures illustrate the operators, not the settings of a scored video.
thumb=face.resize((72,72),Image.Resampling.LANCZOS)
blur=thumb.filter(ImageFilter.GaussianBlur(2.4))
stream=BytesIO()
thumb.save(stream,'JPEG',quality=30,subsampling=2)
jpeg=Image.open(BytesIO(stream.getvalue())).convert('RGB')
resize=thumb.resize((18,18),Image.Resampling.BICUBIC).resize((72,72),Image.Resampling.BICUBIC)
samples=[face,blur,jpeg,resize]
for i,(im,tag) in enumerate(zip(samples,['Clean','Blur','JPEG','Resize'])):
    y=61+114*i
    rect(34,y-53,94,106,'#FFFFFF',blue if tag=='Clean' else gold,6,1.55)
    c.drawImage(ImageReader(im),41,H-y-31,80,80)
    sub(15,y-6,'x',i+1,24)
    label(81,y+42,tag,19)
    wire((129,y),(156,y))

# Retain the original horizontal computation graph with a larger input column.
c.translate(28,50)
H=364
poly([(130,-31),(252,52),(252,312),(130,395)],'#A9D9E2')
label(191,149,'GenD',27,bold)
label(191,181,'ViT-L/14',21)
label(191,212,'Frozen',20,italic)
for i,y in enumerate([82,148,216,282],1):
    wire((253,y),(273,y))
    sub(301,y-21,'z',i)
    for j,col in enumerate(['#77BECF','#D6EEF1','#97C8D8','#77B0C6','#C1E3E8','#72B8CA']):
        rect(276+j*8.3,y-7,7.2,18,col,blue,0,.65)
    wire((326,y),(345,y),tip=False)
wire((345,82),(345,282),tip=False)
dot(345,182)

sub(365,161,'z','i')
# A residual branch operating on each feature, with an identity shortcut.
rect(382,49,332,268,'#EFF8FA',blue,13,1.9,[6,5])
label(548,76,'Residual adapter',25,bold,blue)
wire((345,182),(402,182),tip=False)
dot(402,182)
wire((402,182),(402,116),(593,116),(593,161))
label(499,101,'Identity',18,italic)
wire((402,182),(424,182))
poly([(426,144),(467,166),(467,198),(426,220)],'#8ECCD9')
wire((468,182),(498,182))
poly([(500,166),(541,144),(541,220),(500,198)],'#FFDA7E')
label(446,237,'Down',18)
label(521,237,'Up',18)
wire((541,182),(571,182))
dot(593,182,20,'#FFFFFF')
wire((583,182),(603,182),tip=False,width=2.2)
wire((593,172),(593,192),tip=False,width=2.2)
wire((614,182),(635,182))
rect(637,148,60,68,'#FFFFFF',blue,6)
label(667,170,'L2',20,italic)
label(667,194,'Norm',18)
label(548,273,'GELU + dropout',19)
label(548,300,'Scale by tanh(a)',18,italic)
wire((698,182),(742,182),tip=False)
dot(742,182)
sub(728,162,'h','i')
# Heads and outputs. Class softmax is per frame, weight softmax spans all frames.
for y,head,fc,edge,glyph,idx,kind in [
    (81,'Classification head','#FFF6DE',gold,'p',0,'Class softmax'),
    (283,'Reliability scorer','#FDF0ED',coral,'w',1,'Frame softmax')]:
    rect(754,y-71,281,142,fc,edge,12,1.9,[6,5])
    label(894,y-48,head,23,bold,edge)
    wire((742,182),(742,y),(772,y))
    if not idx:
        rect(774,y-22,89,44,'#FFE09D',gold,5)
        label(818.5,y,'Linear',19)
    else:
        for left,right in [(783,817),(817,851)]:
            for yy in ([y-16,y+16] if left==783 else [y-24,y,y+24]):
                for zz in ([y-24,y,y+24] if left==783 else [y]):
                    wire((left,yy),(right,zz),tip=False,color='#A67A74',width=1.25)
        for x,ys in [(783,[-16,16]),(817,[-24,0,24]),(851,[0])]:
            for dy in ys:dot(x,y+dy,6.5,'#EFAAA0',coral,1.2)
    wire((864,y),(891,y))
    for j in range(4):
        rect(893+j*32,y-18,32,36,'#FFFFFF',edge,0,1.25)
        sub(909+32*j,y,glyph,j+1,22)
    label(893,y+47,kind,19)
    wire((1022,y),(1087,y),(1087,150 if not idx else 214))
# Weighted reduction, then the common screening threshold.
dot(1087,182,30,'#D4ECE7',teal,2)
poly([(1075,167),(1099,167),(1100,175),(1098,175),(1096,170),(1082,170),(1093,181),(1081,194),(1096,194),(1099,188),(1101,188),(1099,197),(1074,197),(1074,195),(1087,182),(1075,169)],ink,ink,.7)


wire((1118,182),(1153,182))
label(1136,161,'P',23,italic)
rect(1155,147,81,70,'#F5F8F9',ink,7)
label(1195,171,'Cutoff',19)
label(1195,196,'0.5',20)
wire((1195,147),(1195,111))
wire((1195,217),(1195,253))
rect(1155,69,81,40,'#FCE6E2',coral,6)
rect(1155,255,81,40,'#E1F2EF',teal,6)
label(1195,89,'Fake',21,bold,coral)
label(1195,275,'Real',21,bold,teal)
c.showPage()
c.save()
if __name__=='__main__':
    # Resolve Times-Roman to embedded outlines for PDF readers without core fonts.
    import shutil, subprocess
    if shutil.which('gs'):
        out=root/'embedded.pdf'
        subprocess.run(['gs','-q','-sDEVICE=pdfwrite','-dBATCH','-dNOPAUSE',
                        '-dAutoFilterColorImages=false','-dColorImageFilter=/FlateEncode','-dEmbedAllFonts=true','-dSubsetFonts=true','-dAutoRotatePages=/None',
                        '-sOutputFile='+str(out),'-c','<</NeverEmbed []>> setdistillerparams',
                        '-f',str(root/'horizontal.pdf')],check=True)
        out.replace(root/'horizontal.pdf')
    import fitz
    doc=fitz.open(root/'horizontal.pdf')
    doc[0].get_pixmap(matrix=fitz.Matrix(3,3)).save(root/'horizontal.png')
