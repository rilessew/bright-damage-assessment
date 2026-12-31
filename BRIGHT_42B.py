"""Run in Colab with %run /content/BRIGHT_42B.py. No GPU required."""
import json, hashlib, zipfile, re, shutil
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as masks

colors=['#23dbc3','#ffbf43','#ff547b']
names=['Intact','Damaged','Destroyed']
from matplotlib.patches import Rectangle
import rasterio
from rasterio.io import MemoryFile
from contextlib import ExitStack

def sensor(sid,path,root,radar):
    with ExitStack() as ctx:
        if Path(str(path)).is_file():
            src=ctx.enter_context(rasterio.open(path))
        else:
            z=ctx.enter_context(zipfile.ZipFile(root/('post-event.zip' if radar else 'pre-event.zip')))
            files=[n for n in z.namelist() if '__MACOSX' not in n and not Path(n).name.startswith('.') and n.lower().endswith(('.tif','.tiff')) and re.search(re.escape(sid)+r'(?!\d)',Path(n).name.lower())]
            assert len(files)==1,(sid,files)
            mem=ctx.enter_context(MemoryFile(z.read(files[0])))
            src=ctx.enter_context(mem.open())
        x=src.read([1] if radar else [1,2,3]).transpose(1,2,0).astype('float32')
        valid=np.isfinite(x).all(2)&((src.read_masks(1)>0) if radar else (x!=0).any(2))
        assert valid.any()
        lo,hi=np.percentile(x[valid],[2,98])
        x[~valid]=lo
        x=np.clip((x-lo)/max(hi-lo,1e-8),0,1)
        return (x.repeat(3,2) if radar else x), (src.crs,src.transform)

def overlay(rgb,items):
    from matplotlib.colors import to_rgb
    from PIL import ImageFilter
    out=rgb.copy()
    for mask,c in items:
        assert mask.shape==rgb.shape[:2] and c in (1,2,3)
        m=mask.astype(bool)
        if not m.any(): continue
        color=np.array(to_rgb(colors[c-1]))
        out[m]=.68*out[m]+.32*color
        interior=np.asarray(Image.fromarray(m.astype('uint8')).filter(ImageFilter.MinFilter(3)))
        out[m & (interior==0)]=color
    return out

def page(rgb,sar,truth,strong,t2,sid):
    # Most affected reference pixels on a fixed 32-pixel grid, ties favor central affected pixels.
    size=256
    hit=np.zeros(rgb.shape[:2],bool)
    for m,c in truth:
        if c in (2,3): hit |= m.astype(bool)
    assert hit.any()
    y,x=max(((y,x) for y in range(0,769,32) for x in range(0,769,32)),
            key=lambda p:(hit[p[0]:p[0]+size,p[1]:p[1]+size].sum(),
                          hit[p[0]+48:p[0]+208,p[1]+48:p[1]+208].sum()))
    fig,axes=plt.subplots(2,5,figsize=(20,10.8),facecolor='#0b1c2c')
    fig.subplots_adjust(left=.025,right=.975,top=.846,bottom=.13,wspace=.033,hspace=.065)
    title='Libya   /   Flood' if sid.startswith('libya') else 'Morocco   /   Earthquake'
    fig.text(.025,.946,'BRIGHT     /     42B                                         '+sid,color='#85d8d5',fontsize=13,weight='bold')
    fig.text(.025,.89,title,color='white',fontsize=25,weight='bold')
    fig.text(.975,.897,'Full tile above     /     4× detail below',ha='right',color='white',fontsize=15)
    titles=['Pre-event optical','Post-event SAR',f'Reference  ·  {len(truth)}',f'Gen 2 Strong  ·  {len(strong)}',f'Gen 4 T2  ·  {len(t2)}']
    for j,arr in enumerate([rgb,sar]+[overlay(rgb*.66,v) for v in (truth,strong,t2)]):
        a,b=axes[:,j]
        a.imshow(arr)
        a.add_patch(Rectangle((x-.5,y-.5),size,size,fill=False,ec='white',lw=1.35,ls='--'))
        b.imshow(arr[y:y+size,x:x+size],interpolation='nearest')
        a.set_title(titles[j],loc='left',color='white',fontsize=15,pad=9)
        a.axis('off')
        b.axis('off')
    fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,names)],loc='lower left',bbox_to_anchor=(.017,.068),ncol=3,frameon=False,labelcolor='white',fontsize=14)
    fig.text(.975,.089,'Zoom selected by affected reference area. Counts cover the full tile and exclude reference crowds.',ha='right',color='#c2d6e2',fontsize=12)
    fig.text(.025,.049,'Display filter   /   Gen 2 uses class score ≥ 0.50. Gen 4 uses building score ≥ 0.50 and the top radar + geometry class. Scores differ in meaning.',color='white',fontsize=13)
    fig.text(.025,.021,'Visual examples only. The benchmark retains all three Gen 4 class hypotheses per mask. Imagery and annotations from BRIGHT.',color='#a7c1d0',fontsize=12)
    return fig,x,y

def main():
    root=Path('/content/drive/MyDrive/BRIGHT_Challenge')
    if not root.parent.exists():
        from google.colab import drive
        drive.mount('/content/drive')
    g=root/'Generation_4'
    gt=COCO(str(root/'Generation_3/Experiment_39C/20261230_203817/benchmark_ground_truth.json'))
    frame=pd.read_csv(g/'Experiment_41E/20261231_085049/benchmark_manifest.csv').set_index('image_id',verify_integrity=True)
    assert len(gt.imgs)==142 and set(frame.index)==set(gt.imgs)
    assert all(frame.loc[i,'sample_id']==im['sample_id'] for i,im in gt.imgs.items())
    p=g/'Experiment_41G/20261231_103552/T2_all_classes.json'
    raw=p.read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    assert sha=='3194418d9225a0f252f99ff0e93a18887f005d5133160cd018c48353d92c4f15'
    rows=json.loads(raw)
    assert len(rows)==33018
    by=defaultdict(list)
    for j in range(0,len(rows),3):
        trio=rows[j:j+3]
        i=trio[0]['image_id']
        assert i in gt.imgs and [d['category_id'] for d in trio]==[1,2,3]
        assert all(d['image_id']==i and d['segmentation']==trio[0]['segmentation'] for d in trio)
        score=sum(d['score'] for d in trio)
        assert 0<=score<=1.00001
        if score>=.5: by[i].append(max(trio,key=lambda d:d['score']))
    folder=root/'Generation_3/Experiment_39D/20261230_204341'
    target='c135032e90712db945ed3a7bd2dd155eccc99854ef5a12fdf91140db20de3edb'
    old=defaultdict(list)
    for f in folder.rglob('*.json'):
        if 'strong' in f.name.lower() and hashlib.sha256(f.read_bytes()).hexdigest()==target:
            data=json.loads(f.read_bytes())
            break
    else: raise FileNotFoundError(f'No matching Strong predictions in {folder}')
    assert len(data)==6284
    for d in data:
        assert d['image_id'] in gt.imgs and d['category_id'] in (1,2,3)
        if d['score']>=.5: old[d['image_id']].append(d)
    print('Both prediction checksums verified.')
    out=g/'Experiment_42B'/datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    records=[]
    from IPython.display import display
    with PdfPages(out/'BRIGHT-Comparison.pdf') as pdf:
        for sid,n,k in [('morocco-earthquake_00000309',34,45),('libya-flood_00000032',190,117)]:
            print('Rendering',sid,flush=True)
            i,=frame.index[frame.sample_id==sid]
            rgb,grid=sensor(sid,frame.loc[i,'rgb'],root,False)
            sar,other=sensor(sid,frame.loc[i,'sar'],root,True)
            assert grid[0]==other[0] and grid[1].almost_equals(other[1])
            assert rgb.shape==sar.shape==(1024,1024,3)
            truth=[(gt.annToMask(a),a['category_id']) for a in gt.imgToAnns[i] if not a.get('iscrowd',0)]
            def decode(dets):
                return [(masks.decode(d['segmentation']),d['category_id']) for d in dets]
            strong,t2=decode(old[i]),decode(by[i])
            assert (len(truth),len(t2))==(n,k),'42A counts differ'
            fig,x,y=page(rgb,sar,truth,strong,t2,sid)
            file=out/(sid+'.png')
            fig.savefig(file,dpi=200)
            pdf.savefig(fig,dpi=200)
            plt.close(fig)
            with Image.open(file) as preview:
                preview.thumbnail((1500,810))
                display(preview.copy())
            records.append(dict(sample_id=sid,image_id=i,reference=n,gen2=len(strong),gen4=k,zoom_left=x,zoom_top=y,zoom_size=256,gen2_sha256=target,gen4_sha256=sha))
    pd.DataFrame(records).to_csv(out/'selection.csv',index=False)
    print('Saved',shutil.make_archive(str(out),'zip',out))
    print('42B complete. No training, inference or score changes.')
if __name__=='__main__': main()
