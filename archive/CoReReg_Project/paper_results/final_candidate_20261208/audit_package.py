"""Final integrity/export checks; no training, model selection or new statistics."""
from pathlib import Path
import re,zlib,sys,subprocess,xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image,ImageOps,ImageDraw
from src.common import ROOT,read,save,sha,SEEDS

def main():
    assert read(ROOT/'evaluation_complete.json')['status']=='COMPLETE'
    assert read(ROOT/'analysis_audit.json')['status']=='PASS'
    frozen=read(ROOT/'protocol.json');seal=read(ROOT/'checkpoint_seal.json')
    assert sha(ROOT/'protocol.json')==seal['protocol_sha256']
    for category in ['code','data']:
        for file,digest in frozen[category].items():assert sha(ROOT/file)==digest,(category,file)
    checkpoints=[]
    for file,digest in seal['checkpoints'].items():
        p=Path(file);assert sha(p)==digest,file
        parts=p.relative_to(ROOT).parts
        checkpoints.append(dict(task=parts[1],model=parts[2],seed=int(parts[3][1:]),file=str(p.relative_to(ROOT)),sha256=digest,bytes=p.stat().st_size))
    assert len(checkpoints)==120
    pd.DataFrame(checkpoints).to_csv(ROOT/'CHECKPOINT_INDEX.csv',index=False)
    hist=pd.read_csv(ROOT/'historical_ablation/checkpoint_manifest.csv')
    for r in hist.drop_duplicates('archived').itertuples():assert sha(ROOT/r.archived)==r.sha256
    cells=pd.read_csv(ROOT/'test_per_seed.csv');assert len(cells)==120
    expected={'production':30549,'huang_ly6a':106310,'huang_ly6c1':265061}
    for r in cells.itertuples():
        assert r.n==expected[r.task]
        base=ROOT/f'evaluation/{r.task}/{r.model}/s{r.seed}'
        done=read(base/'complete.json')
        for name in ['predictions.npz','predictions.csv.gz','metrics.json','complexity.json']:assert (base/name).is_file()
        for name in ['metrics.json','complexity.json']:assert sha(base/name)==done['outputs'][name]
    for _,g in cells.groupby(['task','model']):assert sorted(g.seed)==SEEDS
    # Export inspection plus a Python-only preview contact sheet.
    exports=[];images=[]
    for png in sorted((ROOT/'figures').glob('*.png')):
        im=Image.open(png);svg=png.with_suffix('.svg');pdf=png.with_suffix('.pdf');b=pdf.read_bytes()
        text_count=len(ET.parse(svg).findall('.//{http://www.w3.org/2000/svg}text'))
        selectable=0
        for stream in re.findall(rb'stream\r?\n(.*?)\r?\nendstream',b,re.S):
            try:selectable+=len(re.findall(rb'\bTJ\b',zlib.decompress(stream)))
            except zlib.error:pass
        row=dict(name=png.stem,width=im.width,height=im.height,dpi=list(im.info.get('dpi',(0,0))),svg_text_elements=text_count,pdf_true_type=b'/FontFile2' in b,pdf_unicode_map=b'/ToUnicode' in b,pdf_text_show_operators=selectable)
        assert row['width']>=2000 and min(row['dpi'])>=299 and text_count>15 and row['pdf_true_type'] and row['pdf_unicode_map'] and selectable>0,row
        exports.append(row);thumb=im.convert('RGB');thumb.thumbnail((1050,760));tile=Image.new('RGB',(1100,810),'white');tile.paste(thumb,((1100-thumb.width)//2,35));ImageDraw.Draw(tile).text((20,8),png.stem,fill='black');images.append(tile)
    assert len(exports)==8
    sheet=Image.new('RGB',(2200,810*4),'#dddddd')
    for j,im in enumerate(images):sheet.paste(im,((j%2)*1100,(j//2)*810))
    sheet.save(ROOT/'figure_contact_sheet.png',dpi=(150,150))
    save(ROOT/'FIGURE_QA.json',dict(status='EXPORT_CHECKS_PASS_PENDING_VISUAL_REVIEW',backend='Python only',figures=exports,contact_sheet='figure_contact_sheet.png'))
    (ROOT/'requirements.txt').write_text('\n'.join(f'{k}=={v}' for k,v in frozen['environment']['packages'].items())+'\n',encoding='utf-8')
    save(ROOT/'PACKAGE_AUDIT.json',dict(status='INTEGRITY_PASS_PENDING_VISUAL_REVIEW',formal_cells=len(cells),historical_references=len(hist),historical_unique_checkpoints=hist.archived.nunique(),checkpoint_hashes_unchanged=True,training_code_unchanged=True,data_hashes_unchanged=True,formal_test_sample_counts=expected,metric_replay_audit='analysis_audit.json',exports_checked=len(exports)))
    print('PACKAGE INTEGRITY AND EXPORTS PASS; VISUAL REVIEW REMAINS',flush=True)
if __name__=='__main__':main()
