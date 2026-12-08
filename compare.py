"""Aligned original/GT/model panels from indexed masks. No torch or GPU needed."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import images, read_mask, colorize, overlay, save_image, write_json, validate_schema


def foreground_iou(gt, pred, schema):
    valid = gt != schema['ignore_index']
    scores = []
    for k in range(schema['num_classes']):
        if k == schema['background_index']:
            continue
        actual = (gt == k) & valid
        predicted = (pred == k) & valid
        union = np.count_nonzero(actual | predicted)
        if union:
            scores.append(np.count_nonzero(actual & predicted) / union)
    return float(np.mean(scores)) if scores else 0.0


def rank_samples(entries, gt_root, runs, schema, bimseg_masks=None):
    ranked = []
    for key, path in entries.items():
        with Image.open(path) as image:
            size = image.size
        name = key + '.png'
        gt = read_mask(gt_root/name, size, schema)
        if not np.any((gt != schema['background_index']) & (gt != schema['ignore_index'])):
            continue
        scores = {label: foreground_iou(gt, read_mask(root/'masks'/name, size, schema), schema)
                  for label, root in runs}
        strongest = max(scores, key=scores.get)
        weakest = min(scores, key=scores.get)
        ours = None
        gap = scores[strongest] - scores[weakest]
        if bimseg_masks is not None:
            source = bimseg_masks / (key + '_mask.png')
            if schema['num_classes'] == 2:
                with Image.open(source) as image:
                    mask = np.asarray(image)
                if mask.shape != gt.shape or not np.isin(mask, (0, 255)).all():
                    raise ValueError(f'Expected matching binary BiMSeg mask (0/255): {source}')
                bg = schema['background_index']
                mask = np.where(mask == 255, 1 - bg, bg)
            else:
                mask = read_mask(source, size, schema)
            ours = foreground_iou(gt, mask, schema)
            gap = ours - scores[strongest]
        ranked.append((gap, key, path, strongest, weakest, scores, ours))
    return sorted(ranked, key=lambda row: (-row[0], row[1]))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--runs',required=True,nargs='+',help='Label=/path/to/inference/output')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--gt',type=Path); p.add_argument('--split',type=Path)
    p.add_argument('--view',choices=['color','overlay'],default='color')
    p.add_argument('--alpha',type=float,default=.45)
    p.add_argument('--panel-size',type=int,default=0,help='Optional maximum image side; 0 keeps native size')
    p.add_argument('--columns',type=int,default=4,help=argparse.SUPPRESS)
    p.add_argument('--font',type=Path,help='TTF/OTF with Chinese glyphs if labels use Chinese')
    p.add_argument('--font-size',type=int,default=22)
    p.add_argument('--crop',type=int,nargs=4,metavar=('X','Y','W','H'))
    p.add_argument('--format',choices=['png','jpg'],default='png')
    p.add_argument('--max-images',type=int,default=0)
    p.add_argument('--rank-by-gap',action='store_true',help='Rank the full split by best minus worst foreground mIoU; requires GT and at least two runs')
    p.add_argument('--bimseg-masks',type=Path,help='Read plant-seg-inference masks for ranking BiMSeg against the strongest baseline')
    p.add_argument('--min-gap',type=float,default=0.,help='Minimum foreground mIoU spread, in 0–1 units')
    p.add_argument('--overwrite',action='store_true')
    a=p.parse_args(argv)
    if (a.panel_size!=0 and a.panel_size<64) or a.columns<1 or a.font_size<8 or a.max_images<0 or not 0<=a.alpha<=1: p.error('Invalid layout options')
    if not 0 <= a.min_gap <= 1: p.error('--min-gap must be in [0,1]')
    if a.bimseg_masks and not a.rank_by_gap: p.error('--bimseg-masks requires --rank-by-gap')
    if a.rank_by_gap and (not a.gt or not a.split or (not a.bimseg_masks and len(a.runs)<2)):
        p.error('--rank-by-gap requires --gt, --split and at least two runs')
    if a.crop and (min(a.crop[:2])<0 or min(a.crop[2:])<1): p.error('Invalid crop')
    root,entries=images(a.input,a.split); runs=[]; schema=None; seen=set()
    for item in a.runs:
        if '=' not in item: p.error('Expected Label=directory')
        label,path=item.split('=',1); path=Path(path).resolve()
        if not label.strip() or label.casefold() in seen or any(c in label for c in '/\\:*?"<>|') or any(ord(c)<32 for c in label):
            p.error('Use unique, filename-safe model labels')
        seen.add(label.casefold())
        cfg=validate_schema(json.loads((path/'meta/classes.json').read_text(encoding='utf-8')))
        signature={k:cfg[k] for k in ('num_classes','class_names','palette','background_index','ignore_index')}
        if schema is not None and schema!=signature: raise ValueError('Class IDs/names/palette differ between models')
        schema=signature; runs.append((label,path))
    protocols = []
    for label, path in runs:
        manifest = path/'meta/run.json'
        if manifest.is_file():
            sig=json.loads(manifest.read_text(encoding='utf-8'))['signature']
            effective_size=(sig.get('size') or sig.get('config',{}).get('size',512)) if sig['mode']=='resize' else None
            protocols.append((label,(sig['mode'],effective_size,sig['amp'],sig.get('tile_size') if sig['mode']=='tile' else None,sig.get('overlap') if sig['mode']=='tile' else None)))
        else:
            print(f'Notice: {label} uses external masks; verify its inference scale/precision/postprocessing manually.',flush=True)
    if len({item[1] for item in protocols})>1:
        print('Warning: model inference modes/sizes/precision differ. This is not a controlled same-protocol comparison.',flush=True)
    out=a.output.resolve()
    for protected in [root]+[r[1] for r in runs]+([a.gt.resolve()] if a.gt else []):
        if out==protected or protected in out.parents: raise ValueError('Comparison output must be outside image/GT/run directories')
    if out.exists() and any(out.iterdir()) and not a.overwrite: raise FileExistsError('Use new output or --overwrite')
    # Validate every requested mask before writing panels, never substitute blank predictions.
    chosen=list(entries.items())[:a.max_images or None]
    for key,_ in chosen:
        for _,r in runs:
            if not (r/'masks'/(key+'.png')).is_file(): raise FileNotFoundError(r/'masks'/(key+'.png'))
        if a.gt and not (a.gt/(key+'.png')).is_file(): raise FileNotFoundError(a.gt/(key+'.png'))
    if a.rank_by_gap:
        ranked = rank_samples(entries, a.gt, runs, schema, a.bimseg_masks)
        chosen = [(key, path) for gap,key,path,*_ in ranked if gap > 0 and gap >= a.min_gap][:a.max_images or None]
        out.mkdir(parents=True, exist_ok=True)
        with (out/'ranking.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['sample','gap','best_model','worst_model', *('miou_'+label for label,_ in runs), *(['miou_BiMSeg'] if a.bimseg_masks else [])])
            for gap,key,_,best,worst,scores,ours in ranked:
                writer.writerow([key,gap,best,worst,*(scores[label] for label,_ in runs), *([ours] if a.bimseg_masks else [])])
        (out/'selected.txt').write_text(''.join(key+'\n' for key,_ in chosen),encoding='utf-8')
        print(f'Ranked {len(ranked)} samples; selected {len(chosen)}',flush=True)
    if a.font: font=ImageFont.truetype(str(a.font),a.font_size)
    else:
        try: font=ImageFont.truetype('DejaVuSans.ttf',a.font_size)
        except OSError: font=ImageFont.load_default()
    write_json(out/'comparison.json',dict(input=str(root),runs=[dict(label=l,path=str(r)) for l,r in runs],gt=str(a.gt) if a.gt else None,view=a.view,crop=a.crop,panel_size=a.panel_size,classes=schema))
    for i,(key,path) in enumerate(chosen,1):
        with Image.open(path) as im: original=im.convert('RGB')
        panels=[('Original',original)]
        def render(m): return colorize(m,schema['palette'],schema['ignore_index']) if a.view=='color' else overlay(original,m,schema,a.alpha)
        if a.gt: panels.append(('GT',render(read_mask(a.gt/(key+'.png'),original.size,schema))))
        for label,r in runs: panels.append((label,render(read_mask(r/'masks'/(key+'.png'),original.size,schema))))
        directory=out/key
        for j,(label,im) in enumerate(panels):
            if a.crop:
                x,y,w,h=a.crop
                if x+w>im.width or y+h>im.height: raise ValueError(f'Crop exceeds image: {key}')
                im=im.crop((x,y,x+w,y+h))
            if a.panel_size:
                im.thumbnail((a.panel_size,a.panel_size),Image.Resampling.NEAREST if a.view=='color' and j else Image.Resampling.LANCZOS)
            stem=('original' if j==0 else 'gt' if a.gt and j==1 else 'model_'+label)
            target=directory/(stem+'.'+a.format)
            save_image(target,im,'PNG' if a.format=='png' else 'JPEG',**({'quality':95} if a.format=='jpg' else {}))
        print(f'[{i}/{len(chosen)}] {directory}',flush=True)
    # Standalone class legend, identical to every model and GT.
    legend=Image.new('RGB',(max(400,a.panel_size),len(schema['class_names'])*(a.font_size+16)), 'white'); d=ImageDraw.Draw(legend)
    for i,(name,color) in enumerate(zip(schema['class_names'],schema['palette'])):
        y=i*(a.font_size+16); d.rectangle((8,y+5,30,y+27),fill=tuple(color)); d.text((42,y+3),f'{i}: {name}',font=font,fill='black')
    save_image(out/'legend.png',legend)

if __name__=='__main__': main()
