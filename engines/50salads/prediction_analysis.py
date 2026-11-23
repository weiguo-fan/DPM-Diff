"""Read existing predictions only. Definitions/thresholds are included in output."""
from pathlib import Path
import json
import numpy as np


def segments(labels):
    starts=[0]+[i for i in range(1,len(labels)) if labels[i]!=labels[i-1]]
    return [(labels[a],a,b) for a,b in zip(starts,starts[1:]+[len(labels)])] if labels else []


def analyze(root,epoch):
    rows=[]
    for split in range(1,6):
        cfg=json.loads((root/f'configs/S{split}.json').read_text());data=Path(cfg['root_data_dir'])/cfg['dataset_name']
        train=(data/f'splits/train.split{split}.bundle').read_text().split()
        durations=[b-a for v in train for c,a,b in segments((data/'groundTruth'/v).read_text().split())]
        # Training-only threshold, no test-derived bin tuning.
        short_max=float(np.percentile(durations,25))
        videos=(data/f'splits/test.split{split}.bundle').read_text().split()
        by_video=[]
        for video in videos:
            gt=(data/'groundTruth'/video).read_text().split()
            p=root/'results'/cfg['naming']/f'predictions/epoch-{epoch}/prediction'/video
            pred=p.read_text().splitlines()[1].split();assert len(pred)==len(gt)
            gs,ps=segments(gt),segments(pred);pairs=[];missing=0
            for i,(c,a,b) in enumerate(gs):
                same=[(j,max(0,min(b,d)-max(a,e)),max(b,d)-min(a,e)) for j,(k,e,d) in enumerate(ps) if k==c]
                if not any(inter>0 for j,inter,union in same):missing+=1
                pairs.extend((inter/union,i,j) for j,inter,union in same if inter/union>=.5)
            used_g=set();used_p=set()
            for iou,i,j in sorted(pairs,reverse=True):
                if i not in used_g and j not in used_p:used_g.add(i);used_p.add(j)
            short={i for i,(c,a,b) in enumerate(gs) if b-a<=short_max}
            gb=[a for c,a,b in gs[1:]];pb=[a for c,a,b in ps[1:]];matched_g=set();matched_p=set()
            distances=sorted((abs(a-b),i,j) for i,a in enumerate(gb) for j,b in enumerate(pb) if abs(a-b)<=8)
            for dist,i,j in distances:
                if i not in matched_g and j not in matched_p:matched_g.add(i);matched_p.add(j)
            by_video.append(dict(video=video,gt_segments=len(gs),predicted_segments=len(ps),segment_count_ratio=len(ps)/max(len(gs),1),unmatched_predictions_tiou50=len(ps)-len(used_p),complete_misses_no_same_class_overlap=missing,short_instances=len(short),short_matched_tiou50=len(short&used_g),short_recall_tiou50=len(short&used_g)/max(len(short),1),boundary_matches=len(matched_g),gt_boundaries=len(gb),predicted_boundaries=len(pb)))
        short_n=sum(v['short_instances'] for v in by_video);short_tp=sum(v['short_matched_tiou50'] for v in by_video)
        btp=sum(v['boundary_matches'] for v in by_video);bn=sum(v['predicted_boundaries'] for v in by_video);gn=sum(v['gt_boundaries'] for v in by_video)
        rows.append(dict(split=split,short_max_gt_positions=short_max,short_recall_tiou50=short_tp/max(short_n,1),complete_misses=sum(v['complete_misses_no_same_class_overlap'] for v in by_video),predicted_segments=sum(v['predicted_segments'] for v in by_video),gt_segments=sum(v['gt_segments'] for v in by_video),boundary_precision=btp/max(bn,1),boundary_recall=btp/max(gn,1),videos=by_video))
    return dict(definitions={'short':'GT duration <= training-fold GT-instance duration P25; all classes; half-open intervals','complete_miss':'no positive temporal overlap with any same-class prediction','fragmentation':'segment counts plus unmatched predictions at one-to-one tIoU50; not every unmatched segment is a fragmentation error','boundary_tolerance_gt_positions':8,'matching':'greedy one-to-one, descending IoU / ascending boundary distance'},folds=rows)
