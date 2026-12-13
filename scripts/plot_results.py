"""Audit and plot the eight saved Qwen runs. Run offline from any directory."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.plots import LABELS, plot_all

EXPERIMENTS = [f'exp{i:02d}_{p}_{d}_{c}' for i,(p,d,c) in enumerate(
    [(p,d,c) for p in ('lab','voc') for d in ('dir','inst') for c in ('excl','incl')],1)]

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write_csv(path, rows):
    if not rows: raise ValueError(f'No rows for {path}')
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10)

def check_metrics(m, supports):
    cm=m['confusion_matrix']; n=len(LABELS)
    assert len(cm)==n and all(len(row)==n for row in cm), 'Invalid matrix size'
    assert all(isinstance(x,int) and x>=0 for row in cm for x in row), 'Invalid matrix counts'
    actual=[sum(row) for row in cm]; pred=[sum(row[j] for row in cm) for j in range(n)]
    assert actual==supports, f'Support mismatch: {actual} vs {supports}'
    acc=sum(cm[i][i] for i in range(n))/sum(actual)
    f1=[]
    for i,name in enumerate(LABELS):
        tp=cm[i][i]; p=tp/pred[i] if pred[i] else 0; r=tp/actual[i] if actual[i] else 0; f=2*tp/(actual[i]+pred[i]) if actual[i]+pred[i] else 0
        saved=m['per_class'][name]
        assert saved['support']==actual[i] and all(close(saved[k],v) for k,v in [('precision',p),('recall',r),('f1',f)]), f'Metric mismatch: {name}'
        f1.append(f)
    assert close(m['accuracy'],acc) and close(m['micro_f1'],acc) and close(m['macro_f1'],sum(f1)/n), 'Aggregate metric mismatch'
    assert math.isfinite(m['loss']), 'Non-finite loss'

def dataset_audit(data):
    groups={}; rows_by_split={}; details={}
    for split in ('train','validation','test'):
        with (data/f'{split}.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
        groups[split]=defaultdict(list); rows_by_split[split]=rows
        for r in rows:
            label=int(r['label']); text=' '.join(r['text'].split())
            assert text and LABELS[label]==r['label_name']
            groups[split][text].append(label)
        details[split]={'samples':len(rows),'supports':[sum(int(r['label'])==i for r in rows) for i in range(6)],'duplicate_rows':sum(len(v)-1 for v in groups[split].values()),'conflicting_duplicate_texts':sum(len(set(v))>1 for v in groups[split].values()),'sha256':hashlib.sha256((data/f'{split}.csv').read_bytes()).hexdigest()}
    overlaps={}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        shared=groups[a].keys()&groups[b].keys();overlaps[f'{a}_{b}']={'shared_texts':len(shared),'conflicting_labels':sum(len(set(groups[a][s]+groups[b][s]))>1 for s in shared)}
    return details,overlaps

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results-dir',type=Path,default=ROOT/'results/qwen');p.add_argument('--data-dir',type=Path,default=ROOT/'data/processed');p.add_argument('--output-dir',type=Path,default=ROOT/'docs/report/qwen_analysis');p.add_argument('--seed',type=int,default=42);args=p.parse_args()
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    dataset,overlaps=dataset_audit(args.data_dir); supports=dataset['test']['supports']; val_supports=dataset['validation']['supports']
    runs=[];summary=[];per_class=[];hist_rows=[];checkpoint_rows=[]
    for name in EXPERIMENTS:
        d=args.results_dir/name/f'seed_{args.seed}'; t=read_json(d/'test_metrics.json');test=t['metrics'];b=read_json(d/'best_model_metrics.json');metadata=read_json(d/'run_metadata.json');config=read_json(d/'experiment_config.json');history=read_json(d/'training_history.json')
        _,projection,paradigm,context=name.split('_'); short=f'{name[:5].capitalize()} {projection.title()} {paradigm.title()} {context.title()}'
        assert t['experiment']==config['experiment']==name and t['seed']==config['seed']==metadata['seed']==args.seed
        assert all(t[k]==config[k]==v for k,v in [('projection',projection),('paradigm',paradigm),('label_context',context)])
        assert t['test_samples']==sum(supports)
        check_metrics(test,supports);check_metrics(b['validation_metrics'],val_supports)
        epochs=config['training']['epochs']; batch_size=config['training']['batch_size']; batches=math.ceil(dataset['train']['samples']/batch_size)
        assert len(history)==epochs and [v['epoch'] for v in history]==list(range(1,epochs+1))
        assert metadata['global_step']==epochs*math.ceil(batches/config['training']['gradient_accumulation_steps'])
        with (d/'training_history.csv').open(encoding='utf-8',newline='') as f: csv_history=list(csv.DictReader(f))
        assert len(csv_history)==len(history) and all(all(close(row[k],v) for k,v in h.items()) for row,h in zip(csv_history,history)), 'CSV/JSON history differs'
        checkpoints=[]
        for f in sorted(d.glob('checkpoints/*/validation_metrics.json')):
            match=re.fullmatch(r'checkpoint-epoch-(\d+)-batch-(\d+)',f.parent.name);assert match
            epoch,batch=map(int,match.groups());m=read_json(f);check_metrics(m,val_supports)
            checkpoints.append({'epoch':epoch,'batch':batch,'global_batch':(epoch-1)*batches+batch,'macro_f1':m['macro_f1'],'accuracy':m['accuracy'],'loss':m['loss'],'name':f.parent.name})
        assert len(checkpoints)==epochs*config['training']['save_checkpoints_per_epoch']
        best_cp=max(checkpoints,key=lambda c:c['macro_f1']); assert best_cp['epoch']==b['best_epoch'] and close(best_cp['macro_f1'],b['best_validation_macro_f1']) and close(best_cp['macro_f1'],metadata['best_validation_macro_f1'])
        for h in history:
            val=read_json(d/f"validation_epoch_{h['epoch']:02d}.json");check_metrics(val,val_supports)
            assert all(close(h['validation_'+k],val[k]) for k in ('loss','accuracy','macro_f1','micro_f1'))
            hist_rows.append({'experiment':name,**h})
        runs.append({'name':name,'short':short,'test':test,'best':b,'history':history,'checkpoints':checkpoints,'best_checkpoint':best_cp,'config':config,'batches_per_epoch':batches})
        macro=test['classification_report']['macro avg']; cm=test['confusion_matrix']; weight=d/'best_adapter/adapter_model.safetensors'
        summary.append({'experiment':name,'seed':args.seed,'projection':projection,'paradigm':paradigm,'label_context':context,'epochs':epochs,'global_step':metadata['global_step'],'checkpoint_count':len(checkpoints),'best_epoch':b['best_epoch'],'best_batch':best_cp['batch'],'best_validation_macro_f1':b['best_validation_macro_f1'],'best_validation_accuracy':b['validation_metrics']['accuracy'],'test_samples':t['test_samples'],'test_correct':sum(cm[i][i] for i in range(6)),'test_accuracy':test['accuracy'],'test_macro_f1':test['macro_f1'],'test_micro_f1':test['micro_f1'],'test_macro_precision':macro['precision'],'test_macro_recall':macro['recall'],'test_loss':test['loss'],'adapter_config_present':(d/'best_adapter/adapter_config.json').is_file(),'adapter_weights_present':weight.is_file()})
        for label,m in test['per_class'].items(): per_class.append({'experiment':name,'label':label,**m})
        for c in checkpoints: checkpoint_rows.append({'experiment':name,**c})
        print(f"{name}: {epochs} epochs, {len(checkpoints)} checkpoints, test F1={test['macro_f1']:.6f} OK")
    # Equal outputs in pairs are expected under the causal-shift implementation; do not infer identical weights from metrics.
    pairs=[]
    for i,j in [(4,5),(6,7)]:
        a,b=runs[i],runs[j]; pairs.append({'pair':[a['name'],b['name']],'test_metrics_equal':a['test']==b['test'],'histories_equal':a['history']==b['history'],'checkpoint_metrics_equal':a['checkpoints']==b['checkpoints'],'best_metrics_equal':a['best']==b['best']})
    write_csv(out/'test_summary.csv',summary);write_csv(out/'per_class_metrics.csv',per_class);write_csv(out/'epoch_history.csv',hist_rows);write_csv(out/'checkpoint_metrics.csv',checkpoint_rows)
    (out/'audit.json').write_text(json.dumps({'runs_verified':len(runs),'total_epochs':sum(len(r['history']) for r in runs),'total_checkpoint_metrics':len(checkpoint_rows),'dataset':dataset,'overlaps':overlaps,'vocabulary_pairs':pairs,'scope':'Saved metrics and dataset only; no inference or model-weight verification.'},indent=2),encoding='utf-8')
    plot_all(runs,out/'figures');print(f'All reports saved to {out}')

if __name__=='__main__': main()
