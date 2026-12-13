"""Offline plots of saved Qwen experiment metrics; no model or GPU is loaded."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LABELS = ('sadness', 'joy', 'love', 'anger', 'fear', 'surprise')
COLORS = ['#276A9B', '#B95639', '#44918B', '#C08B2E', '#594A97', '#846BB0', '#267D5A', '#6D9F80']

def _finish(fig, out, name):
    fig.savefig(Path(out) / f'{name}.png', dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def _style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#27364A','xtick.color':'#27364A','ytick.color':'#27364A','text.color':'#182B40','axes.grid':False,'figure.facecolor':'white'})

def plot_all(runs, output_dir):
    """runs: ordered dicts with keys short, test, best, history, checkpoints."""
    _style(); out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    labels=[r['short'].replace(' ', '\n', 1) for r in runs]; x=np.arange(len(runs))
    fig, ax=plt.subplots(figsize=(12,5.5),layout='constrained')
    for i,(key,label,color) in enumerate([('accuracy','Accuracy','#548FB8'),('macro_f1','Macro-F1','#184C67')]):
        vals=[100*r['test'][key] for r in runs]
        bars=ax.bar(x+(i-.5)*.35,vals,.35,label=label,color=color)
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
    ax.set(xticks=x,xticklabels=labels,ylim=(0,108),ylabel='Test score (%)',title='Qwen2.5-0.5B | Eight text-classification strategies')
    ax.legend(loc='upper center',ncol=2,frameon=False); ax.grid(axis='y',alpha=.18); ax.set_axisbelow(True)
    fig.text(.5,-.04,'Emotion dataset • 2,000 test samples • seed 42 • best validation-selected adapter',ha='center',fontsize=9,color='#536577')
    _finish(fig,out,'01_test_accuracy_macro_f1')
    
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained',sharey=True)
    for ax,indices,title in zip(axs,[range(4),range(4,8)],['Label-space projection','Vocabulary-space projection']):
        for j in indices:
            r=runs[j]; h=r['history']
            ax.plot([v['epoch'] for v in h],[100*v['validation_macro_f1'] for v in h],label=r['short'],color=COLORS[j],ls='--' if j%2 else '-',marker='x' if j%2 else 'o',markersize=4,linewidth=1.8)
        ax.set(title=title,xlabel='Epoch',xticks=range(1,11),ylim=(0,100)); ax.grid(alpha=.18); ax.legend(frameon=False,fontsize=8,loc='center right')
    axs[0].set_ylabel('Validation macro-F1 (%)'); fig.suptitle('End-of-epoch validation performance',fontsize=15,fontweight='bold')
    _finish(fig,out,'02_validation_macro_f1')

    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained',sharey=True)
    for ax,indices,title in zip(axs,[range(4),range(4,8)],['Label-space projection','Vocabulary-space projection']):
        for j in indices:
            r=runs[j]; c=r['checkpoints']; steps=[v['global_batch']/r['batches_per_epoch'] for v in c]
            ax.plot(steps,[100*v['macro_f1'] for v in c],label=r['short'],color=COLORS[j],ls='--' if j%2 else '-',marker='x' if j%2 else 'o',markersize=3,linewidth=1.5)
            b=r['best_checkpoint']; ax.scatter(b['global_batch']/r['batches_per_epoch'],b['macro_f1']*100,s=66,facecolors='none',edgecolors=COLORS[j],linewidths=1.5,zorder=5)
        ax.set(title=title,xlabel='Epoch (fractional)',xticks=range(1,11),ylim=(0,100)); ax.grid(alpha=.18); ax.legend(frameon=False,fontsize=8,loc='center right')
    axs[0].set_ylabel('Validation macro-F1 (%)'); fig.suptitle('Validation at all 20 checkpoints per run',fontsize=15,fontweight='bold')
    fig.text(.5,-.015,'Open circles mark selected best checkpoints; dashed lines denote label inclusion.',ha='center',fontsize=9)
    _finish(fig,out,'03_checkpoint_macro_f1')

    for metric,filename,title in [('train_loss','04_training_loss','Training loss'),('validation_loss','05_validation_loss','Validation loss')]:
        fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for ax,indices,head in zip(axs,[range(4),range(4,8)],['Label-space cross-entropy','Full-vocabulary causal cross-entropy']):
            for j in indices:
                r=runs[j];h=r['history']; ax.plot([v['epoch'] for v in h],[v[metric] for v in h],label=r['short'],color=COLORS[j],ls='--' if j%2 else '-',marker='x' if j%2 else 'o',markersize=4,linewidth=1.8)
            ax.set(title=head,xlabel='Epoch',ylabel='Loss',xticks=range(1,11));ax.set_ylim(bottom=0); ax.grid(alpha=.18); ax.legend(frameon=False,fontsize=8)
        fig.suptitle(title+' by projection type',fontsize=15,fontweight='bold')
        fig.text(.5,-.015,'Independent scales: the two projection types use different loss normalizations.',ha='center',fontsize=9)
        _finish(fig,out,filename)

    # Use normalized colors to compare recall and annotate every cell with its raw count.
    fig,axs=plt.subplots(4,2,figsize=(12,17),layout='constrained')
    for ax,r in zip(axs.flat,runs):
        cm=np.asarray(r['test']['confusion_matrix']); normalized=cm/cm.sum(axis=1,keepdims=True)
        im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues',aspect='equal')
        for i in range(6):
            for j in range(6):
                ax.text(j,i,f'{cm[i,j]}\n{100*normalized[i,j]:.0f}%',ha='center',va='center',fontsize=8,color='white' if normalized[i,j]>.58 else '#18334D')
        ax.set(xticks=range(6),yticks=range(6),xticklabels=LABELS,yticklabels=LABELS,title=f"{r['short']} | F1 {100*r['test']['macro_f1']:.2f}%",xlabel='Predicted label',ylabel='True label')
        ax.tick_params(axis='x',rotation=35,length=0); ax.tick_params(axis='y',length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.5,label='Fraction of true class')
    fig.suptitle('Test confusion matrices | counts and row percentages',fontsize=16,fontweight='bold')
    _finish(fig,out,'06_confusion_matrices_all')

    # Individual matrices for slides/report reuse.
    for r in runs:
        cm=np.asarray(r['test']['confusion_matrix']); normalized=cm/cm.sum(axis=1,keepdims=True)
        fig,ax=plt.subplots(figsize=(6.8,5.8),layout='constrained'); im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues')
        for i in range(6):
            for j in range(6): ax.text(j,i,f'{cm[i,j]}\n{100*normalized[i,j]:.1f}%',ha='center',va='center',fontsize=9,color='white' if normalized[i,j]>.58 else '#18334D')
        ax.set(xticks=range(6),yticks=range(6),xticklabels=LABELS,yticklabels=LABELS,title=f"{r['short']} | Test macro-F1 {100*r['test']['macro_f1']:.2f}%",xlabel='Predicted label',ylabel='True label'); ax.tick_params(axis='x',rotation=30,length=0);ax.tick_params(axis='y',length=0)
        fig.colorbar(im,ax=ax,shrink=.85,label='Fraction of true class');_finish(fig,out,'cm_'+r['short'].split()[0].lower())

    fig,ax=plt.subplots(figsize=(10,5.4),layout='constrained')
    values=np.array([[100*r['test']['per_class'][label]['f1'] for label in LABELS] for r in runs]); im=ax.imshow(values,cmap='Blues',vmin=0,vmax=100,aspect='auto')
    for i in range(8):
        for j in range(6): ax.text(j,i,f'{values[i,j]:.1f}',ha='center',va='center',color='white' if values[i,j]>60 else '#18334D',fontsize=10)
    ax.set(xticks=range(6),xticklabels=LABELS,yticks=range(8),yticklabels=[r['short'] for r in runs],title='Per-class test F1 (%)');ax.tick_params(length=0);fig.colorbar(im,ax=ax,label='F1 (%)');_finish(fig,out,'07_per_class_f1')

    means=np.array([[np.mean([runs[i]['test']['macro_f1']*100 for i in ids]) for ids in [(0,2),(1,3)]],[np.mean([runs[i]['test']['macro_f1']*100 for i in ids]) for ids in [(4,6),(5,7)]]])
    fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained');x2=np.arange(2)
    for j,(label,col) in enumerate([('Excluded','#184C67'),('Included','#D2805B')]):
        bars=ax.bar(x2+(j-.5)*.35,means[:,j],.35,label=label,color=col);ax.bar_label(bars,fmt='%.2f',padding=3)
    ax.set(xticks=x2,xticklabels=['Label space','Vocabulary space'],ylabel='Mean test macro-F1 (%)',ylim=(0,105),title='Effect of label inclusion depends on projection');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);ax.legend(frameon=False,loc='upper center',ncol=2)
    fig.text(.5,-.015,'Mean over direct and instructional configurations, not over random seeds.',ha='center',fontsize=9);_finish(fig,out,'08_label_inclusion_effect')
