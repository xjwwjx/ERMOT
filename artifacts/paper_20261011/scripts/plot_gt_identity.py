"""Render GT diagnostics from the full report; never infer rankings from drift."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'lab_stage/plot_dependencies'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                     'font.size':8,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,
                     'axes.linewidth':0.7,'pdf.fonttype':42})
MODELS = [
    ('temprmot','TempRMOT (official V2)','#287D3C','-.','D'),
    ('ermot','ERMOT','#1F4E79','-','o'),
    ('qimsa','ERMOT + QIM self-attn','#C00000','--','s'),
    ('ablA','ERMOT − OMS','#7F7F7F',':','^'),
]
SEQS = ['0005','0011','0013','0019']
DTS = [1,2,4,8,16]


def figure(summary, name, ylabel, value, chance=False, zoom=False):
    fig, axes = plt.subplots(2,2,sharex=True,sharey=not zoom,figsize=(6.6,5.4))
    handles = []
    for ax,seq in zip(axes.ravel(),SEQS):
        data = summary[seq]
        for model,label,color,linestyle,marker in MODELS:
            ys = np.array([value(data,model,str(dt)) for dt in DTS], dtype=float)
            line, = ax.plot(DTS,ys,label=label,color=color,ls=linestyle,marker=marker,
                           lw=1.6 if model=='ermot' else 1.1,ms=3.8,
                           markerfacecolor='white',markeredgewidth=0.9)
            if seq == SEQS[0]:
                handles.append(line)
        if chance:
            line, = ax.plot(DTS,[data['retrieval'][str(dt)]['chance_accuracy'] for dt in DTS],
                           color='black',ls=(0,(1,3)),lw=0.9,label='Random-choice reference')
            if seq == SEQS[0]:
                handles.append(line)
            ns = [data['retrieval'][str(dt)]['anchors'] for dt in DTS]
            ax.text(0.03,0.03,'n = ' + '/'.join(str(n) for n in ns),transform=ax.transAxes,fontsize=6.3)
        ax.set_title(seq)
        ax.set_xscale('log',base=2)
        ax.set_xticks(DTS, labels=[str(dt) for dt in DTS])
        ax.minorticks_off()
        if zoom:
            values = np.array([value(data,m,str(dt)) for m,*_ in MODELS for dt in DTS],dtype=float)
            # Same 30 percentage-point span in every panel; only the offset changes.
            lower = np.floor((np.nanmin(values) - 0.02) / 0.05) * 0.05
            upper = lower + 0.30
            assert lower <= np.nanmin(values) and upper >= np.nanmax(values)
            ax.set_ylim(lower,upper)
            ax.set_yticks(np.linspace(lower,upper,7))
        else:
            ax.set_ylim(0,1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=0.22,lw=0.5)
        for edge in ['top','right']:
            ax.spines[edge].set_visible(False)
    for ax in axes[:,0]:
        ax.set_ylabel(ylabel)
    for ax in axes[1,:]:
        ax.set_xlabel(r'Frame gap $\Delta t$')
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(0.52,1),ncol=2,frameon=False)
    if zoom:
        fig.text(0.52,0.915,'Panel-specific y limits; each panel spans 30 percentage points',
                 ha='center',fontsize=6.5,color='0.35')
    fig.tight_layout(rect=[0,0,1,0.89 if chance else 0.91],h_pad=1.2,w_pad=1.)
    folder = ROOT / 'figures'
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / (name + '.pdf'))
    fig.savefig(ROOT / (name + '.png'),dpi=300)
    plt.close(fig)
    print(name)


def main():
    path = ROOT / 'reports/full_v2.json'
    report = json.loads(path.read_text(encoding='utf-8-sig'))
    assert report['complete'], 'Refuse to plot a partial report'
    summary = report['summary']
    import shutil
    for path in [ROOT / 'gt_tracking_success.png', ROOT / 'figures/gt_tracking_success.pdf']:
        backup = path.with_name(path.stem + '_fullscale' + path.suffix)
        if path.exists() and not backup.exists():
            shutil.copyfile(path,backup)
    figure(summary,'gt_tracking_success','Correct endpoint tracking (%)',
           lambda d,m,dt:d['models'][m]['0.5']['pairs'][dt]['success_rate'],zoom=True)
    if '--tracking-only' in sys.argv:
        return
    figure(summary,'gt_identity_retrieval','State identity retrieval accuracy (%)',
           lambda d,m,dt:d['retrieval'][dt]['models'][m]['accuracy'],chance=True)
    figure(summary,'gt_conditional_id_retention','ID retention given both boxes correct (%)',
           lambda d,m,dt:d['models'][m]['0.5']['pairs'][dt]['conditional_id_retention'])
    rows = []
    for seq in SEQS + ['all']:
        for model,*_ in MODELS:
            for dt in DTS:
                data = summary[seq]
                metric = data['models'][model]['0.5']['pairs'][str(dt)]
                retrieval = data['retrieval'][str(dt)]
                rows.append({'sequence':seq,'model':model,'dt':dt,**metric,
                             'retrieval_accuracy':retrieval['models'][model]['accuracy'],
                             'retrieval_n':retrieval['anchors'],
                             'retrieval_support_fraction':retrieval['common_support_fraction'],
                             'state_join_coverage':data['join'][model]['coverage']})
    with (ROOT / 'reports/gt_identity_comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for seq in SEQS + ['all']:
        d = summary[seq]
        print(seq,'expressions=',d['expressions'])
        for model,*_ in MODELS:
            print(model,'success=',[round(d['models'][model]['0.5']['pairs'][str(dt)]['success_rate']*100,2) for dt in DTS],
                  'retrieval=',[round(d['retrieval'][str(dt)]['models'][model]['accuracy']*100,2) if d['retrieval'][str(dt)]['models'][model]['accuracy'] is not None else None for dt in DTS])


if __name__ == '__main__':
    main()
