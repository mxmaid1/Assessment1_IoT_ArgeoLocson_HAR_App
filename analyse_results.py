"""Produce benchmark comparison and inspect sensor-axis differences, without fitting on private data."""
from har import *

def main():
    out=Path('results'); p=json.loads((out/'public_test_metrics.json').read_text()); q=json.loads((out/'private_external_test_metrics.json').read_text()); d=json.loads((out/'private_diagnostic_metrics.json').read_text())
    rows=[]
    for label,metrics in [('UCI official test',p),('Phyphox independent test',q),('Phyphox trial diagnostic',d)]:
        for model,m in metrics.items(): rows.append({'experiment':label,'model':model,'windows':m['n_windows'],'correct':int(np.trace(m['confusion_matrix'])),'accuracy':m['accuracy'],'macro_f1_present_classes':m['macro_f1_present_classes']})
    pd.DataFrame(rows).to_csv(out/'model_comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(8.6,4.3)); models=list(p); x=np.arange(2); w=.32
    for j,(k,v) in enumerate([('UCI test',p),('Phyphox test',q)]):
        values=[100*v[m]['accuracy'] for m in models]; bars=ax.bar(x+(j-.5)*w,values,w,label=k,color=['#097e83','#d49a43'][j]); ax.bar_label(bars,fmt='%.2f%%',padding=4,fontsize=11)
    ax.set_ylim(0,110); ax.set_ylabel('Accuracy (%)'); ax.set_xticks(x,models); ax.legend(loc='upper right',frameon=False); ax.grid(axis='y',alpha=.15); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig(out/'benchmark_accuracy.png',dpi=180); plt.close(fig)
    X,y,_=load_public('data/public/UCI HAR Dataset','train'); P,z,_,_,_=load_private('data/private'); names=['walking','sitting','laying']; rows=[]
    for source,A,b in [('UCI train',X,y),('Phyphox',P,z)]:
        for label in [1,4,6]:
            med=np.median(A[b==label,:,:3].mean(1),axis=0); rows.append({'source':source,'activity':LABELS[label],**{f'median_mean_{ax}_g':float(v) for ax,v in zip('xyz',med)}})
    frame=pd.DataFrame(rows); frame.to_csv(out/'acceleration_axis_comparison.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(10,3.8),sharey=True)
    for a,name in zip(axs,names):
        data=frame[frame.activity==name]; x=np.arange(3)
        for j,(_,row) in enumerate(data.iterrows()): a.bar(x+(j-.5)*.33,[row[f'median_mean_{i}_g'] for i in 'xyz'],.33,label=row.source,color=['#097e83','#d49a43'][j]); a.set_xticks(x,['x','y','z']); a.axhline(0,color='gray',lw=.7); a.set_title(name.capitalize()); a.set_ylim(-1.2,1.2)
    axs[0].set_ylabel('Median window mean (g)'); axs[-1].legend(fontsize=9,loc='lower right'); fig.suptitle('Acceleration axis differences: public training vs private recordings'); fig.tight_layout(); fig.savefig(out/'axis_comparison.png',dpi=160); plt.close(fig)
    print(frame.to_string(index=False))

if __name__=='__main__': main()
