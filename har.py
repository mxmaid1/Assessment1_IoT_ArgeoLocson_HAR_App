"""Human activity recognition: independent public evaluation and private diagnostics."""
import argparse, json, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import joblib
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS={1:'walking',2:'walking_upstairs',3:'walking_downstairs',4:'sitting',5:'standing',6:'laying'}
WINDOW=128; STEP=64; HZ=50; SEED=42

def sensor(z,name):
    d=pd.read_csv(z.open(name)); a=d.to_numpy(dtype=float)
    if a.ndim!=2 or a.shape[1]!=4: raise ValueError(f'{name}: expected time and 3 axes')
    before=len(a); a=a[np.isfinite(a).all(axis=1)]; a=a[np.argsort(a[:,0],kind='stable')]; a=a[np.r_[True,np.diff(a[:,0])>0]] if len(a) else a
    if len(a)<10: raise ValueError(f'{name}: too few valid samples')
    t=a[:,0]; fs=1/np.median(np.diff(t)); v=a[:,1:]
    if fs<45: raise ValueError(f'{name}: insufficient sampling rate {fs:.2f} Hz')
    if np.max(np.diff(t))>.10: raise ValueError(f'{name}: sampling gap > 0.1 seconds')
    if fs>50: v=sosfiltfilt(butter(4,20,fs=fs,output='sos'),v,axis=0)
    return t,v,{'raw_rows':before,'valid_rows':len(a),'hz':float(fs),'duration_s':float(t[-1]-t[0])}

def private_record(path):
    path=Path(path); match=re.fullmatch(r'(walking_upstairs|walking_downstairs|walking|sitting|standing|laying)_([a-z0-9]+)_([0-9]+)',path.stem.lower())
    if not match: raise ValueError(f'Unrecognized recording filename: {path.name}')
    activity,person,trial=match.groups(); label=next(k for k,v in LABELS.items() if v==activity)
    with zipfile.ZipFile(path) as z:
        at,av,ai=sensor(z,'Accelerometer.csv'); gt,gv,gi=sensor(z,'Gyroscope.csv')
    start=max(at[0],gt[0]); stop=min(at[-1],gt[-1]); grid=start+np.arange(max(0,int(np.floor((stop-start)*HZ))+1))/HZ
    acc=np.column_stack([np.interp(grid,at,av[:,i]) for i in range(3)])/9.80665
    gyro=np.column_stack([np.interp(grid,gt,gv[:,i]) for i in range(3)])
    arr=np.column_stack([acc,gyro]); windows=np.stack([arr[i:i+WINDOW] for i in range(0,len(arr)-WINDOW+1,STEP)]) if len(arr)>=WINDOW else np.empty((0,WINDOW,6))
    if not len(windows): raise ValueError('Recording too short')
    info={'recording':path.stem,'activity':activity,'person':person,'trial':int(trial),'acc_rows':ai['raw_rows'],'gyro_rows':gi['raw_rows'],'acc_valid':ai['valid_rows'],'gyro_valid':gi['valid_rows'],'acc_hz':ai['hz'],'gyro_hz':gi['hz'],'duration_s':float(stop-start),'windows':len(windows)}
    return windows.astype(np.float32),label,info,arr,grid-grid[0]

def load_private(root):
    X=[]; y=[]; groups=[]; trials=[]; info=[]
    for p in sorted(Path(root).glob('*.zip')):
        w,l,i,_,_=private_record(p); X.append(w); y.extend([l]*len(w)); groups.extend([i['recording']]*len(w)); trials.extend([i['trial']]*len(w)); info.append(i)
    if not X: raise FileNotFoundError('No private ZIPs found')
    return np.concatenate(X),np.array(y),np.array(groups),np.array(trials),pd.DataFrame(info)

def load_public(root,split):
    folder=Path(root)/split; signals=folder/'Inertial Signals'
    arrays=[np.loadtxt(signals/f'{kind}_{axis}_{split}.txt',dtype=np.float32,ndmin=2) for kind in ('total_acc','body_gyro') for axis in 'xyz']
    X=np.stack(arrays,axis=-1); y=np.loadtxt(folder/f'y_{split}.txt',dtype=int,ndmin=1); groups=np.loadtxt(folder/f'subject_{split}.txt',dtype=int,ndmin=1)
    if X.shape!=(len(y),128,6) or len(groups)!=len(y) or not np.isfinite(X).all() or not set(y)<=set(LABELS): raise ValueError('Invalid UCI arrays or labels')
    return X,y,groups

def features(X):
    a=np.concatenate([X,np.linalg.norm(X[:,:,:3],axis=2,keepdims=True),np.linalg.norm(X[:,:,3:],axis=2,keepdims=True)],axis=2)
    diff=np.diff(a,axis=1); spec=np.abs(np.fft.rfft(a-a.mean(1,keepdims=True),axis=1))**2
    return np.concatenate([a.mean(1),a.std(1),a.min(1),a.max(1),np.sqrt(np.mean(a*a,1)),np.mean(np.abs(diff),1),spec[:,1:,:].sum(1)/WINDOW**2],axis=1)

class CNN(nn.Module):
    def __init__(self,n):
        super().__init__(); self.net=nn.Sequential(nn.Conv1d(6,32,7,padding=3),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(32,64,5,padding=2),nn.ReLU(),nn.MaxPool1d(2),nn.Flatten(),nn.Linear(64*32,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,n))
    def forward(self,x): return self.net(x.transpose(1,2))

def fit_models(X,y,epochs=12):
    torch.manual_seed(SEED); torch.set_num_threads(2); classes=np.unique(y)
    rf=RandomForestClassifier(n_estimators=120,random_state=SEED,n_jobs=2,class_weight='balanced'); rf.fit(features(X),y)
    mean=X.mean((0,1)); std=np.maximum(X.std((0,1)),1e-6); net=CNN(len(classes)); opt=torch.optim.Adam(net.parameters(),lr=.001); loss=nn.CrossEntropyLoss()
    tx=torch.tensor((X-mean)/std,dtype=torch.float32); ty=torch.tensor(np.searchsorted(classes,y),dtype=torch.long)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(tx,ty),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(SEED)); net.train()
    for _ in range(epochs):
        for a,b in loader: opt.zero_grad(); v=loss(net(a),b); v.backward(); opt.step()
    return rf,net,mean,std,classes

def predict(models,X):
    rf,net,mean,std,classes=models; net.eval()
    with torch.no_grad(): p=np.concatenate([net(torch.tensor((a-mean)/std,dtype=torch.float32)).argmax(1).numpy() for a in np.array_split(X,max(1,int(np.ceil(len(X)/256))))])
    return {'Random Forest':rf.predict(features(X)),'1D CNN':classes[p]}

def evaluate(y,pred,out,tag,labels):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); result={}
    for model,p in pred.items():
        labels_all=sorted(set(labels)|set(p)); cm=confusion_matrix(y,p,labels=labels_all); names=[LABELS[k].replace('_',' ') for k in labels_all]; result[model]={'accuracy':accuracy_score(y,p),'macro_f1_present_classes':f1_score(y,p,labels=sorted(set(y)),average='macro',zero_division=0),'n_windows':len(y),'report':classification_report(y,p,labels=labels_all,target_names=names,output_dict=True,zero_division=0),'confusion_matrix':cm.tolist(),'labels':names}
        fig,ax=plt.subplots(figsize=(7,5)); im=ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(len(names)),names,rotation=30,ha='right'); ax.set_yticks(range(len(names)),names); ax.set(xlabel='Predicted',ylabel='Actual',title=f'{tag.replace("_"," ")} | {model}'); fig.colorbar(im,ax=ax)
        for i in range(len(cm)):
            for j in range(len(cm)): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        fig.tight_layout(); fig.savefig(out/f'{tag}_{model.replace(" ","_")}_cm.png',dpi=150); plt.close(fig)
    (out/f'{tag}_metrics.json').write_text(json.dumps(result,indent=2)); return result

def diagnostics(private,out,epochs):
    X,y,g,t,info=load_private(private); out=Path(out); out.mkdir(parents=True,exist_ok=True); info.to_csv(out/'private_inventory.csv',index=False)
    np.savez_compressed(out/'private_windows.npz',X=X,y=y,recording=g,trial=t)
    folds=[]; actual=[]; preds={'Random Forest':[],'1D CNN':[]}
    for trial in np.unique(t):
        test=t==trial; train=~test
        if not set(y[test])<=set(y[train]): raise ValueError('Missing class in diagnostic training fold')
        assert not set(g[train])&set(g[test]); m=fit_models(X[train],y[train],epochs); p=predict(m,X[test]); actual.extend(y[test]); folds.append({'held_out_trial':int(trial),'train_windows':int(train.sum()),'test_windows':int(test.sum()),**{k:accuracy_score(y[test],v) for k,v in p.items()}})
        for k,v in p.items(): preds[k].extend(v)
    pd.DataFrame(folds).to_csv(out/'private_diagnostic_folds.csv',index=False); evaluate(np.array(actual),{k:np.array(v) for k,v in preds.items()},out,'private_diagnostic',sorted(set(y)))
    fig,ax=plt.subplots(figsize=(8,4)); counts=info.groupby('activity').windows.sum().reindex(LABELS.values(),fill_value=0); ax.bar(counts.index,counts.values,color='#167c80'); ax.set_ylabel('128-sample windows'); ax.set_title('Available private windows by activity'); ax.tick_params(axis='x',rotation=25); fig.tight_layout(); fig.savefig(out/'private_coverage.png',dpi=160); plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for ax,activity in zip(axs,['walking','sitting','laying']):
        p=next(iter(sorted(Path(private).glob(f'{activity}_*.zip')))); _,_,_,a,ts=private_record(p); mask=ts<10; ax.plot(ts[mask],a[mask,:3]); ax.set_ylabel('g'); ax.set_title(activity); ax.grid(alpha=.2)
    axs[0].legend(['x','y','z'],loc='upper right',ncol=3); axs[-1].set_xlabel('Seconds'); fig.tight_layout(); fig.savefig(out/'private_signals.png',dpi=160); plt.close(fig)
    return info

def public_benchmark(root,private,out,models,epochs):
    X,y,g=load_public(root,'train'); T,z,h=load_public(root,'test')
    if set(g)&set(h): raise ValueError('Subject leakage between official train and test')
    if set(y)!=set(LABELS): raise ValueError('Public training classes incomplete')
    m=fit_models(X,y,epochs); out=Path(out); models=Path(models); models.mkdir(parents=True,exist_ok=True)
    rf,net,mean,std,classes=m; joblib.dump(rf,models/'public_rf.joblib'); torch.save({'state_dict':net.state_dict(),'mean':mean.tolist(),'std':std.tolist(),'classes':classes.tolist()},models/'public_cnn.pt')
    evaluate(z,predict(m,T),out,'public_test',list(LABELS)); P,q,_,_,_=load_private(private); evaluate(q,predict(m,P),out,'private_external_test',list(LABELS))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--private',default='data/private'); p.add_argument('--public',help='Path to extracted UCI HAR Dataset directory'); p.add_argument('--out',default='results'); p.add_argument('--models',default='models'); p.add_argument('--epochs',type=int,default=12); p.add_argument('--diagnostics',action='store_true'); args=p.parse_args()
    if args.epochs<1: p.error('epochs must be positive')
    if args.diagnostics: diagnostics(args.private,args.out,args.epochs)
    if args.public: public_benchmark(args.public,args.private,args.out,args.models,args.epochs)
    if not args.diagnostics and not args.public: p.error('Choose --diagnostics and/or --public')
if __name__=='__main__': main()
