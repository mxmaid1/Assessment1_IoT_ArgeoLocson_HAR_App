"""Validate official split, saved models and all reported benchmark metrics."""
from pathlib import Path
import json
import platform
import numpy as np
import pandas as pd
import sklearn
from har import *

ROOT=Path('data/public/UCI HAR Dataset')

def main():
    X,y,g=load_public(ROOT,'train'); T,z,h=load_public(ROOT,'test')
    P,q,recordings,_,info=load_private('data/private')
    assert X.shape==(7352,128,6) and T.shape==(2947,128,6)
    assert len(set(g))==21 and len(set(h))==9 and not set(g)&set(h)
    assert set(y)==set(z)==set(LABELS) and set(q)=={1,4,6}
    checkpoint=torch.load('models/public_cnn.pt',map_location='cpu',weights_only=True)
    classes=np.array(checkpoint['classes']); net=CNN(len(classes)); net.load_state_dict(checkpoint['state_dict'])
    model=(joblib.load('models/public_rf.joblib'),net,np.array(checkpoint['mean'],dtype=np.float32),np.array(checkpoint['std'],dtype=np.float32),classes)
    torch.set_num_threads(2)
    assert np.allclose(model[2],X.mean((0,1))) and np.allclose(model[3],np.maximum(X.std((0,1)),1e-6))
    summary={'public_train_windows':len(y),'public_test_windows':len(z),'train_subjects':sorted(set(g.tolist())),'test_subjects':sorted(set(h.tolist())),'private_test_windows':len(q),'private_recordings':len(set(recordings)), 'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'torch':str(torch.__version__)}}
    for tag,actual,arr in [('public_test',z,T),('private_external_test',q,P)]:
        reported=json.loads(Path(f'results/{tag}_metrics.json').read_text()); pred=predict(model,arr)
        output={'actual_label':actual,**{name.lower().replace(' ','_')+'_prediction':p for name,p in pred.items()}}
        if tag=='private_external_test': output['recording']=recordings
        else: output['subject']=h
        pd.DataFrame(output).to_csv(f'results/{tag}_predictions.csv',index=False)
        for name,p in pred.items():
            r=reported[name]; cm=confusion_matrix(actual,p,labels=list(LABELS)); assert cm.tolist()==r['confusion_matrix']; assert np.isclose(accuracy_score(actual,p),r['accuracy']); assert np.isclose(f1_score(actual,p,labels=sorted(set(actual)),average='macro',zero_division=0),r['macro_f1_present_classes']); assert r['n_windows']==len(actual)
            print(f'PASS: {tag} / {name}: {len(actual)} windows, {r["accuracy"]:.2%} accuracy, matrix and macro F1 reproduce from saved model')
        summary[tag]={name:{'accuracy':v['accuracy'],'macro_f1_present_classes':v['macro_f1_present_classes'],'correct':int(np.trace(v['confusion_matrix'])),'windows':len(actual)} for name,v in reported.items()}
    Path('results/benchmark_validation.json').write_text(json.dumps(summary,indent=2))
    print('PASS: official sizes, disjoint subjects, label coverage, training-only normalization and saved-model prediction verification.')

if __name__=='__main__': main()
