from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import pytest
import torch
from har import *

def test_real_recordings():
    X,y,g,t,info=load_private('data/private')
    assert X.shape==(828,128,6)
    assert set(y)=={1,4,6} and len(set(g))==9
    assert info.windows.eq(92).all() and np.isfinite(X).all()
    assert (info.acc_rows==info.acc_valid).all() and (info.gyro_rows==info.gyro_valid).all()
    assert info.duration_s.between(119,121).all()
    assert info.acc_hz.between(490,520).all()
    for trial in set(t): assert not set(g[t==trial])&set(g[t!=trial])

def test_features():
    a=np.ones((3,128,6),dtype=np.float32); f=features(a)
    assert f.shape==(3,56) and np.isfinite(f).all()
    assert np.allclose(f[:,8:16],0,atol=2e-6)

def test_cnn_shape():
    assert CNN(6)(torch.zeros(4,128,6)).shape==(4,6)

def write_fixture(root,split,labels,subjects):
    folder=root/split; signals=folder/'Inertial Signals'; signals.mkdir(parents=True)
    rng=np.random.default_rng(42)
    for k in ('total_acc','body_gyro'):
        for axis in 'xyz': np.savetxt(signals/f'{k}_{axis}_{split}.txt',rng.normal(size=(len(labels),128)))
    np.savetxt(folder/f'y_{split}.txt',labels,fmt='%d'); np.savetxt(folder/f'subject_{split}.txt',subjects,fmt='%d')

def test_public_loader(tmp_path):
    write_fixture(tmp_path,'train',[1,6],[1,2]); X,y,g=load_public(tmp_path,'train')
    assert X.shape==(2,128,6) and list(y)==[1,6] and list(g)==[1,2]

def test_public_leakage_rejection(tmp_path):
    write_fixture(tmp_path,'train',list(LABELS),[1]*6); write_fixture(tmp_path,'test',list(LABELS),[1]*6)
    with pytest.raises(ValueError,match='Subject leakage'): public_benchmark(tmp_path,'data/private',tmp_path/'results',tmp_path/'models',1)

def test_public_pipeline_fixture(tmp_path):
    # Synthetic loader/logic fixture only, not empirical dataset results.
    write_fixture(tmp_path,'train',list(LABELS)*3,[1]*18); write_fixture(tmp_path,'test',list(LABELS),[2]*6)
    public_benchmark(tmp_path,'data/private',tmp_path/'results',tmp_path/'models',1)
    for name in ('public_test','private_external_test'):
        r=json.loads((tmp_path/'results'/f'{name}_metrics.json').read_text()); assert set(r)=={'Random Forest','1D CNN'}
        assert all(0<=v['accuracy']<=1 for v in r.values())
    assert (tmp_path/'models/public_rf.joblib').exists() and (tmp_path/'models/public_cnn.pt').exists()

def test_missing_private(tmp_path):
    with pytest.raises(FileNotFoundError): load_private(tmp_path)

def test_bad_filename(tmp_path):
    with pytest.raises(ValueError,match='Unrecognized'): private_record(tmp_path/'bad.zip')

def test_invalid_sensor(tmp_path):
    p=tmp_path/'test.zip'
    with zipfile.ZipFile(p,'w') as z: z.writestr('Accelerometer.csv','t,x,y,z\n0,1,2,3\n')
    with zipfile.ZipFile(p) as z:
        with pytest.raises(ValueError,match='too few'): sensor(z,'Accelerometer.csv')

def test_diagnostic_metrics_integrity():
    r=json.loads(Path('results/private_diagnostic_metrics.json').read_text())
    for v in r.values():
        cm=np.array(v['confusion_matrix']); assert cm.sum()==828
        assert np.isclose(np.trace(cm)/cm.sum(),v['accuracy'])

def test_privacy_metadata_removed():
    for p in Path('data/private').glob('*.zip'):
        with zipfile.ZipFile(p) as z: assert set(z.namelist())=={'Accelerometer.csv','Gyroscope.csv'}

def test_official_public_split():
    root=Path('data/public/UCI HAR Dataset')
    X,y,g=load_public(root,'train'); T,z,h=load_public(root,'test')
    assert X.shape==(7352,128,6) and T.shape==(2947,128,6)
    assert len(set(g))==21 and len(set(h))==9 and not set(g)&set(h)
    assert set(y)==set(z)==set(LABELS)

@pytest.mark.parametrize('tag,n',[('public_test',2947),('private_external_test',828)])
def test_benchmark_metrics(tag,n):
    results=json.loads(Path(f'results/{tag}_metrics.json').read_text())
    predictions=pd.read_csv(f'results/{tag}_predictions.csv')
    assert len(predictions)==n
    for model,m in results.items():
        actual=predictions.actual_label; pred=predictions[model.lower().replace(' ','_')+'_prediction']; cm=confusion_matrix(actual,pred,labels=list(LABELS))
        assert cm.tolist()==m['confusion_matrix'] and cm.sum()==n
        assert np.isclose(accuracy_score(actual,pred),m['accuracy'])
        assert np.isclose(f1_score(actual,pred,labels=sorted(set(actual)),average='macro',zero_division=0),m['macro_f1_present_classes'])
