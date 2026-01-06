import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

def run_svm_baseline(train_x, train_y, test_x, test_y):
    """
    Simple SVM baseline on flattened connectivity.
    """
    # Flatten if needed
    if len(train_x.shape) == 3:
        train_x = train_x.reshape(train_x.shape[0], -1)
        test_x = test_x.reshape(test_x.shape[0], -1)
        
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x)
    test_x = scaler.transform(test_x)
    
    clf = SVC(kernel='linear', probability=True)
    clf.fit(train_x, train_y)
    
    preds = clf.predict(test_x)
    probs = clf.predict_proba(test_x)[:, 1]
    
    acc = accuracy_score(test_y, preds)
    auc = roc_auc_score(test_y, probs)
    
    return {'acc': acc, 'auc': auc}

def apply_combat_mock(data, site_labels):
    """
    Placeholder for ComBat harmonization.
    In a real scenario, use `from neuroCombat import neuroCombat`.
    This mock just returns the data as-is with a small message.
    """
    print("Note: apply_combat_mock is used. For real experiments, install neuroCombat.")
    return data
