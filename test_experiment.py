import unittest
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold
from experiment import candidate

class ExperimentTests(unittest.TestCase):
    def test_scaler_sees_only_the_outer_training_records(self):
        x,y=load_diabetes(return_X_y=True,scaled=False)
        train,test=next(KFold(5,shuffle=True,random_state=17).split(x))
        for name in ["Linear regression","Ridge","Polynomial + Ridge"]:
            model=candidate(name,KFold(3,shuffle=True,random_state=19)).fit(x[train],y[train])
            fitted=model.best_estimator_ if hasattr(model,"best_estimator_") else model
            scaler=fitted.named_steps["standardscaler"]
            self.assertEqual(scaler.n_samples_seen_,len(train))
            if name!="Polynomial + Ridge":np.testing.assert_allclose(scaler.mean_,x[train].mean(axis=0))
            self.assertEqual(len(fitted.predict(x[test])),len(test))

    def test_mean_baseline_uses_training_target_only(self):
        model=candidate("Mean prediction",None).fit([[0],[1],[2]],[1,2,12])
        np.testing.assert_allclose(model.predict([[99],[100]]),[5,5])

if __name__=="__main__":unittest.main()
