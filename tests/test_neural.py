"""Synthetic invariance checks; these are not real-data performance evidence."""
import unittest
import torch
from weather_imputation.neural import Imputer

class NeuralTests(unittest.TestCase):
    def test_hidden_target_cannot_change_predictions(self):
        torch.set_num_threads(2)
        x=torch.randn(2,168,4);h=torch.zeros(2,168,dtype=torch.bool);h[:,20:44]=True
        c=torch.randn(2,168,4)
        altered=x.clone();altered[:,:,0][h]=999
        for kind in ['multivariate','temperature_only','saits']:
            model=Imputer(kind).eval()
            with torch.no_grad():
                a,loss=model(x,h,c);b,_=model(altered,h,c)
            torch.testing.assert_close(a,b)
            self.assertTrue(torch.isfinite(loss))

    def test_temperature_ablation_ignores_auxiliaries(self):
        x=torch.randn(1,168,4);h=torch.rand(1,168)>.7;c=torch.randn(1,168,4)
        altered=x.clone();altered[:,:,1:]=999
        model=Imputer('temperature_only').eval()
        with torch.no_grad():
            torch.testing.assert_close(model(x,h,c)[0],model(altered,h,c)[0])
