import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

from predict import predict
from src.data import FEATURES, NUM, split, validate
from src.model import candidates, derive, meets, metrics, rank


class ChurnTests(unittest.TestCase):
    def setUp(self):
        n = 100
        idx = np.arange(n)
        self.df = pd.DataFrame(dict(
            customer_id=idx, gender="Female", credit_score=500+idx,
            country=np.where(idx%2, "France", "Spain"), age=20+idx%50,
            tenure=idx%8, balance=idx*100.0, products_number=idx%4+1,
            credit_card=idx%2, active_member=idx%3==0,
            estimated_salary=40000+idx, churn=(idx%5==0).astype(int)))
        self.df.active_member = self.df.active_member.astype(int)
        self.x = self.df[FEATURES].copy()
        self.model = candidates()["logit_1"]

    def test_repeatable_split(self):
        a,b = split(self.df)
        self.assertFalse(set(a.customer_id) & set(b.customer_id))
        self.assertEqual(len(b),20)
        self.assertEqual(b.churn.sum(),4)
        pd.testing.assert_frame_equal(a,split(self.df)[0])

    def test_bad_key_or_label(self):
        for col,value in [('customer_id',1),('churn',3)]:
            with self.assertRaises(ValueError):
                split(self.df.assign(**{col:value}))

    def test_schema(self):
        for bad in [self.x.drop(columns='age'), self.x.assign(credit_card=2),
                    self.x.assign(age=500), self.x.assign(products_number=99),
                    self.x.assign(age=-1), self.x.assign(balance=np.inf),
                    self.x.assign(products_number=1.5), self.x.assign(tenure=100),
                    self.x.assign(estimated_salary='нет')]:
            with self.assertRaises(ValueError):
                validate(bad)
        self.assertEqual(list(validate(self.df)), FEATURES)
        self.assertTrue(validate(self.x.assign(country=" Spain ")).country.eq("Spain").all())

    def test_zero_is_observed(self):
        x = self.x.copy()
        x.loc[1,'balance'] = np.nan
        z = derive(x)
        self.assertEqual(z.loc[0,'zero_balance'],1)
        self.assertTrue(np.isnan(z.loc[1,'zero_balance']))
        self.assertEqual(z.loc[3,'products'],'three+')

    def test_train_only(self):
        a,b = split(self.df)
        self.model.fit(a[FEATURES], a.churn)
        num = self.model['prep'].named_transformers_['num']
        np.testing.assert_allclose(num['scale'].mean_[:len(NUM)],a[NUM].mean())
        np.testing.assert_allclose(num['impute'].statistics_[:len(NUM)],a[NUM].median())
        self.assertNotEqual(a.balance.mean(),self.df.balance.mean())

    def test_reload_and_unknown_country(self):
        self.model.fit(self.x,self.df.churn)
        x = self.x.iloc[:3].copy()
        x.loc[0,'age'] = np.nan
        x.loc[1,'country'] = 'Italy'
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.joblib'
            joblib.dump(dict(pipeline=self.model, threshold=.5),path)
            out = predict(x,path)
        expected = clone(self.model).fit(self.x,self.df.churn).predict_proba(x)[:,1]
        np.testing.assert_allclose(out.score,expected)
        np.testing.assert_array_equal(out.flag,expected>=.5)

    def test_metric_and_selection(self):
        m = metrics([1,0,1,0],np.array([.5,.4,.3,.2]))
        self.assertEqual(m['precision'],1)
        self.assertEqual(m['recall'],.5)
        self.assertFalse(meets(m))
        self.assertTrue(meets(dict(recall=.6,precision=.5,contacts=.25)))
        rows = [dict(name='a',eligible=False,f1=.8,recall=.9),
                dict(name='b',eligible=True,f1=.7,recall=.7)]
        self.assertEqual(rank(rows).iloc[0]['name'],'b')


if __name__ == '__main__':
    unittest.main()
