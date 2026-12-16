import unittest
from prepare import convert,read,dump,key
from score import evaluate,metrics,parse
from guard import copied
from pathlib import Path

class Pipeline(unittest.TestCase):
    def test_copy_constraint(self):
        raw=dump({'entities':[dict(type='LOC',text=s) for s in ['दिल्ली','दिल्ली','दिल','पुणे']]})
        self.assertEqual(len(copied('दिल्ली',raw)['entities']),1)
        self.assertEqual(len(copied('दिल्ली  दिल्ली',raw)['entities']),2)
        self.assertEqual(copied('दिल्ली','?'),{'entities':[]})

    def test_normalization(self):
        self.assertEqual(key('नई दिल्ली ।'),key('नई\u200dदिल्ली।'))
        self.assertNotEqual(key('कानपुर'),key('कानपुर नगर'))
        gold={'output':{'entities':[dict(type='PER',text='क़ासिम')]}}
        alt=dump({'entities':[dict(type='PER',text='क़ासिम')]})
        self.assertEqual(evaluate([gold],[alt])[0][0,-1].tolist(),[1,0,0])

    def test_annotation_pairs(self):
        if not Path('pairs.jsonl').exists(): self.skipTest('Run paired.py first')
        pairs=read('pairs.jsonl')
        self.assertEqual(len({p['id'] for p in pairs}),357)
        self.assertFalse({p['validation_id'] for p in pairs}&{r['id'] for r in read('val.jsonl')})

    def test_alignment(self):
        self.assertRaises(AssertionError,evaluate,[{}],[])
        y,bad=convert(['X','Y','Z'],['B-PER','I-PER','I-LOC'])
        self.assertTrue(bad)
        self.assertEqual(y['entities'],[dict(text='X Y',type='PER'),dict(text='Z',type='LOC')])

    def test_bio(self):
        y,bad=convert(['नई','दिल्ली','दिल्ली'],['B-LOC','I-LOC','B-LOC'])
        self.assertFalse(bad)
        self.assertEqual([e['text'] for e in y['entities']],['नई दिल्ली','दिल्ली'])
        self.assertTrue(convert(['राम','नगर'],['B-PER','I-LOC'])[1])

    def test_invalid(self):
        for s in ('{}','[]','{"entities":[],"entities":[]}','json\n{}',
                  '{"entities":[{"text":"नगर","type":"PLACE"}]}','{"entities":null}'):
            self.assertIsNone(parse(s))

    def test_repeats(self):
        y=convert(['राम','राम'],['B-PER','B-PER'])[0]
        pred=convert(['राम'],['B-PER'])[0]
        a,b,_,_=evaluate([dict(output=y)]*2,[dump(pred),'x'])
        self.assertEqual(b,1)
        self.assertEqual(a.sum(0)[-1].tolist(),[1,0,3])
        self.assertAlmostEqual(metrics(a.sum(0))[-1,2],.4)

    def test_splits(self):
        if not Path('dataset/train.jsonl').exists(): self.skipTest('Run prepare.py for the complete leakage check')
        train,val,test=[read(p+'.jsonl') for p in ('dataset/train','val','test')]
        self.assertEqual(list(map(len,[train,val,test])),[4096,256,867])
        self.assertEqual([r['id'] for r in test],list(range(867)))
        a,b,c=[{key(r['sentence']) for r in rows} for rows in (train,val,test)]
        self.assertFalse((a&b)|(a&c)|(b&c))
        self.assertEqual((len(a),len(b),len(c)),(4096,256,864))
        for row in train+val+test:
            self.assertTrue(parse(dump(row['output'])))
            for e in row['output']['entities']:
                self.assertIn(e['text'],row['sentence'])
        a,b,errors,_=evaluate(test,[dump(r['output']) for r in test])
        self.assertEqual((b,errors),(0,[]))
        self.assertEqual(metrics(a.sum(0))[-1,2],1)

if __name__=='__main__': unittest.main()
