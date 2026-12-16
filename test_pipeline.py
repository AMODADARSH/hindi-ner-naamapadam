import unittest
from prepare import convert,read,dump,key
from score import evaluate,metrics,parse

class Pipeline(unittest.TestCase):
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
