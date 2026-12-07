"""Offline regression tests: no model, corpus, or network access required."""
import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import classify
from common import CONFIG, CLASSES, dataset, fingerprint, read_csv, read_json, select_targets, sha
from prepare_dataset import frozen_rows
from evaluate import metrics, mcnemar

EXPERIMENTS = read_json(CONFIG / 'experiments.json')


class ProtocolTests(unittest.TestCase):
    def test_all_original_payloads(self):
        self.assertEqual(len(EXPERIMENTS), 52)
        for e in EXPERIMENTS:
            with self.subTest(key=e['key']):
                t = classify.template(e)
                self.assertEqual(fingerprint(t), e['payload_sha'])
                self.assertEqual(len(select_targets(e)), e['targets'])
                self.assertEqual(len(t['messages']), 2 if classify.is_text(e) or e['test']=='T0' else 2+6*e['classes'])
                self.assertEqual(sum(len(m.get('images', [])) for m in t['messages']),
                                 0 if classify.is_text(e) else (1 if e['test']=='T0' else 1+3*e['classes']))

    def test_recovered_htr_and_open_pilot(self):
        from common import ROOT
        configs = read_json(CONFIG / 'htr.json')
        self.assertEqual(len(configs), 9)
        for config in configs.values():
            self.assertEqual(sha((ROOT / config['prompt_file']).read_bytes()), config['prompt_sha256'])
        main = configs['qwen35_moe_en_v2']
        self.assertEqual(main['options'], {'temperature': 0, 'seed': 42, 'num_ctx': 8192, 'num_predict': 4096})
        self.assertFalse(main['think'])
        rows = read_csv(CONFIG / 'open_sample.csv')
        self.assertEqual(len({r['attachment_id'] for r in rows}), 100)
        self.assertEqual([int(r['order']) for r in rows], list(range(1, 101)))
        self.assertTrue(all(len(r['text_sha256']) == 64 for r in rows))
        self.assertIn('{document}', (ROOT / 'prompts/open_genre_en.txt').read_text())

    def test_zero_shot_has_no_demonstrations(self):
        for e in EXPERIMENTS:
            if e['test'] != 'T0':
                continue
            t = classify.template(e)
            self.assertEqual([m['role'] for m in t['messages']], ['system', 'user'])
            self.assertNotIn('gia etichettat', t['messages'][1]['content'])
            self.assertEqual(t['messages'][1].get('images', []), [] if classify.is_text(e) else ['TARGET'])

    def test_frozen_splits(self):
        d = dataset()
        self.assertEqual(len(frozen_rows()), 3763)
        self.assertEqual(len(d['pilot_ids']), 100)
        self.assertEqual(len(d['common_ids']), 3708)
        extended = read_json(CONFIG / 'binary_extended.json')
        for e in EXPERIMENTS:
            rows = select_targets(e)
            ids = {r['id'] for r in rows}
            if e['test'] in ('T1', 'T2') and e['classes'] == 2:
                self.assertEqual(ids, set(extended[e['test'].lower()]))
                self.assertEqual(len(select_targets(e, 'balanced')), 402)
            if e['test'] in ('T3','T4','T5'):
                reserved = {r['sha256'] for r in read_csv(CONFIG / 'selection.csv')}
                self.assertFalse(reserved & {r['jpg_sha'] for r in rows})
                self.assertEqual(len(select_targets(e, 'outside-pilot')), 3639 if e['classes']==4 else 1838)
                if e['classes']==2:
                    self.assertEqual(len(select_targets(e, 'balanced')), 401)

    def test_materialize_images_and_text(self):
        e = next(e for e in EXPERIMENTS if e['test']=='T5' and e['classes']==2)
        t = classify.template(e)
        with tempfile.TemporaryDirectory() as td:
            raw = b'\xff\xd8synthetic'
            p = Path(td)/'sample.jpg'; p.write_bytes(raw)
            digest = sha(raw)
            paths = {digest:p}
            for m in t['messages']:
                if 'images' in m and m['images'] != ['TARGET']:
                    m['images'] = ['SHA256:'+digest]
            req = classify.payload(t, {'jpg_sha':digest,'id':'1'}, paths, {}, {})
            self.assertEqual(sum(len(m.get('images',[])) for m in req['messages']), 7)
            self.assertTrue(all(base64.b64decode(v)==raw for m in req['messages'] for v in m.get('images', [])))
        e = next(e for e in EXPERIMENTS if e['test']=='T1')
        req = classify.payload(classify.template(e), {'id':'1'}, {}, {}, {'1':'Example text'})
        self.assertIn('Example text', req['messages'][-1]['content'])
        self.assertNotIn(classify.TEXT_TARGET, req['messages'][-1]['content'])

    def test_validation(self):
        for e in EXPERIMENTS:
            response = {'done':True, 'done_reason':'stop', 'prompt_eval_count':100,
                        'eval_count':20, 'message':{'content':'{"classe":"Lettera","confidenza":0.9}',
                                                  'thinking':'reasoning' if e['think'] else ''}}
            self.assertEqual(classify.parse_response(response,e), ('Lettera',0.9))
            response['done_reason']='length'
            with self.assertRaises(ValueError):classify.parse_response(response,e)

    def test_failed_predictions_and_mcnemar(self):
        rows = [{'id':'1','classe':'Fattura'},{'id':'2','classe':'Lettera'}]
        a={'1':{'stato':'valido','classe_predetta':'Fattura'}, '2':{'stato':'fallito','classe_predetta':''}}
        b={'1':a['1'], '2':{'stato':'valido','classe_predetta':'Lettera'}}
        self.assertEqual(metrics(rows,a,CLASSES[2])['accuracy'], .5)
        self.assertEqual(metrics(rows,b,CLASSES[2])['macro_f1'], 1.)
        self.assertEqual(mcnemar(rows,a,b,CLASSES[2])['corrected'],1)

    def test_mock_run_and_resume(self):
        from types import SimpleNamespace
        from evaluate import read_run
        e = next(e for e in EXPERIMENTS if e['test']=='T5' and e['classes']==2)
        with tempfile.TemporaryDirectory() as td:
            args = SimpleNamespace(scope='full',limit=1,htr_dir=None,allow_regenerated_htr=False,
                images=Path(td),url='http://127.0.0.1:11435',timeout=None,output=Path(td),check=False)
            row=select_targets(e)[0]
            calls=[]
            def fake(url, payload=None, timeout=600):
                if url.endswith('/api/tags'):
                    return {'models':[{'name':e['model'],'digest':e['digest']}]}
                if url.endswith('/api/version'):
                    return {'version':e['ollama_version']}
                calls.append(payload)
                return {'done':True,'done_reason':'stop','prompt_eval_count':100,'eval_count':20,
                        'message':{'content':json.dumps({'classe':row['classe'],'confidenza':0.9})}}
            def paths(folder, hashes):return {h:Path(td)/'sample.jpg' for h in hashes}
            with patch.object(classify,'api',side_effect=fake), patch.object(classify,'find_images',side_effect=paths), patch.object(classify,'image_base64',return_value='c3ludGhldGlj'):
                classify.run(e,args)
                classify.run(e,args)
            self.assertEqual(len(calls),1)
            _,targets,predictions=read_run(Path(td)/e['key']/'full')
            self.assertEqual(metrics(targets,predictions,CLASSES[2])['accuracy'],1.)

    def test_induction_prompt_hashes(self):
        import induce_rules as induction
        self.assertEqual(len(induction.PROMPTS),6)
        self.assertEqual(len(induction.PLAN['immagini']),40)
        self.assertEqual(len({r['sha256'] for r in induction.PLAN['immagini']}),40)
        s=induction.qwen_output_schema('01',{'image_id':'DOC_001'})
        self.assertEqual(s['properties']['image_id']['enum'],['DOC_001'])


if __name__ == '__main__':
    unittest.main()
