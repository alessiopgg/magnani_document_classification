#!/usr/bin/env python3
"""Pescia 100 random HTR texts -> unconstrained document genre discovery on Ollama.
Python 3.10+, standard library only. No reference labels are passed to a model.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib import request, error

PROMPT_DEFAULT = str(Path(__file__).resolve().parents[1] / 'prompts/open_genre_en.txt')
SCHEMA = {
    'type': 'object', 'properties': {
        'document_type': {'type': 'string'},
        'topic': {'type': 'string'},
        'evidence': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 3},
        'reason': {'type': 'string'},
        'certainty': {'type': 'string', 'enum': ['high', 'medium', 'low']},
    },
    'required': ['document_type', 'topic', 'evidence', 'reason', 'certainty'],
    'additionalProperties': False,
}

def csv_rows(path):
    with Path(path).open('r', encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))

def sha(text): return hashlib.sha256(text.encode('utf-8')).hexdigest()

def write_csv(path, rows, fields):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def norm(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC',text).casefold()).strip()

def sample(args):
    metadata=csv_rows(args.manifest)
    latest={r['image_id']:r for r in csv_rows(Path(args.transcriptions_run)/'results.csv')}
    candidates=[]
    for row in metadata:
        doc_id=(row.get('attachment_id') or '').strip()
        r=latest.get(doc_id)
        if not r or r.get('status')!='ok':continue
        textpath=Path(args.transcriptions_run)/'transcripts'/f'{doc_id}.txt'
        if not textpath.is_file():continue
        contents=textpath.read_text(encoding='utf-8')
        if not contents.strip():continue
        img=Path(row.get('immagine_path') or '')
        if not img.is_file():continue
        candidates.append((row,contents,textpath,img))
    if len(candidates)<args.n:raise SystemExit(f'Only {len(candidates)} eligible rows found')
    rng=random.Random(args.seed)
    picks=rng.sample(candidates,args.n)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    sample_rows=[];reference_rows=[]
    for index,(row,text,textpath,img) in enumerate(picks,1):
        i=row['attachment_id'];sample_rows.append({
            'order':index,'attachment_id':i,'transcript_path':str(textpath.resolve()),
            'image_path':str(img.resolve()),'text_sha256':sha(text),'text_chars':len(text)
        })
        reference_rows.append({'attachment_id':i,
            'categoria_normalizzata':row.get('categoria_normalizzata',''),
            'dc_format_originale':row.get('dc_format_originale',''),
            'livello_etichetta':row.get('livello_etichetta',''),
            'europeana_url':row.get('europeana_url','')})
    write_csv(output/'sample.csv',sample_rows,list(sample_rows[0]))
    write_csv(output/'reference_DO_NOT_SEND_TO_MODELS.csv',reference_rows,list(reference_rows[0]))
    (output/'sampling_config.json').write_text(json.dumps({
        'seed':args.seed,'n':args.n,'eligible_n':len(candidates),
        'source_manifest':str(Path(args.manifest).resolve()),
        'source_run':str(Path(args.transcriptions_run).resolve()),
        'sample_sha256':sha((output/'sample.csv').read_text(encoding='utf-8')),
        'sample_type':'uniform random without replacement among original successful HTR texts'
    },ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'Eligible: {len(candidates)} | Random sample: {len(sample_rows)} | Seed: {args.seed}')
    print('Sample:',output/'sample.csv')
    print('Original labels isolated: reference_DO_NOT_SEND_TO_MODELS.csv')

def post(url, payload, timeout):
    req=request.Request(url.rstrip('/')+'/api/generate',
        data=json.dumps(payload,ensure_ascii=False).encode(),
        headers={'Content-Type':'application/json'},method='POST')
    with request.urlopen(req,timeout=timeout) as resp: return json.load(resp)

def result_parse(raw):
    raw=raw.strip()
    try:obj=json.loads(raw)
    except json.JSONDecodeError:
        match=re.search(r'\{[\s\S]*\}',raw)
        if not match:raise ValueError('No JSON object in response')
        obj=json.loads(match.group(0))
    if not isinstance(obj,dict):raise ValueError('Response is not JSON object')
    for k in SCHEMA['required']:
        if k not in obj: raise ValueError('Missing JSON key '+k)
    if not all(isinstance(obj[k],str) for k in ('document_type','topic','reason','certainty')):
        raise ValueError('Invalid type for a string field')
    if obj['certainty'] not in ('high','medium','low'):raise ValueError('Invalid certainty')
    if not isinstance(obj['evidence'],list) or len(obj['evidence'])>3 or not all(isinstance(x,str) for x in obj['evidence']):
        raise ValueError('Invalid evidence array')
    return {k:obj[k] for k in SCHEMA['required']}

def latest_jsonl(path):
    res={}
    if not path.is_file():return res
    for line in path.read_text(encoding='utf-8').splitlines():
        try:
            d=json.loads(line);res[d['attachment_id']]=d
        except (ValueError,KeyError):continue
    return res

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    sample_path=Path(args.sample)
    rows=csv_rows(sample_path)
    if not rows:raise SystemExit('Empty sample CSV')
    if 'transcript_path' not in rows[0] and not args.htr_dir:
        raise SystemExit('Frozen sample requires --htr-dir with original <ID>.txt files')
    ptext=Path(args.prompt_file).read_text(encoding='utf-8')
    if '{document}' not in ptext:raise SystemExit('Prompt requires {document} placeholder')
    config={
        'sample_sha256':sha(sample_path.read_text(encoding='utf-8')),
        'prompt_sha256':sha(ptext), 'model':args.model, 'think':args.think,
        'temperature':args.temperature, 'seed':args.seed,
        'num_ctx':args.num_ctx,'num_predict':args.num_predict,
        'max_chars':args.max_chars,'tag':args.tag,
    }
    configpath=out/f'{args.tag}_config.json'
    if configpath.is_file() and json.loads(configpath.read_text(encoding='utf-8'))!=config:
        raise SystemExit('Configuration mismatch: use a different --tag or --output')
    configpath.write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    results=out/f'{args.tag}.jsonl'
    previous=latest_jsonl(results)
    print(f'Selected {len(rows)} documents | model={args.model} | previously OK={sum(v.get("status")=="ok" for v in previous.values())}',flush=True)
    selected=rows[:args.limit] if args.limit else rows
    with results.open('a',encoding='utf-8') as f:
        for pos,r in enumerate(selected,1):
            doc_id=r['attachment_id']
            if previous.get(doc_id,{}).get('status')=='ok':
                print(f'[{pos}/{len(selected)}] SKIP {doc_id}',flush=True);continue
            try:
                path = Path(args.htr_dir) / (doc_id + '.txt') if args.htr_dir else Path(r['transcript_path'])
                text=path.read_text(encoding='utf-8')
                if sha(text)!=r['text_sha256']:
                    raise ValueError('Input transcription changed since sampling')
                sent=text[:args.max_chars]
                prompt=ptext.replace('{document}',sent)
                payload={'model':args.model,'prompt':prompt,'stream':False,'format':SCHEMA,
                    'think':False if args.think=='off' else args.think,
                    'options':{'temperature':args.temperature,'seed':args.seed,
                               'num_ctx':args.num_ctx,'num_predict':args.num_predict}}
                start=time.monotonic();resp=post(args.url,payload,args.timeout)
                elapsed=time.monotonic()-start
                data=result_parse(resp.get('response',''))
                evidence_not_found=[x for x in data['evidence'] if norm(x) not in norm(sent)]
                outcome={'attachment_id':doc_id,'status':'ok','data':data,
                    'evidence_not_found':evidence_not_found,'model':args.model,
                    'elapsed_s':round(elapsed,3),'prompt_tokens':resp.get('prompt_eval_count'),
                    'output_tokens':resp.get('eval_count'),'done_reason':resp.get('done_reason',''),
                    'truncated_input_chars':max(0,len(text)-len(sent))}
                if resp.get('done_reason')=='length':
                    outcome['status']='truncated'
            except Exception as ex:
                outcome={'attachment_id':doc_id,'status':'error','error':str(ex)[:800],
                         'model':args.model,'data':None}
            f.write(json.dumps(outcome,ensure_ascii=False)+'\n');f.flush()
            previous[doc_id]=outcome
            print(f'[{pos}/{len(selected)}] {outcome["status"].upper()} {doc_id}: '
                  f'{(outcome.get("data") or {}).get("document_type",outcome.get("error",""))[:90]}',flush=True)
    print('Cumulative status:',dict(Counter(v['status'] for v in latest_jsonl(results).values())),flush=True)
    print('Saved:',results,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='cmd',required=True)
    p=subs.add_parser('sample',help='Randomly choose 100 texts from successful original HTR run')
    p.add_argument('--manifest',default='pipeline/data/pescia/metadata/dataset_pescia.csv')
    p.add_argument('--transcriptions-run',default='pipeline/runs/pescia/qwen35_moe_en_v2')
    p.add_argument('--output',default='pipeline/runs/pescia/explore100')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--n',type=int,default=100)
    p.set_defaults(func=sample)
    p=subs.add_parser('run',help='Run 100 texts through Ollama and save JSONL with resume')
    p.add_argument('--sample',default=str(Path(__file__).resolve().parents[1] / 'configs/open_sample.csv'))
    p.add_argument('--htr-dir', help='Resolve frozen sample IDs to <ID>.txt in this directory')
    p.add_argument('--prompt-file',default=PROMPT_DEFAULT)
    p.add_argument('--output',default='pipeline/runs/pescia/explore100')
    p.add_argument('--url',default='http://127.0.0.1:11435')
    p.add_argument('--model',required=True);p.add_argument('--tag',required=True)
    p.add_argument('--think',choices=['off','low','medium','high'],default='off')
    p.add_argument('--temperature',type=float,default=0)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--num-ctx',type=int,default=8192)
    p.add_argument('--num-predict',type=int,default=768)
    p.add_argument('--max-chars',type=int,default=12000)
    p.add_argument('--timeout',type=int,default=180)
    p.add_argument('--limit',type=int)
    p.set_defaults(func=run)
    args=parser.parse_args();args.func(args)

if __name__=='__main__':main()
