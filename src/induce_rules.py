#!/usr/bin/env python3
"""T4: self-induced rules, no benchmark inference. Stdlib + Pillow for dimensions."""
import argparse, base64, csv, fcntl, hashlib, io, itertools, json, os, re, sys, time, urllib.request, zipfile
from collections import Counter
from pathlib import Path
from datetime import datetime, timezone
H=Path(__file__).resolve().parent.parent
PLAN=json.loads((H/'configs/induction.json').read_text())
MODELS=dict(zip(('gemma4','qwen35'),PLAN['modelli']))
CLASSES=['Fascicolo Cause','Fascicolo Immobili','Fattura','Lettera']
STATES={'presente','assente','incerto','non_valutabile'}
OBS_FIELDS=['semantica','funzione_ipotizzata','struttura','layout','altri_indizi','ambiguita','limiti_leggibilita']
PROMPTS={p.stem[:2]:p.read_text(encoding='utf-8') for p in sorted((H/'prompts/induction').glob('*.txt'))}

def require(v,msg):
    if not v: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
def log(*s):print(f'[{now()}]',*s,flush=True)
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(t,p)
def txt(p,s):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp');t.write_text(s,encoding='utf-8');os.replace(t,p)
def nonempty(s):return isinstance(s,str) and bool(s.strip())
def table(p,rows):
    require(bool(rows),'Tabella vuota');f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows([{k:dump(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows]);txt(p,f.getvalue())
def request(url,payload=None,timeout=1200):
    data=None if payload is None else dump(payload).encode(); req=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'}); 
    with urllib.request.urlopen(req,timeout=timeout) as f:return json.load(f)
def verify_inputs(export):
    from PIL import Image
    rows=PLAN['immagini']; expected={r['image_id']:r for r in rows};require(len(expected)==40 and len({r['sha256'] for r in rows})==40,'Manifest non valido');require(Counter(r['classe'] for r in rows)=={c:10 for c in CLASSES},'Classi non bilanciate')
    sel=list(csv.DictReader((H/'configs/selection.csv').open(encoding='utf-8-sig')));require(len(sel)==52 and len({r['sha256'] for r in sel})==52,'Selezione non valida');require({r['sha256'] for r in sel if r['ruolo']=='regole'}=={r['sha256'] for r in rows},'Selezione differente');require(not ({r['sha256'] for r in sel if r['ruolo']=='fewshot'} & {r['sha256'] for r in rows}),'Leakage few-shot')
    labels=list(csv.DictReader((export/'02_etichette.csv').open(encoding='utf-8-sig')));require(len(labels)==40 and {r['image_id']:r['classe'] for r in labels}=={i:r['classe'] for i,r in expected.items()},'Etichette T3 differenti'); images={};audit=[]
    with zipfile.ZipFile(export/'01_immagini_cieche.zip') as z:
        require(len(z.namelist())==40 and set(z.namelist())=={i+'.jpg' for i in expected},'ZIP non conforme')
        for i,r in expected.items():
            b=z.read(i+'.jpg');require(sha(b)==r['sha256'],f'SHA JPG diverso {i}');im=Image.open(io.BytesIO(b));require(im.format=='JPEG',f'Non JPEG {i}');w,h=im.size;im.verify();images[i]=b;audit.append({'image_id':i,'sha256':sha(b),'larghezza_px':w,'altezza_px':h,'byte':len(b)})
    return images,{r['image_id']:r['classe'] for r in labels},audit

def verify_server(url):
    base=url.removesuffix('/api/chat');require(base!=url,'URL deve terminare /api/chat');require(base.startswith(('http://127.0.0.1:','http://localhost:')),'Usare Ollama locale');version=request(base+'/api/version')['version'];tags=request(base+'/api/tags')['models']; got={r['name']:r['digest'] for r in tags};
    for model,digest in PLAN['modelli'].items():require(got.get(model)==digest,f'Digest differente o modello assente: {model}')
    if version!=PLAN['versione_T3']:log('ATTENZIONE versione Ollama differente da T3:',version)
    return version

def obs_validate(x,i):
    require(isinstance(x,dict) and x.get('image_id')==i,'ID osservazione errato');require(set(x)==set(OBS_FIELDS+['image_id','stato','indizi_lessicali']),'Schema osservazione differente');require(x.get('stato') in ('analizzata','parziale','non_analizzata'),'Stato osservazione errato');require(all(nonempty(x.get(k)) for k in OBS_FIELDS),'Campi osservazione mancanti');require(isinstance(x.get('indizi_lessicali'),list) and all(isinstance(t,dict) and all(nonempty(t.get(k)) for k in ('testo','posizione','leggibilita')) for t in x['indizi_lessicali']),'Indizi lessicali non validi')
    require(x['stato']!='non_analizzata','Modello dichiara immagine non analizzata')
    require(len(dump(x))<=5000,'Osservazione troppo lunga: sintetizzare')

def analysis_validate(x,classes):
    a=x['intra_classe'];b=x['confronti'];require(Counter(t['classe'] for t in a)==Counter(classes),'Copertura classi errata');require(Counter(tuple(sorted(t['classi'])) for t in b)==Counter(tuple(sorted(p)) for p in itertools.combinations(classes,2)),'Copertura coppie errata');require(all(nonempty(t['analisi']) for t in a+b),'Analisi vuota')
def hypo_validate(x,classes):
    r=x['regole'];require(isinstance(r,list) and 1<=len(r)<=16,'Numero ipotesi fuori limite tecnico 1–16');require(len({t['rule_id'] for t in r})==len(r) and all(re.fullmatch(r'R[1-9][0-9]*',t['rule_id']) for t in r),'ID regole non validi');require(set(t['categoria_favorita'] for t in r)==set(classes),'Copertura categorie errata');require(all(all(nonempty(t.get(k)) for k in ('versione_iniziale','condizione','motivazione')) for t in r),'Ipotesi incompleta')
def verification_validate(x,i,ids):
    require(x['image_id']==i,'ID riscontro errato');r=x['riscontri'];require(Counter(t['rule_id'] for t in r)==Counter(ids),'Riscontri incompleti o duplicati');require(all(t['stato_criterio'] in STATES and nonempty(t['spiegazione']) for t in r),'Riscontro non valido')
def refine_validate(x,old):
    r=x['regole'];require(Counter(t['rule_id'] for t in r)==Counter(old.keys()),'ID raffinamento errati');require(any(t['decisione']!='scarta' for t in r),'Tutte le regole scartate')
    for t in r:
        k=t['rule_id'];require(t['decisione'] in ('mantieni','riformula','scarta'),'Decisione non valida');require(nonempty(t['motivazione']) and isinstance(t['eccezioni'],str),'Motivazione/eccezioni mancanti');
        if t['decisione']=='scarta':require(t['condizione_finale']==t['versione_finale']=='' and t['affidabilita']=='scartata','Regola scartata incoerente')
        else:
            require(t['affidabilita'] in ('forte','debole','condizionale') and nonempty(t['condizione_finale']) and nonempty(t['versione_finale']),'Regola finale incompleta')
            if t['decisione']=='mantieni':require(t['condizione_finale']==old[k]['condizione'] and t['versione_finale']==old[k]['versione_iniziale'],'Mantieni deve essere identico')
def synth_validate(x):
    s=x['regole'];require(nonempty(s) and len(s.strip())+1<=6000,'Libreria vuota o >6000 caratteri');require(not re.search(r'\bDOC[_ -]?\d+\b|\bR[1-9]\d*\b',s,re.I),'Identificativi presenti nel testo operativo')

def qwen_output_schema(stage,data):
    # Only formal constraints already stated by the unchanged prompts.
    def string(values=None):
        return {'type':'string', **({'enum':list(values)} if values is not None else {})}
    def obj(fields):
        return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}
    def arr(item): return {'type':'array','items':item}
    s=string()
    if stage=='01':
        return obj({'image_id':string([data['image_id']]),'stato':string(['analizzata','parziale','non_analizzata']),**{k:s for k in OBS_FIELDS},'indizi_lessicali':arr(obj({'testo':s,'posizione':s,'leggibilita':s}))})
    if stage=='02':
        c=string(data['categorie'])
        return obj({'intra_classe':arr(obj({'classe':c,'analisi':s})),'confronti':arr(obj({'classi':arr(c),'analisi':s}))})
    if stage=='03':
        return obj({'regole':arr(obj({'rule_id':s,'versione_iniziale':s,'condizione':s,'categoria_favorita':string(data['categorie']),'motivazione':s}))})
    if stage=='04':
        ids=[r['rule_id'] for r in data['condizioni']]
        return obj({'image_id':string([data['image_id']]),'riscontri':arr(obj({'rule_id':string(ids),'stato_criterio':string(sorted(STATES)),'spiegazione':s}))})
    if stage=='05':
        ids=[r['rule_id'] for r in data['audit_iniziale']]
        return obj({'regole':arr(obj({'rule_id':string(ids),'decisione':string(['mantieni','riformula','scarta']),'condizione_finale':s,'versione_finale':s,'affidabilita':string(['forte','debole','condizionale','scartata']),'motivazione':s,'eccezioni':s}))})
    if stage=='06': return obj({'regole':s})
    raise ValueError('Fase non riconosciuta: '+stage)

class Runner:
    def __init__(self,args,model,output,images):self.args=args;self.model=model;self.out=output;self.images=images
    def call(self,key,stage,data,validate,image_id=None):
        folder=self.out/'chiamate'/key;folder.mkdir(parents=True,exist_ok=True)
        messages=[{'role':'system','content':PROMPTS[stage]},{'role':'user','content':dump(data)}]; audit_messages=json.loads(dump(messages));
        if image_id:
            b=self.images[image_id];messages[1]['images']=[base64.b64encode(b).decode()];audit_messages[1]['images']=['SHA256:'+sha(b)]
        payload={'model':self.model,'messages':messages,'stream':False,'think':True,'format':'json','truncate':False,'options':PLAN['options'],'keep_alive':'10m'}
        if self.model==MODELS['qwen35']:payload['format']=qwen_output_schema(stage,data)
        normalized=dict(payload,messages=audit_messages);finger=sha(dump(normalized).encode());cached=folder/'ok.json'
        if cached.exists():
            x=json.loads(cached.read_text());require(x['request_sha']==finger,f'Checkpoint incompatibile {key}');validate(x['parsed']);return x['parsed']
        write(folder/'richiesta.json',normalized)
        # Preserve all attempts; each retry is the identical request, no test feedback.
        start=len(list(folder.glob('tentativo_*.json')));last=None
        for attempt in range(start+1,start+self.args.tentativi+1):
            t=time.monotonic();rec={'request_sha':finger,'attempt':attempt,'start':now()}
            try:
                response=request(self.args.url,payload,self.args.timeout);rec['response']=response;require(response.get('done') is True,'Risposta incompleta');require(response.get('done_reason')!='length','Limite token raggiunto');require(response.get('prompt_eval_count',0)<PLAN['options']['num_ctx'],'Contesto pieno');parsed=json.loads(response['message']['content']);validate(parsed);rec['parsed']=parsed;rec['elapsed_s']=time.monotonic()-t;write(folder/f'tentativo_{attempt:03}.json',rec);write(cached,rec);log(self.model,key,'OK',f"{rec['elapsed_s']:.1f}s",'prompt',response.get('prompt_eval_count'),'output',response.get('eval_count'));return parsed
            except Exception as e:
                last=e;rec['error']=str(e);rec['elapsed_s']=time.monotonic()-t;write(folder/f'tentativo_{attempt:03}.json',rec);log(self.model,key,'ERRORE',e);time.sleep(min(5*attempt,20))
        raise RuntimeError(f'{key}: {last}. Correggere il problema e rilanciare: checkpoint conservati.')

def audit_rules(rules,results,labels):
    out=[]
    for rule in rules:
        k=rule['rule_id'];c=rule['categoria_favorita'];rr=[]
        for i,result in results.items():
            t=next(t for t in result['riscontri'] if t['rule_id']==k);state=t['stato_criterio'];esito=('supporta' if labels[i]==c else 'contraddice') if state=='presente' else ('non_attivata' if state=='assente' else 'indeterminato');rr.append(dict(t,image_id=i,classe_catalogo=labels[i],esito=esito))
        out.append(dict(rule,riscontri=rr,conteggi=dict(Counter(t['esito'] for t in rr)),supporti=[t['image_id'] for t in rr if t['esito']=='supporta'],controesempi=[t['image_id'] for t in rr if t['esito']=='contraddice'],incerti=[t['image_id'] for t in rr if t['esito']=='indeterminato']))
    return out

def task(r,name,classes,obs,labels):
    folder=r.out/name;folder.mkdir(exist_ok=True); ids=[i for i in obs if labels[i] in classes]; data=[dict(obs[i],classe_catalogo=labels[i]) for i in ids];require(len(ids)==10*len(classes),'Dimensione task errata');base={'categorie':classes,'osservazioni':data}
    a=r.call(name+'/02_analisi','02',base,lambda x:analysis_validate(x,classes));write(folder/'02_analisi.json',a)
    h=r.call(name+'/03_ipotesi','03',dict(base,analisi=a),lambda x:hypo_validate(x,classes))['regole'];write(folder/'03_ipotesi.json',h)
    def verify(tag,rules):
        conditions=[{'rule_id':t['rule_id'],'condizione':t['condizione']} for t in rules]; keys=[t['rule_id'] for t in rules];result={}
        for i in ids:
            result[i]=r.call(f'{name}/{tag}/{i}','04',{'image_id':i,'osservazione_cieca':obs[i],'condizioni':conditions},lambda x:verification_validate(x,i,keys),i)
        return audit_rules(rules,result,labels)
    initial=verify('04_verifica_iniziale',h);write(folder/'04_verifica_iniziale.json',initial)
    # Compact audit for synthesis/refinement; full explanations remain archived.
    def compact(a):return [{**{k:v for k,v in t.items() if k!='riscontri'},'riscontri':[[u['image_id'],u['classe_catalogo'],u['stato_criterio'],u['esito'],u['spiegazione'][:350]] for u in t['riscontri']]} for t in a]
    old={t['rule_id']:t for t in h};ref=r.call(name+'/05_raffinamento','05',{'categorie':classes,'schema_riscontri':['image_id','classe_catalogo','stato_criterio','esito','spiegazione (estratto max 350 caratteri)'],'audit_iniziale':compact(initial)},lambda x:refine_validate(x,old))['regole'];write(folder/'05_raffinamento.json',ref)
    final=[dict(rule_id=t['rule_id'],condizione=t['condizione_finale'],categoria_favorita=old[t['rule_id']]['categoria_favorita'],versione_finale=t['versione_finale'],affidabilita=t['affidabilita'],eccezioni=t['eccezioni'],decisione=t['decisione']) for t in ref if t['decisione']!='scarta']; verified=verify('06_verifica_finale',final);write(folder/'06_verifica_finale.json',verified)
    s=r.call(name+'/07_sintesi','06',{'categorie':classes,'schema_riscontri':['image_id','classe_catalogo','stato_criterio','esito','spiegazione (estratto max 350 caratteri)'],'audit_finale':compact(verified)},synth_validate)['regole'].strip()+'\n'; filename='06_regole_binarie.txt' if name=='binario' else '05_regole_multiclasse.txt';txt(r.out/filename,s)
    write(folder/'08_audit_finale.json',{'task':name,'ids':ids,'classi':dict(Counter(labels[i] for i in ids)),'ipotesi':len(h),'mantenute_o_riformulate':len(final),'riscontri_iniziali':len(h)*len(ids),'riscontri_finali':len(final)*len(ids),'caratteri':len(s),'sha256_regole':sha(s.encode()),'verifica':'interna, non indipendente','sintesi':'testo derivato dalle condizioni rivalutate; non validato predittivamente'});log(r.model,name,'LIBRERIA PRONTA',len(s),'caratteri')

def run_model(args,alias,out,images,labels,audit):
    d=out/alias;d.mkdir(parents=True,exist_ok=True);r=Runner(args,MODELS[alias],d,images);obs={}
    # Never include labels, task or other images in blind calls.
    for i in sorted(images):obs[i]=r.call('01_osservazione/'+i,'01',{'image_id':i},lambda x:obs_validate(x,i),i)
    p=d/'01_osservazioni_documenti.json';write(p,list(obs.values()));obs_sha=sha(p.read_bytes());table(d/'01_osservazioni_documenti.csv',list(obs.values()));write(d/'01_audit_copertura.json',{'immagini':[dict(t,stato=obs[t['image_id']]['stato']) for t in audit],'richieste_visive_valide':40,'stati':dict(Counter(t['stato'] for t in obs.values())),'sha256_osservazioni':obs_sha,'note':'Invio JPEG verificato; non prova di lettura corretta. Nessun ritaglio aggiunto.'});log(alias,'FASE CIECA COMPLETA 40/40')
    task(r,'binario',CLASSES[2:],obs,labels);task(r,'multiclasse',CLASSES,obs,labels);require(sha(p.read_bytes())==obs_sha,'Osservazioni modificate');write(d/'COMPLETATO.json',{'modello':r.model,'time':now(),'sha256_osservazioni':obs_sha,'regole':{n:sha((d/n).read_bytes()) for n in ('05_regole_multiclasse.txt','06_regole_binarie.txt')}})

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--export',type=Path,default=H/'data/induction');ap.add_argument('--output',type=Path,default=H/'results/induction');ap.add_argument('--url',default='http://127.0.0.1:11435/api/chat');ap.add_argument('--timeout',type=int,default=1200);ap.add_argument('--tentativi',type=int,default=2);ap.add_argument('--solo',choices=['tutti',*MODELS],default='tutti');ap.add_argument('--verifica',action='store_true');args=ap.parse_args();require(args.tentativi>=1,'Tentativi deve essere >=1');images,labels,audit=verify_inputs(args.export);version=verify_server(args.url);log('PRECHECK OK: 40 JPEG originali, etichette e digest T3 verificati; Ollama',version)
    if args.verifica:return
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest={'piano_sha':sha((H/'configs/induction.json').read_bytes()),'runner_sha':sha(Path(__file__).read_bytes()),'prompt_sha':{k:sha(v.encode()) for k,v in PROMPTS.items()},'ollama_version':version,'url':args.url,'options':PLAN['options'],'think':True,'modelli':PLAN['modelli'],'immagini':audit,'note':'Adattamento locale di T3: chiamate stateless, binario e multiclasse separati, due verifiche con etichette omesse; nessuna validazione esterna.'};mp=out/'manifest.json';
        if mp.exists():require(json.loads(mp.read_text())==manifest,'Manifest incompatibile: usare nuova directory output')
        else:write(mp,manifest)
        for alias in MODELS if args.solo=='tutti' else [args.solo]:run_model(args,alias,out,images,labels,audit)
        log('Induction outputs:',out)
if __name__=='__main__':main()
