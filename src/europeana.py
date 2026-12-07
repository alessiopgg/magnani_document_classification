#!/usr/bin/env python3
"""Costruisce un dataset verificabile di immagini e metadati Europeana 1011.

Dipendenze: solo Python standard library (3.10+).
La label originale non e' automaticamente una Gold Ground Truth.
"""
from __future__ import annotations

import argparse
import base64
import collections
import csv
import hashlib
import json
import logging
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from urllib.parse import quote

XML_URL = 'https://download.europeana.eu/download/XML/1011.zip'
EUROPEANA_PREFIX = 'https://www.europeana.eu/it/item/1011/'
RDF_ABOUT = '{http://www.w3.org/1999/02/22-rdf-syntax-ns#}about'
RDF_RESOURCE = '{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource'
DC = 'http://purl.org/dc/elements/1.1/'
DCT = 'http://purl.org/dc/terms/'
EDM = 'http://www.europeana.eu/schemas/edm/'
IMG_EXT = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'}
ID_PATTERN = re.compile(r'(?:preview[_/-]?id[_=/-]?|preview_id_)(\d+)', re.I)
# I file locali di Pescia terminano normalmente con preview_id_<ID>_1.jpg.
FALLBACK_ID = re.compile(r'(?:^|[_-])id[_=-]?(\d+)(?:[_-]|$)', re.I)

FIELDS = [
    'dataset_id', 'europeana_record_id', 'attachment_id', 'europeana_url',
    'edm_type', 'dc_format_originale', 'categoria_normalizzata', 'livello_etichetta',
    'verifica_etichetta', 'dc_date', 'dc_title', 'dc_description',
    'dc_creator', 'dc_subject', 'dc_identifier', 'dc_relation',
    'dcterms_spatial', 'dcterms_temporal', 'edm_isShownBy', 'edm_object',
    'edm_isShownAt', 'edm_rights', 'edm_dataProvider', 'edm_provider',
    'origine_metadati', 'xml_source', 'xml_sha256', 'xml_parse_error',
    'immagine_path', 'immagine_sha256', 'num_immagini_associate', 'join_status'
]


def clean(value: str) -> str:
    return re.sub(r'\s+', ' ', value or '').strip()


def label_category(raw: str) -> tuple[str, str]:
    s = clean(raw).casefold()
    if s == 'lettera': return 'Lettera', 'genere_documentario'
    if s == 'fattura': return 'Fattura', 'genere_documentario'
    if s == 'monografia': return 'Monografia', 'genere_documentario'
    if s == 'inventario e stima': return 'Inventario e Stima', 'genere_documentario'
    if s.startswith('fascicolo immobili'): return 'Fascicolo Immobili', 'contenitore_archivistico'
    if s.startswith('fascicolo cause'): return 'Fascicolo Cause', 'contenitore_archivistico'
    if s.startswith('coperta'): return 'Coperta', 'parte_fisica'
    if s == 'test lucense': return 'Test Lucense', 'da_approfondire'
    return ('', 'mancante' if not s else 'non_mappato')


def localname(tag: str) -> str:
    return tag.rsplit('}', 1)[-1]


def texts_in(root: ET.Element, namespace: str, name: str) -> str:
    """Preserva valori multipli ma rimuove ripetizioni identiche."""
    out, seen = [], set()
    tag = '{%s}%s' % (namespace, name)
    for el in root.iter(tag):
        v = clean(' '.join(el.itertext())) or clean(el.attrib.get(RDF_RESOURCE, ''))
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return ' | '.join(out)


def rdf_url(root: ET.Element, namespace: str, name: str) -> str:
    tag = '{%s}%s' % (namespace, name)
    for el in root.iter(tag):
        v = clean(el.attrib.get(RDF_RESOURCE, '') or ''.join(el.itertext()))
        if v.startswith(('https://', 'http://')):
            return v
    return ''


def get_id(s: str) -> str:
    m = ID_PATTERN.search(s)
    if m: return m.group(1)
    m = FALLBACK_ID.search(s)
    return m.group(1) if m else ''




def format_values(node: ET.Element) -> list[str]:
    """Prende valori distinti di dc:format senza mescolare Proxy europeana e provider."""
    out = []
    for elem in node.iter('{%s}format' % DC):
        value = clean(' '.join(elem.itertext())) or clean(elem.get(RDF_RESOURCE, ''))
        if value and value not in out:
            out.append(value)
    return out


def metadata_score(node: ET.Element) -> tuple:
    """Privilegia le descrizioni del fornitore rispetto agli arricchimenti Europeana.

    L'EDM puo' avere sia una Proxy del fornitore con 'Lettera', sia una proxy
    Europeana con un URI di vocabolario associato alla medesima risorsa.
    """
    values = format_values(node)
    known_human = any(label_category(v)[0] for v in values)
    literal = any(not v.startswith(('http://','https://')) for v in values)
    flag = texts_in(node, EDM, 'europeanaProxy').casefold()
    return (
        int(known_human),
        int(literal),
        int(flag == 'false'),
        int(localname(node.tag) == 'ProvidedCHO'),
        int(bool(texts_in(node, DC, 'date'))),
    )


def original_format(candidates: list[ET.Element], src: ET.Element) -> str:
    """Mantiene la dicitura archivistica originale; URI solo come fallback."""
    ordered = sorted(candidates, key=metadata_score, reverse=True)
    for node in ordered:
        vals = format_values(node)
        human = [v for v in vals if label_category(v)[0]]
        if human:
            return ' | '.join(human)
    for node in ordered:
        vals = [v for v in format_values(node) if not v.startswith(('http://','https://'))]
        if vals:
            return ' | '.join(vals)
    return texts_in(src, DC, 'format')

def slug_for_xml(member: str) -> str:
    stem = Path(member).stem
    return stem[6:] if stem.startswith('1011__') else stem

def slug_from_image(filename: str) -> str:
    stem = Path(filename).stem
    if not stem.startswith('1011__'): return ''
    stem = stem[6:]
    # Le immagini archiviate portano un indice di acquisizione _1, _2, ...
    return re.sub(r'(preview_id_\d+)_\d+$', r'\1', stem)


def raw_record(data: bytes, filename: str) -> dict:
    slug = slug_for_xml(filename)
    r = {f: '' for f in FIELDS}
    r.update(dataset_id='1011', europeana_record_id=slug,
             attachment_id=get_id(filename),
             europeana_url=EUROPEANA_PREFIX + quote(slug, safe='_:.-'),
             origine_metadati='Dump RDF/XML Europeana collezione 1011',
             verifica_etichetta='da_verificare', xml_source=filename,
             xml_sha256=hashlib.sha256(data).hexdigest())
    try:
        root = ET.fromstring(data)
        # In alcuni dump i campi sono in ProvidedCHO; in altri nelle Proxy EDM.
        # Evitiamo di raccogliere insieme i dati delle proxy europeane ed originali
        # preferendo l'entita' che ospita dc:format.
        candidates = [el for el in root.iter() if localname(el.tag) in ('ProvidedCHO', 'Proxy')]
        if candidates:
            src = max(candidates, key=metadata_score)
        else:
            src = root
        r['dc_format_originale'] = original_format(candidates or [root], src)
        for name, ns, element in [
            ('dc_date', DC, 'date'),
            ('dc_title', DC, 'title'), ('dc_description', DC, 'description'),
            ('dc_creator', DC, 'creator'), ('dc_subject', DC, 'subject'),
            ('dc_identifier', DC, 'identifier'), ('dc_relation', DC, 'relation'),
            ('dcterms_spatial', DCT, 'spatial'), ('dcterms_temporal', DCT, 'temporal'),
            ('edm_type', EDM, 'type'),
        ]:
            r[name] = texts_in(src, ns, element) or texts_in(root, ns, element)
        for name, ns, element in [
            ('edm_isShownBy', EDM, 'isShownBy'), ('edm_object', EDM, 'object'),
            ('edm_isShownAt', EDM, 'isShownAt'), ('edm_rights', EDM, 'rights'),
            ('edm_dataProvider', EDM, 'dataProvider'), ('edm_provider', EDM, 'provider'),
        ]:
            r[name] = rdf_url(root, ns, element) if element in ('isShownBy', 'object', 'isShownAt', 'rights') else texts_in(root, ns, element)
        if not r['attachment_id']:
            for el in root.iter():
                for v in (el.attrib.get(RDF_ABOUT, ''), el.attrib.get(RDF_RESOURCE, ''), ''.join(el.itertext())[:300]):
                    match = ID_PATTERN.search(v)
                    if match:
                        r['attachment_id'] = match.group(1)
                        break
                if r['attachment_id']: break
        r['categoria_normalizzata'], r['livello_etichetta'] = label_category(r['dc_format_originale'])
    except ET.ParseError as ex:
        r['xml_parse_error'] = str(ex)
    return r


def download(url: str, target: Path, verify_zip=False) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + '.part')
    req = urllib.request.Request(url, headers={'User-Agent': 'PesciaResearchDataset/1.0 (academic metadata reuse)'})
    try:
        with urllib.request.urlopen(req, timeout=80) as response, tmp.open('wb') as f:
            shutil.copyfileobj(response, f)
        if verify_zip and not zipfile.is_zipfile(tmp):
            raise ValueError('Il download non e\' un archivio ZIP valido')
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def load_xml(args, out: Path) -> list[dict]:
    records = []
    if args.xml_dir:
        src = Path(args.xml_dir)
        if not src.is_dir(): raise FileNotFoundError(f'Directory XML inesistente: {src}')
        paths = sorted(src.rglob('*.xml'))
        if not paths: raise RuntimeError('Nessun XML trovato nella directory')
        for i, p in enumerate(paths):
            records.append(raw_record(p.read_bytes(), str(p.relative_to(src))))
            if (i + 1) % 1000 == 0: print(f'  XML: {i+1}/{len(paths)}')
    else:
        src = Path(args.xml_zip) if args.xml_zip else out / '1011.zip'
        if not src.is_file():
            print(f'Scarico XML da {XML_URL}')
            download(XML_URL, src, verify_zip=True)
        if not zipfile.is_zipfile(src): raise ValueError(f'ZIP non valido: {src}')
        with zipfile.ZipFile(src) as z:
            members = [m for m in z.namelist() if m.lower().endswith('.xml') and not m.endswith('/')]
            for i, name in enumerate(members):
                records.append(raw_record(z.read(name), name))
                if (i+1) % 1000 == 0: print(f'  XML: {i+1}/{len(members)}')
    return records


def import_sample_from_html(path: Path, images_dir: Path) -> int:
    """Recupera esclusivamente le 10 immagini reali incorporate nel viewer fornito."""
    source = path.read_text(encoding='utf-8')
    marker = 'const DATA='
    if marker not in source: raise ValueError('DATA non trovato nell\'HTML')
    info, _ = json.JSONDecoder().raw_decode(source[source.index(marker)+len(marker):])
    images_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for doc in info.get('docs', []):
        val = doc.get('image', '')
        if not val.startswith('data:image/jpeg;base64,'): continue
        payload = base64.b64decode(val.partition(',')[2])
        dest = images_dir / Path(doc['imageName']).name
        dest.write_bytes(payload)
        n += 1
    return n


def scan_images(folder: Path, out: Path) -> tuple[list[dict],dict]:
    imgs = []
    by_id = collections.defaultdict(list)
    if not folder.is_dir():
        return imgs, by_id
    for p in sorted(folder.rglob('*')):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            try:
                path_value=str(p.resolve().relative_to(out.resolve()))
            except ValueError:
                path_value=str(p.resolve())
            row = {'attachment_id':get_id(p.name), 'immagine_path':path_value, 'immagine_sha256':''}
            imgs.append(row)
            if row['attachment_id']: by_id[row['attachment_id']].append(row)
    return imgs, by_id


def remote_images(records: list[dict], imgdir: Path, max_count: int) -> int:
    """Download opzionale. max_count=0: tutti. URLs solo da campi del dump.

    Attenzione: i diritti delle immagini rimangono quelli specificati nei record.
    """
    imgdir.mkdir(parents=True, exist_ok=True)
    n = 0
    for r in records:
        if r['edm_type'].upper() != 'TEXT': continue
        attachment_id = r['attachment_id']
        if not attachment_id: continue
        url = r['edm_isShownBy'] or r['edm_object']
        if not url.startswith(('https://', 'http://')): continue
        dest = imgdir / f'1011_preview_id_{attachment_id}.jpg'
        if dest.exists(): continue
        if max_count > 0 and n >= max_count: break
        try:
            req = urllib.request.Request(url, headers={'User-Agent':'Mozilla/5.0 (academic research)'} )
            with urllib.request.urlopen(req, timeout=45) as resp:
                content_type = resp.headers.get('Content-Type', '').lower()
                data = resp.read(40*1024*1024+1)
            if len(data)>40*1024*1024 or not (content_type.startswith('image/') or data.startswith((b'\xff\xd8', b'\x89PNG'))):
                raise ValueError('La risposta non sembra una immagine valida')
            if data.startswith(b'\x89PNG'): dest=dest.with_suffix('.png')
            dest.write_bytes(data)
            n+=1
            if n % 10 == 0: print(f'  Immagini scaricate: {n}')
            time.sleep(.25)
        except (OSError, urllib.error.URLError, ValueError) as ex:
            print(f'  WARN: {attachment_id}: {ex}', file=sys.stderr)
    return n


def save_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore', delimiter=',')
        w.writeheader()
        w.writerows(rows)




def canonical_image(candidates: list[dict]) -> dict | None:
    """Seleziona un file originale in modo riproducibile; NON presume contenuti identici."""
    if not candidates:
        return None
    def priority(row):
        path = Path(row['immagine_path'])
        norm = str(path).lower().replace('\\','/')
        # De-prioritize trasformazioni sperimentali, copie ritagliate o preprocessate.
        bad_words = ('deslant', 'benchmark_', 'rotated', 'corretto',
                     'processed', 'augmented', 'crop', 'ritaglio', 'output')
        penalty = int(any(word in norm for word in bad_words))
        standard = int(not path.stem.lower().startswith('1011__https___archiviomagnani_'))
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        depth = len(path.parts)
        return (penalty, standard, depth, -size, norm)
    return min(candidates, key=priority)


def duplicate_audit(by_id: dict, args, out: Path) -> list[dict]:
    """Scrive tutte le copie e rileva uguaglianza byte-per-byte se richiesto."""
    rows = []
    for aid, candidates in sorted(by_id.items()):
        if len(candidates) < 2:
            continue
        selected = canonical_image(candidates)
        sizes = []
        for img in candidates:
            try: sizes.append(Path(img['immagine_path']).stat().st_size)
            except OSError: sizes.append(None)
        hashes = []
        if args.hash_duplicates:
            for img in candidates:
                try: hashes.append(hashlib.sha256(Path(img['immagine_path']).read_bytes()).hexdigest())
                except OSError: hashes.append('ERRORE_LETTURA')
        identical = ('si' if hashes and len(set(hashes))==1 else
                     'no' if hashes else 'non_verificato')
        for img, size, i in zip(candidates, sizes, range(len(candidates))):
            rows.append({
                'attachment_id':aid,
                'num_file':len(candidates),
                'immagine_path':img['immagine_path'],
                'bytes':size,
                'immagine_canonica': 'si' if img is selected else 'no',
                'sha256':hashes[i] if hashes else '',
                'copie_identiche':identical,
            })
    save_csv(out / 'audit_duplicati_immagini.csv', rows,
             ['attachment_id','num_file','immagine_path','bytes',
              'immagine_canonica','sha256','copie_identiche'])
    return rows

def execute(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.viewer_html:
        target = Path(args.images_dir) if args.images_dir else out / 'immagini_campione'
        n = import_sample_from_html(Path(args.viewer_html), target)
        print(f'Immagini reali estratte dall\'HTML: {n}, directory: {target}')
    else:
        target = Path(args.images_dir) if args.images_dir else out / 'immagini'
    imgs, by_id = scan_images(target, out)
    print(f'File immagine individuati: {len(imgs)}')
    if not args.only_images:
        records = load_xml(args, out)
        if args.download_images:
            n = remote_images(records, target, args.max_download)
            print(f'Immagini aggiuntive scaricate: {n}')
            imgs, by_id = scan_images(target, out)
    else:
        records = []
    metadata_by_id = collections.defaultdict(list)
    for r in records:
        if r['attachment_id']: metadata_by_id[r['attachment_id']].append(r)
    audit_rows = duplicate_audit(by_id, args, out)
    outrecords=[]
    for r in records:
        linked = by_id.get(r['attachment_id'], []) if r['attachment_id'] else []
        chosen = canonical_image(linked)
        row=r.copy()
        row['num_immagini_associate']=len(linked)
        row['immagine_path']=chosen['immagine_path'] if chosen else ''
        row['join_status']= ('id_non_estratto' if not r['attachment_id'] else
                            'nessuna_immagine' if not linked else
                            'id_xml_duplicato' if len(metadata_by_id[r['attachment_id']])>1 else
                            'abbinato_canonizzato_da_duplicati' if len(linked)>1 else
                            'abbinato')
        outrecords.append(row)
    outimgs=[]
    for img in imgs:
        matches=metadata_by_id.get(img['attachment_id'], [])
        if len(matches)==1:
            row={**matches[0], **img}
            row['join_status']='abbinato' if len(by_id[img['attachment_id']])==1 else 'piu_immagini_stesso_id'
        else:
            row={f:'' for f in FIELDS}
            row.update(img)
            slug=slug_from_image(Path(img['immagine_path']).name)
            if slug:
                row['dataset_id']='1011'
                row['europeana_record_id']=slug
                row['europeana_url']=EUROPEANA_PREFIX + quote(slug, safe='_:.-')
            row['verifica_etichetta']='da_verificare'
            row['join_status']= ('id_immagine_non_estratto' if not img['attachment_id'] else
                                'metadati_non_disponibili' if not matches else 'id_xml_duplicato')
        outimgs.append(row)
    textrows=[r for r in outrecords if r['edm_type'].upper() == 'TEXT']
    save_csv(out / 'record_europeana_1011.csv', outrecords, FIELDS)
    save_csv(out / 'dataset_text.csv', textrows, FIELDS)
    save_csv(out / 'dataset_immagini.csv', outimgs, FIELDS)
    # Dataset finale: un record per ID TESTUALE con immagine disponibile,
    # senza copie multiple o immagini derivate dagli esperimenti.
    canon=[r for r in textrows if r['join_status'] in ('abbinato','abbinato_canonizzato_da_duplicati')]
    save_csv(out / 'dataset_pescia.csv', canon, FIELDS)
    problems=[r for r in outrecords if r['edm_type'].upper()=='TEXT' and (
        r['join_status'] not in ('abbinato','abbinato_canonizzato_da_duplicati')
        or r['xml_parse_error'] or not r['categoria_normalizzata'])]
    save_csv(out / 'da_controllare.csv', problems, FIELDS)
    # Esclude dal dataset finale le immagini derivate/sperimentali non riconoscibili
    # e i record IMAGE non pertinenti al corpus di documenti testuali.
    extra=[r for r in outimgs if r['join_status'] not in ('abbinato','piu_immagini_stesso_id')]
    save_csv(out / 'immagini_fuori_dataset.csv', extra, FIELDS)
    labelcnt=collections.Counter(r['dc_format_originale'] for r in textrows)
    normcnt=collections.Counter(r['categoria_normalizzata'] for r in textrows)
    labels=[]
    for label,n in sorted(labelcnt.items(), key=lambda kv:(-kv[1], kv[0])):
        c,l = label_category(label)
        labels.append(dict(dc_format_originale=label, categoria_normalizzata=c, livello_etichetta=l, record=n))
    save_csv(out / 'etichette_originali.csv', labels, ['dc_format_originale','categoria_normalizzata','livello_etichetta','record'])
    summary = {
        'collezione':'Europeana 1011 — Archivio Magnani, Museo della Carta di Pescia',
        'record_xml':len(records), 'record_TEXT':len(textrows),
        'record_IMAGE':sum(r['edm_type'].upper()=='IMAGE' for r in records),
        'altri_tipologie':sum(r['edm_type'].upper() not in ('TEXT','IMAGE') for r in records),
        'file_immagine':len(imgs),
        'record_XML_con_immagine_univoca':sum(r['join_status']=='abbinato' for r in outrecords),
        'record_XML_con_duplicati_canonizzati':sum(r['join_status']=='abbinato_canonizzato_da_duplicati' for r in outrecords),
        'record_TEXT_con_immagine':len(canon),
        'id_immagini_distinti':len(by_id),
        'file_duplicati_da_verificare':len(audit_rows),
        'record_XML_senza_immagine':sum(r['join_status']=='nessuna_immagine' for r in outrecords),
        'immagini_senza_metadata':sum(r['join_status']=='metadati_non_disponibili' for r in outimgs),
        'file_immagine_senza_id':sum(not r['attachment_id'] for r in imgs),
        'XML_non_legibili':sum(bool(r['xml_parse_error']) for r in records),
        'etichette_originali_distinte':len(labelcnt),
        'distribuzione_categorie':dict(normcnt),
        'join_status_XML':dict(collections.Counter(r['join_status'] for r in outrecords)),
        'join_status_immagini':dict(collections.Counter(r['join_status'] for r in outimgs)),
        'dc_format_ancora_come_uri':sum(r['dc_format_originale'].startswith(('https://','http://')) for r in textrows),
        'etichette_testuali_non_mappate':sum(not r['categoria_normalizzata'] for r in textrows),
        'note':['Le etichette di dc:format sono metadati archivistici non Gold Ground Truth.',
                'Un record Europeana puo\' descrivere una singola scansione oppure un contenitore archivistico.',
                'Split train/test per documento o fascicolo, dopo validazione dell\'unita\' archivistica.',
                'Controllare i diritti delle immagini (edm:rights) prima della distribuzione.']
    }
    (out / 'riepilogo.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n--- RIEPILOGO ---')
    for k in ['record_xml','record_TEXT','record_IMAGE','file_immagine','record_XML_con_immagine_univoca','record_XML_senza_immagine','immagini_senza_metadata','etichette_originali_distinte']:
        print(f'{k}: {summary[k]}')
    print(f'\nRisultati: {out.resolve()}')


def main():
    parser=argparse.ArgumentParser(description='Unisce XML Europeana 1011 e immagini archivio Magnani in CSV verificabili')
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--xml-zip',help='1011.zip gia\' scaricato; se omesso, scarica dal sito ufficiale')
    source.add_argument('--xml-dir',help='Directory XML estratti, anche con sottocartelle')
    parser.add_argument('--images-dir',help='Directory immagini gia\' scaricate, es. E:\\europeana_images')
    parser.add_argument('--viewer-html',help='Facoltativo: estrae 10 JPG dal visualizzatore fornito')
    parser.add_argument('--only-images',action='store_true',help='Costruisci anteprima dalle immagini senza XML (label vuote)')
    parser.add_argument('--download-images',action='store_true',help='Scarica dai link negli XML le immagini mancanti')
    parser.add_argument('--max-download',type=int,default=20,help='Numero max immagini scaricate automaticamente (0=tutte, default 20)')
    parser.add_argument('--hash-duplicates', action='store_true',
                        help='Calcola SHA256 dei 2+ file per ID e verifica se i duplicati sono identici (piu lento)')
    parser.add_argument('--out',default='dataset_pescia',help='Cartella di output')
    args=parser.parse_args()
    if args.only_images and (args.download_images or args.xml_zip or args.xml_dir):
        parser.error('--only-images non compatibile con --download-images / --xml-zip / --xml-dir')
    execute(args)

if __name__ == '__main__':
    main()
