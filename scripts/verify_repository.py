"""Verify the publication package without running the experiment.

Run with --write-manifest after an intentional release edit; normal checks
never repair or silently replace a recorded hash. --draft permits missing
author metadata only while preparing an unpublished package.
"""
from pathlib import Path
import argparse,ast,hashlib,json,re,zipfile

ROOT=Path(__file__).resolve().parents[1]
EXCLUDE={'.git','__pycache__','.pytest_cache','runs','.venv','build','dist'}
SKIP={'provenance/SHA256SUMS','provenance/package_verification.json'}
def files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file()
        and not any(x in EXCLUDE or x.endswith('.egg-info') for x in p.relative_to(ROOT).parts)
        and p.relative_to(ROOT).as_posix() not in SKIP)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-manifest',action='store_true')
    parser.add_argument('--draft',action='store_true')
    args=parser.parse_args()
    checks=[]
    def check(name,ok,detail=None):checks.append({'name':name,'passed':bool(ok),'detail':detail})
    source_files=files()
    sums=ROOT/'provenance/SHA256SUMS'
    if args.write_manifest:
        sums.write_text(''.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}\n' for p in source_files))
    expected={}
    if sums.exists():
        for line in sums.read_text().splitlines():
            h,n=line.split('  ',1);expected[n]=h
    check('manifest file set matches package',set(expected)=={p.relative_to(ROOT).as_posix() for p in source_files})
    check('all recorded SHA-256 values match',all(sha(ROOT/n)==h for n,h in expected.items()))
    origin=json.loads((ROOT/'provenance/original_run.json').read_text())
    archive=ROOT/'results/thesis_results.original.zip'
    check('original full-run archive unchanged',sha(archive)==origin['original_results_archive_sha256']==
        '62caf7e61a7db7cbe9929b11e9a24db213c9b2714108d489abfdeb04bc830a48')
    with zipfile.ZipFile(archive) as z:
        check('original ZIP CRC',z.testzip() is None)
        check('original ZIP unique and safe paths',len(z.namelist())==len(set(z.namelist())) and
            all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist()))
        check('original ZIP contains2286 files',sum(not i.is_dir() for i in z.infolist())==2286)
        table_paths=[n for n in z.namelist() if n.startswith('tables/') and n.endswith('.csv')]
        check('all extracted numerical table bytes match original',all((ROOT/'results/full_run'/n).read_bytes()==z.read(n) for n in table_paths))
        for name in ['config','model_selection','pg_selection','environment','scenarios','simulation_status']:
            matching=[n for n in z.namelist() if n.startswith('manifest/'+name+'.')]
            check('original manifest '+name,all((ROOT/'results/full_run'/n).read_bytes()==z.read(n) for n in matching) and bool(matching))
    audit=json.loads((ROOT/'provenance/scientific_audit.json').read_text())
    check('recorded scientific audit96/96 (not rerun)',len(audit['checks'])==96 and all(x['passed'] for x in audit['checks']))
    mods={p.stem:p for p in (ROOT/'src/thesis').glob('*.py')}
    check('13 source modules',len(mods)==13)
    for p in mods.values():ast.parse(p.read_text())
    for rel in ['notebooks/thesis_experiments.ipynb','notebooks/thesis_experiments.smoke.ipynb',
                'notebooks/executed/thesis_experiments.kaggle.reviewed.ipynb']:
        nb=json.loads((ROOT/rel).read_text());found={};errors=0;images=0
        for c in nb['cells']:
            s=''.join(c.get('source',[]));first=s.splitlines()[0] if s else ''
            if c['cell_type']=='code' and first.startswith('%%writefile'):
                m=re.search(r'/thesis/(\w+)\.py',first)
                if m:found[m[1]]='\n'.join(s.splitlines()[1:]).rstrip()+'\n'
            for o in c.get('outputs',[]):
                errors+=o.get('output_type')=='error';images+='image/png' in o.get('data',{})
        check(rel+' all13 embedded modules match sources',set(found)==set(mods) and
            all(found[k].rstrip()==mods[k].read_text().rstrip() for k in mods))
        check(rel+' no error outputs',errors==0)
        if '/executed/' in rel:
            check('executed derivative retains14 inline figures',images==14)
            check('executed derivative disclosed',nb['metadata'].get('publication_derivative',{}).get('executed_original_preserved_privately'))
        else:
            backup=[ ''.join(c.get('source',[])) for c in nb['cells'] if "backup = KaggleBackup(RUN" in ''.join(c.get('source',[]))]
            check(rel+' remote backup disabled by default',len(backup)==1 and 'enabled=False' in backup[0])
    captions=json.loads((ROOT/'results/full_run/manifest/outputs.json').read_text())
    ids={f'{kind}{q}.{j}' for kind in ['F','T'] for q in range(1,8) for j in [1,2]}
    check('all28 planned outputs rendered',set(captions)==ids and all(captions[k]['status']=='rendered' and not captions[k]['missing_analysis'] for k in ids))
    check('field-reference caption corrected','undefined above capacity' in captions['F6.1']['caption'])
    missing_links=[]
    for p in source_files:
        if p.suffix=='.md':
            for u in re.findall(r'\]\(([^)]+)\)',p.read_text()):
                if not re.match(r'https?://|mailto:|#',u) and not (p.parent/u.split('#')[0]).exists():missing_links.append([str(p.relative_to(ROOT)),u])
    check('local Markdown links resolve',not missing_links,missing_links)
    pattern=re.compile(r'gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|KGAT_[A-Za-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----')
    flagged=[];student=[]
    for p in source_files:
        if p.suffix.lower() in {'.py','.md','.json','.ipynb','.toml','.cff','.txt','.yml'}:
            s=p.read_text()
            if pattern.search(s):flagged.append(str(p.relative_to(ROOT)))
            if any(hashlib.sha256(v.encode()).hexdigest()=='5946f176c1bfcb230628b56d0a566744612d1ece41bd7dceb509bca3fd06fb30' for v in re.findall(r'(?<!\d)\d{8}(?!\d)',s)):student.append(str(p.relative_to(ROOT)))
    check('no recognised credential strings',not flagged,flagged)
    check('no student identifier in public text',not student,student)
    check('no literature, submission, environment or private history folders',
        not any(p.relative_to(ROOT).parts[0] in {'papers','submission','notes','kaggle_output_files','.claude'} for p in source_files))
    cff=ROOT/'CITATION.cff';zen=ROOT/'.zenodo.json'
    if not args.draft:
        check('authorship metadata present',cff.is_file() and zen.is_file())
        if cff.is_file() and zen.is_file():
            meta=json.loads(zen.read_text())
            check('nonempty confirmed creators',bool(meta.get('creators')) and all(x.get('name') for x in meta['creators']))
            check('reserved release DOI correctly cited','10.5281/zenodo.24930846' in cff.read_text())
    result={'passed':sum(c['passed'] for c in checks),'total':len(checks),'draft':args.draft,
        'checks':checks,'files':len(source_files),'bytes':sum(p.stat().st_size for p in source_files),
        'scope':'Package/source/record integrity only; no scientific experiment rerun.'}
    (ROOT/'provenance/package_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f"{result['passed']}/{result['total']} checks PASS; {result['files']} files; {result['bytes']} bytes; draft={args.draft}")
    for c in checks:
        if not c['passed']:print('FAIL',c['name'],c['detail'])
    raise SystemExit(0 if result['passed']==result['total'] else 1)

if __name__=='__main__':main()
