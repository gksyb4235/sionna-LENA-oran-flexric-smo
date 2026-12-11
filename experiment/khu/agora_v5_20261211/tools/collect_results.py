"""Verify exported host ZIPs and map actual KPIs back to all 1,008 evaluations."""
import argparse, csv, hashlib, json, math, os, shutil, tempfile, zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import numpy as np
from core import score
from observe import extract
from run_bundle import PACKAGE, load, runner

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def import_archive(path,destination,manifest,allocation):
    digest=runner.sha(path);record=destination/'_imports'/(digest+'.json')
    if record.exists():return runner.read(record)
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or 'export_manifest.json' not in names:raise ValueError('Invalid ZIP members')
        meta=json.loads(z.read('export_manifest.json'))
        host=meta['host']
        if meta['schema']!='agora-v5-result-export-v1' or meta['manifest_sha256']!=runner.sha(PACKAGE/'manifest.json'):
            raise ValueError('Export belongs to a different experiment')
        if host not in allocation['hosts']:raise ValueError('Unknown host')
        allowed={manifest['jobs'][i]['job_id'] for i in allocation['hosts'][host]['ids']}
        declared={j['job_id'] for j in meta['jobs']}
        if len(declared)!=len(meta['jobs']) or not declared<=allowed:raise ValueError('Duplicate or wrong-host jobs')
        if set(names)!={'export_manifest.json',*meta['files']}:raise ValueError('Undeclared ZIP files')
        for name in meta['files']:
            p=PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or '\\' in name or not p.parts or p.parts[0] not in declared:
                raise ValueError('Unsafe ZIP path: '+name)
        # Verify every member before making any imported job visible.
        destination.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='_import_',dir=destination) as temporary:
            staging=Path(temporary)
            for name,expected in meta['files'].items():
                target=staging/name;target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as source,target.open('wb') as output:shutil.copyfileobj(source,output)
                if runner.sha(target)!=expected:raise ValueError('Corrupt export member: '+name)
            for jid in sorted(declared):
                source=staging/jid
                execution=runner.read(source/'execution.json')
                provenance=execution.get('provenance',{})
                if (execution.get('job_id')!=jid or provenance.get('manifest_sha256')!=meta['manifest_sha256']
                    or provenance.get('host')!=host or provenance.get('backend_source_sha256')!=manifest['backend_source_sha256']
                    or provenance.get('package_sha256')!=runner.sha(PACKAGE/'package_sha256.json')):
                    raise ValueError('Wrong execution identity: '+jid)
                target=destination/host/jid
                if target.exists():
                    current=runner.read(target/'execution.json')
                    expected={k[len(jid)+1:]:v for k,v in meta['files'].items() if k.startswith(jid+'/')}
                    if all((target/k).is_file() and runner.sha(target/k)==v for k,v in expected.items()):continue
                    if current.get('status')=='complete':raise ValueError('Conflicting completed output; retained original: '+jid)
                    archive=destination/host/'_attempts'/(jid+'_'+digest[:12])
                    archive.parent.mkdir(parents=True,exist_ok=True)
                    if archive.exists():raise ValueError('Attempt archive already exists')
                    target.rename(archive)
                target.parent.mkdir(parents=True,exist_ok=True);source.rename(target)
    imported=dict(archive=str(path),sha256=digest,host=host,jobs=len(meta['jobs']),imported_at=runner.now())
    runner.save(record,imported);return imported

def summarize(manifest,collected,summary):
    summary.mkdir(parents=True,exist_ok=True)
    observations={};job_status=[]
    for job in manifest['jobs']:
        folder=collected/job['host']/job['job_id'];path=folder/'execution.json'
        record=runner.read(path) if path.exists() else {}
        state=record.get('status','missing');issues=[];obs=None
        if state=='complete':
            verification=record.get('verification',{})
            hashes=verification.get('output_sha256',{})
            if not verification.get('execution_verified') or not hashes or not runner.completed(folder,record.get('signature')):
                state='invalid_output';issues.append('Output verification or hashes failed')
            elif not verification.get('historical_prefix_match',False):
                state='prefix_mismatch';issues.append('0–180 s historical cell observations differ')
            else:
                try:
                    diag={}
                    kpis,valid,controls=extract(folder/'simulation/run',180,job['horizon_minutes'],
                        timing='slotwise',expected_controls=job['effective_controls'],diagnostics=diag)
                    if not valid.all():
                        state='incomplete_kpis';issues=diag['issues']
                    else:obs=(kpis,controls)
                except (ValueError,KeyError,OSError) as e:state='invalid_observations';issues.append(str(e))
        observations[job['job_id']]=(state,obs,issues)
        job_status.append(dict(job_id=job['job_id'],host=job['host'],condition_id=job['condition_id'],status=state,
                              issues=json.dumps(issues,ensure_ascii=False),source=job['source'],horizon_slots=job['horizon_minutes']))
    jobs={j['job_id']:j for j in manifest['jobs']};rows=[];details=[]
    pstd=np.asarray(manifest['p_std'],dtype=np.float32)
    for e in manifest['evaluations']:
        job=jobs[e['job_id']];state,obs,issues=observations[e['job_id']]
        row={k:e[k] for k in ('evaluation_id','condition_id','method','job_id','intent_pair','strength','horizon_slots','source')}
        row.update(host=job['host'],status=state,predicted_U=e['predicted_U'],predicted_C=e['predicted_C'],
            observed_U=None,observed_C=None,observed_slot_C=None,all_guards_satisfied=None,objectives_and_guards_satisfied=None,
            D=e['D'],U_prediction_minus_actual=None)
        if obs is not None:
            kpis,controls=obs
            m=score(kpis,controls,e['intent'],np.tile(e['original_controls'],(e['horizon_slots'],1)),pstd,0)
            if abs(m['D']-e['D'])>1e-7:raise ValueError('Control distance differs from frozen plan')
            all_guards=all(g['entire_horizon_satisfied'] for g in m['guards'])
            row.update(observed_U=m['U'],observed_C=m['C'],observed_slot_C=m['slot_C'],all_guards_satisfied=all_guards,
                       objectives_and_guards_satisfied=all_guards and all(g['satisfied'] for g in m['goals']),
                       U_prediction_minus_actual=e['predicted_U']-m['U'])
            m.pop('robust_feasible',None)
            details.append(dict(evaluation_id=e['evaluation_id'],job_id=e['job_id'],metrics=m,observed_kpis=kpis.tolist()))
        rows.append(row)
    usable={m:{r['condition_id'] for r in rows if r['method']==m and r['observed_U'] is not None} for m in {e['method'] for e in manifest['evaluations']}}
    common=set.intersection(*usable.values())
    def metrics(subset):
        ok=[r for r in subset if r['observed_U'] is not None]
        return dict(expected=len(subset),observed=len(ok),missing_or_invalid=len(subset)-len(ok),
            mean_U=float(np.mean([r['observed_U'] for r in ok])) if ok else None,
            mean_C=float(np.mean([r['observed_C'] for r in ok])) if ok else None,
            all_guards=sum(r['all_guards_satisfied'] for r in ok),goals_and_guards=sum(r['objectives_and_guards_satisfied'] for r in ok))
    report=dict(manifest_sha256=runner.sha(PACKAGE/'manifest.json'),expected_jobs=len(jobs),expected_results=len(rows),
        actual_job_status=dict(Counter(j['status'] for j in job_status)),actual_result_status=dict(Counter(r['status'] for r in rows)),
        common_complete_conditions=len(common),complete=len(common)==168,
        methods={m:dict(available=metrics([r for r in rows if r['method']==m]),
                       paired_common=metrics([r for r in rows if r['method']==m and r['condition_id'] in common])) for m in sorted(usable)},
        notes=['Missing/failed/prefix-mismatched KPIs stay blank; they are not imputed as zero or removed from the expected denominator.',
               'Partial available means have unequal subsets. Use paired_common for interim comparison and all 168 conditions for final comparison.',
               'The canonical EE definition matches the frozen GNN score (power proxy from TxP); actual energy accounting is a separate metric.',
               'Raw counts are unique jobs; method counts include legitimate reuse of identical schedules.'])
    write_csv(summary/'actual_predictions.csv',rows);write_csv(summary/'job_status.csv',job_status)
    runner.save(summary/'actual_summary.json',report)
    runner.save(summary/'actual_metrics.json',details)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--incoming',type=Path,required=True);p.add_argument('--collected',type=Path,required=True)
    p.add_argument('--summary',type=Path,required=True);args=p.parse_args()
    manifest,allocation=load();args.incoming.mkdir(parents=True,exist_ok=True)
    imports=[import_archive(z,args.collected,manifest,allocation) for z in sorted(args.incoming.glob('*.zip'))]
    report=summarize(manifest,args.collected,args.summary)
    print(json.dumps(dict(imported_archives=len(imports),expected_results=report['expected_results'],
        jobs=report['actual_job_status'],results=report['actual_result_status'],common_complete_conditions=report['common_complete_conditions']),indent=2))

if __name__=='__main__':main()
