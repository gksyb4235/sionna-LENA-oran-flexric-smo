"""Run, resume, inspect or export one disjoint V5 host queue. No model/API calls."""
import argparse, copy, gzip, hashlib, importlib.util, json, os
from pathlib import Path
import subprocess, sys, zipfile

PACKAGE=Path(__file__).resolve().parents[1]
BUNDLE=PACKAGE.parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import frozen_runner as runner
from validation_domains import assert_admissible_jobs

def load():
    manifest=runner.read(PACKAGE/'manifest.json');allocation=runner.read(PACKAGE/'allocation.json')
    if manifest['schema']!='agora-v5-distributed-replay-v1':raise ValueError('Wrong schema')
    if runner.sha(PACKAGE/'manifest.json')!=allocation['manifest_sha256']:raise ValueError('Manifest changed')
    ids=[i for p in allocation['hosts'].values() for i in p['ids']]
    if len(ids)!=len(set(ids)) or sorted(ids)!=list(range(len(manifest['jobs']))):raise ValueError('Allocation must cover every job exactly once')
    return manifest,allocation

def verify_package():
    hashes=runner.read(PACKAGE/'package_sha256.json')
    for rel,digest in hashes.items():
        p=(BUNDLE/rel).resolve()
        if not p.is_relative_to(PACKAGE) or runner.sha(p)!=digest:raise ValueError('Package changed: '+rel)

def materialize(manifest,jobs,output):
    needed={j[k] for j in jobs for k in ('trace','historical_csv')};mapping={}
    for item in manifest['input_archives']:
        if item['path'] not in needed:continue
        dest=(output/'_inputs'/item['path']).resolve()
        if not dest.is_relative_to(output/'_inputs'):raise ValueError('Unsafe input path')
        if not dest.exists():
            content=gzip.decompress((BUNDLE/item['packed']).read_bytes())
            if hashlib.sha256(content).hexdigest()!=item['sha256']:raise ValueError('Packed input mismatch')
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix('.tmp');tmp.write_bytes(content);os.replace(tmp,dest)
        if runner.sha(dest)!=item['sha256']:raise ValueError('Materialized input changed: '+str(dest))
        mapping[item['path']]=str(dest)
    result=copy.deepcopy(jobs)
    for j in result:
        for key in ('trace','historical_csv'):j[key]=mapping[j[key]]
    return result

def active(record):
    path=Path(f'/proc/{record.get("pid",-1)}/cmdline')
    try:
        current=[v.decode() for v in path.read_bytes().split(b'\0') if v]
        wanted=record['argv']
        return current==wanted or (wanted[:2]==['taskset','-c'] and current==wanted[5:])
    except (OSError,KeyError):return False

def status(jobs,output,host=None):
    container_running=False
    if host=='Server' and os.environ.get('AGORA_DOCKER')!='1':
        try:
            result=subprocess.run(['docker','inspect','--format','{{.State.Running}}',os.environ.get('AGORA_NAME','agora-v5-server')],capture_output=True,text=True)
            container_running=result.returncode==0 and result.stdout.strip()=='true'
        except FileNotFoundError:pass
    counts={};rows=[]
    for j in jobs:
        p=output/j['job_id']/'execution.json'
        record=runner.read(p) if p.exists() else {}
        state=record.get('status','not_started')
        alive=container_running if host=='Server' and os.environ.get('AGORA_DOCKER')!='1' else active(record)
        if state in ('running','launching') and not alive:state='interrupted_or_stale'
        if state=='complete' and not record.get('verification',{}).get('historical_prefix_match',False):state='prefix_mismatch'
        counts[state]=counts.get(state,0)+1
        rows.append(dict(job_id=j['job_id'],status=state))
    p=output/'host_launch.json'
    return dict(output=str(output),counts=counts,jobs=rows,launcher_running=active(runner.read(p)) if p.exists() else container_running)

def export_results(host,manifest,jobs,output,dest=None):
    output.mkdir(parents=True,exist_ok=True)
    dest=Path(dest).resolve() if dest else output.parent.parent/(PACKAGE.name+'_'+host+'.zip')
    if dest.exists():raise ValueError('Export already exists; choose a new --archive filename')
    inventory=dict(schema='agora-v5-result-export-v1',host=host,tag=PACKAGE.name,
                   manifest_sha256=runner.sha(PACKAGE/'manifest.json'),created_at=runner.now(),files={},jobs=[])
    allowed=('execution.json','launcher.log','simulation/run/cell_kpi.csv','simulation/run/ue_kpi.csv','simulation/run/parameter_changes.csv')
    temp=dest.with_name(dest.name+'.partial')
    if temp.exists():raise ValueError('An unfinished export exists: '+str(temp))
    try:
        with zipfile.ZipFile(temp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4,allowZip64=True) as z:
            for j in jobs:
                folder=output/j['job_id'];recordpath=folder/'execution.json'
                if not recordpath.exists():continue
                record=runner.read(recordpath)
                if record.get('status') in ('running','launching'):continue
                if record.get('status')=='complete' and not runner.completed(folder,record['signature']):
                    raise ValueError('Completed output hashes changed: '+j['job_id'])
                inventory['jobs'].append(dict(job_id=j['job_id'],status=record['status']))
                for name in allowed:
                    p=folder/name
                    if p.is_file():
                        rel=j['job_id']+'/'+name;inventory['files'][rel]=runner.sha(p);z.write(p,rel)
            z.writestr('export_manifest.json',json.dumps(inventory,indent=2))
        os.replace(temp,dest)
    except BaseException:
        if temp.exists():temp.unlink()
        raise
    print(json.dumps(dict(archive=str(dest),jobs=len(inventory['jobs']),files=len(inventory['files']),status='exported')))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host',choices=['PC1','PC2','PC3','PC4','Server'])
    mode=parser.add_mutually_exclusive_group(required=True)
    for name in ('launch','execute','status','preflight','dry-run','export'):mode.add_argument('--'+name,action='store_true')
    parser.add_argument('--workers',type=int)
    parser.add_argument('--memory-gib',type=float,default=8)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args()
    manifest,allocation=load();part=allocation['hosts'][args.host]
    jobs=[manifest['jobs'][i] for i in part['ids']]
    default=Path.home()/'xapp_conflict_experiments'/PACKAGE.name/'Server' if args.host=='Server' else BUNDLE/'experiment/khu/results'/PACKAGE.name/args.host
    output=(args.output or Path(os.environ.get('AGORA_OUTPUT',str(default)))).resolve()
    if args.status:print(json.dumps(status(jobs,output,args.host),indent=2));return 0
    if args.export:export_results(args.host,manifest,jobs,output,args.archive);return 0
    workers=args.workers or part['workers']
    if not 1<=workers<=part['workers'] or args.memory_gib<=0:raise ValueError('Invalid worker/memory limit')
    description=dict(host=args.host,jobs=len(jobs),workers=workers,cores_per_job=1,output=str(output),simulation_started=False)
    if args.dry_run:print(json.dumps(description,indent=2));return 0
    if os.name!='posix':raise ValueError('Run in Linux/WSL')
    if any(c.isspace() for c in str(output)):raise ValueError('ns-3 output path cannot contain spaces')
    output.mkdir(parents=True,exist_ok=True)
    import fcntl
    if args.launch:
        with (output/'.host_launch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            recordpath=output/'host_launch.json'
            if recordpath.exists() and active(runner.read(recordpath)):raise ValueError('Host launcher already running')
            command=[sys.executable,str(Path(__file__).resolve()),args.host,'--execute','--workers',str(workers),
                     '--memory-gib',str(args.memory_gib),'--output',str(output)]
            if args.retry_failed:command.append('--retry-failed')
            with (output/'host_launcher.log').open('ab',buffering=0) as log:
                child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            record=dict(**description,pid=child.pid,argv=command,started_at=runner.now())
            runner.save(recordpath,record);print(json.dumps(record,indent=2))
        return 0
    with (output/'.execute.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify_package();assert_admissible_jobs(jobs)
        if os.environ.get('AGORA_DOCKER')=='1':
            spec=importlib.util.spec_from_file_location('frozen_docker',Path('/opt/agora/deploy/rq3/entrypoint.py'))
            runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
            runtime.verify_runtime_and_caches()
        repo=Path(os.environ.get('AGORA_NS3_ROOT',str(BUNDLE))).resolve()
        cache=Path(os.environ.get('RET_CACHE_ROOT',str(repo/'experiment/khu/caches/ret_caches'))).resolve()
        slots=runner.cpu_slots(1,workers,sorted(os.sched_getaffinity(0)))
        quota=Path('/sys/fs/cgroup/cpu.max')
        if quota.exists():
            q,p=quota.read_text().split()
            if q!='max' and workers>int(q)/int(p):raise ValueError('Worker count exceeds CPU quota')
        jobs=materialize(manifest,jobs,output)
        provenance=runner.preflight(repo,BUNDLE,manifest,jobs,cache,runner.clean_env(repo))
        provenance.update(host=args.host,manifest_sha256=runner.sha(PACKAGE/'manifest.json'),
                          package_sha256=runner.sha(PACKAGE/'package_sha256.json'))
        base=hashlib.sha256(json.dumps(provenance|{'file_sha256':{}},sort_keys=True).encode()).hexdigest()
        runner.save(output/'preflight.json',dict(**description,passed=True,provenance=provenance))
        if args.preflight:print(json.dumps(dict(**description,preflight_passed=True),indent=2));return 0
        original_verify=runner.verify_output
        def verify(bundle,job,folder,code):
            v=original_verify(bundle,job,folder,code)
            try:
                import csv
                with (folder/'simulation/run/ue_kpi.csv').open(newline='') as f:
                    times={float(r['time_s']) for r in csv.DictReader(f)}
                if times!={s+.5 for s in range(900)}:v['issues'].append('incomplete_ue_seconds')
            except (OSError,ValueError,KeyError) as e:v['issues'].append(str(e))
            v['execution_verified']=not v['issues']
            return v
        runner.verify_output=verify
        os.environ['RQ3_MEMORY_LIMIT_BYTES']=str(int(args.memory_gib*1024**3))
        runner.save(output/'host_run.json',dict(**description,started_at=runner.now(),manifest_sha256=provenance['manifest_sha256']))
        launch=argparse.Namespace(start=min(part['ids']),end=max(part['ids']),retry_failed=args.retry_failed)
        return runner.run(launch,repo,BUNDLE,manifest,jobs,slots,output,cache,provenance,base)

if __name__=='__main__':
    try:raise SystemExit(main())
    except KeyboardInterrupt:raise SystemExit(130)
