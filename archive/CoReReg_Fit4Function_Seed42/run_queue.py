"""Sequential isolated GPU worker queue; automatically seal, evaluate and summarize."""
import subprocess,sys,traceback,ctypes
from src.common import *

def process_alive(pid):
    if os.name=='nt':
        h=ctypes.windll.kernel32.OpenProcess(0x1000,False,int(pid))
        if not h:return False
        code=ctypes.c_ulong();ok=ctypes.windll.kernel32.GetExitCodeProcess(h,ctypes.byref(code));ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok and code.value==259)
    try:os.kill(pid,0);return True
    except OSError:return False

def main():
    cfg=read(ROOT/'protocol.json');check_frozen(cfg)
    lock=ROOT/'.queue.lock'
    if lock.exists():
        old=read(lock)
        if process_alive(old['pid']):raise RuntimeError('Queue already running: '+str(old))
        os.replace(lock,ROOT/f"stale_queue_{old['pid']}_{int(time.time())}.json")
    if (ROOT/'worker_pid.json').exists():
        oldworker=read(ROOT/'worker_pid.json')
        if process_alive(oldworker['pid']):raise RuntimeError('Previous GPU worker is still alive; wait for its bounded chunk before resuming: '+str(oldworker))
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,json.dumps(dict(pid=os.getpid(),time=now())).encode());os.close(fd)
    # Prevent automatic system sleep while the user-authorized local queue is active.
    if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        records=[];failures=[];order=sorted(enumerate(cfg['plan']),key=lambda z:z[1]['reuse'] is None)
        for index,job in order:
            out=jobdir(job);out.mkdir(parents=True,exist_ok=True);attempt=0
            while not (out/'validation.json').exists():
                save(ROOT/'queue_status.json',dict(status='RUNNING',completed=len(records),total=35,active=job,index=index,time=now(),manager_pid=os.getpid()))
                print('START',index,job,flush=True)
                with (out/'worker.log').open('a',encoding='utf-8') as log:
                    p=subprocess.Popen([sys.executable,'-u',str(ROOT/'worker.py'),'--index',str(index)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    save(ROOT/'worker_pid.json',dict(pid=p.pid,manager_pid=os.getpid(),job=job,time=now()))
                    try:code=p.wait(timeout=cfg['resources']['max_worker_wall_seconds'])
                    except subprocess.TimeoutExpired:p.kill();p.wait();code=124
                if code==75:continue # bounded chunk ended at a saved epoch
                if code==0 and (out/'validation.json').exists():break
                attempt+=1
                err=dict(job=job,attempt=attempt,returncode=code,time=now(),log=str(out/'worker.log'))
                with (ROOT/'queue_exceptions.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(err)+'\n')
                if attempt>=cfg['resources']['max_failed_attempts_per_job']:failures.append(err);break
            if not (out/'validation.json').exists():continue
            r=read(out/'validation.json');assert sha(r['checkpoint'])==r['checkpoint_sha256'];assert r['protocol_sha256']==sha(ROOT/'protocol.json')
            records.append(r);pd.DataFrame(records).to_csv(ROOT/'validation_per_seed.csv',index=False)
            save(ROOT/'queue_status.json',dict(status='RUNNING',completed=len(records),total=35,failed=len(failures),last=job,time=now(),manager_pid=os.getpid()))
            print('PROGRESS',len(records),'/35',flush=True)
        if failures:
            save(ROOT/'queue_status.json',dict(status='INCOMPLETE_ERRORS',completed=len(records),failures=failures,time=now(),test_evaluated=False));return 2
        assert len(records)==35;check_frozen(cfg)
        seal=ROOT/'checkpoint_seal.json'
        if not seal.exists():save(seal,dict(time=now(),protocol_sha256=sha(ROOT/'protocol.json'),cells=35,records=records,test_evaluated=False))
        else:assert read(seal)['protocol_sha256']==sha(ROOT/'protocol.json')
        save(ROOT/'training_complete.json',dict(time=now(),cells=35,reused=sum(r['reused'] for r in records),seal_sha256=sha(seal)))
        subprocess.run([sys.executable,'-u',str(ROOT/'evaluate_and_analyze.py')],cwd=ROOT,check=True)
        save(ROOT/'queue_status.json',dict(status='COMPLETE',completed=35,total=35,time=now(),report=str(ROOT/'FINAL_REPORT.md')))
    except Exception:
        save(ROOT/'manager_exception.json',dict(time=now(),traceback=traceback.format_exc()));raise
    finally:
        if lock.exists():lock.unlink()
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    return 0
if __name__=='__main__':raise SystemExit(main())
