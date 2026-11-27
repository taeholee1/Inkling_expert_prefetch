"""Run the original hidden asserts in an isolated, syscall-filtered Linux subprocess."""
import contextlib
import ctypes
import errno
import importlib
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

def worker():
    task,code=json.load(sys.stdin)
    for module in ('array bisect calendar cmath collections collections.abc copy dataclasses datetime decimal fractions functools heapq itertools math operator queue random re statistics string sys typing unicodedata').split():
        importlib.import_module(module)
    lib=ctypes.CDLL('libseccomp.so.2')
    lib.seccomp_init.argtypes=[ctypes.c_uint32];lib.seccomp_init.restype=ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    lib.seccomp_load.argtypes=[ctypes.c_void_p]
    ctx=lib.seccomp_init(0x50000|errno.EPERM)
    assert ctx
    for name in 'read write close brk mmap munmap mremap mprotect madvise futex clock_gettime getrandom rt_sigreturn rt_sigprocmask exit exit_group fstat lseek getpid gettid'.split():
        nr=lib.seccomp_syscall_resolve_name(name.encode())
        assert nr>=0 and lib.seccomp_rule_add(ctx,0x7fff0000,nr,0)==0
    resource.setrlimit(resource.RLIMIT_CPU,(2,3))
    resource.setrlimit(resource.RLIMIT_AS,(256<<20,256<<20))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    assert lib.seccomp_load(ctx)==0
    output=sys.stdout
    try:
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            env={'__name__':'__solution__'}
            exec(compile(code,'<solution>','exec'),env)
            test_env=dict(env)
            for stmt in task['test_imports']+task['tests']:
                exec(compile(stmt,'<test>','exec'),test_env)
        result={'passed':True}
    except BaseException as err:
        result={'passed':False,'error':type(err).__name__,'detail':str(err)[:200]}
    print(json.dumps(result),file=output)

def score(task,body):
    body=body.split('```',1)[0].split('<|end_message|>',1)[0]
    try:
        r=subprocess.run([sys.executable,'-I','-S',__file__,'worker'],input=json.dumps([task,body]),text=True,
                         capture_output=True,timeout=5,env={'PATH':os.defpath})
        if r.returncode!=0: return {'passed':False,'error':'worker exit','detail':str(r.returncode)}
        return json.loads(r.stdout)
    except subprocess.TimeoutExpired: return {'passed':False,'error':'timeout'}

if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker()
    else:
        suite=json.loads(Path('suite.json').read_text())
        if sys.argv[1]=='check':
            for t in suite:
                result=score(t,t['reference'])
                assert result['passed'],(t['name'],result)
                assert not score(t,'')['passed']
            print(len(suite),'references passed and empty submissions failed',flush=True)
        else:
            mode=sys.argv[1]
            results=json.loads(Path(mode+'-quality.json').read_text())
            assert [r['name'] for r in results]==[t['name'] for t in suite]
            grades={t['name']:score(t,r['body']) for t,r in zip(suite,results)}
            Path(mode+'-grades.json').write_text(json.dumps(grades,indent=2)+'\n')
