"""Observe public replay failure, owner exclusion and both physical CUDA completions."""
import json
import os
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from townlet.exploration import rng_custody as core
from townlet.training.replay_contract import ReplayCustody


def exercise(family,route,scenario):
    from test_replay_cuda_producer import _owner, _push, _rows
    assert family in ('flat','per') and route in ('local','operation') and scenario in ('clean','body','same')
    assert torch.cuda.device_count()==2
    owner=_owner(family,torch.device('cuda:0'))
    _push(owner,_rows(),recorded=True)
    owner.legality_recorded=owner.legality_recorded.to('cuda:1')
    for i in range(2):
        torch.cuda.synchronize(i)
    before=owner.observations.detach().cpu().clone()
    original_revision=owner._replay_revision
    domain = core.process_rng_domain()
    assert domain._poison is None
    events = []
    markers = {}
    done = threading.Event()
    peer_attempt = threading.Event()
    first_sync = threading.Event()
    body=ValueError('body after actual tensor operation')
    first=body if scenario=='same' else RuntimeError('first cleanup following physical completion')
    second=OSError('second cleanup following physical completion')
    recorded = []
    escaped = []
    peer_errors = []

    def add(kind,**fields):
        assert len(events) < 512
        events.append(dict(event=kind,ns=time.monotonic_ns(),thread=threading.get_native_id(),**fields))
    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            result=func(*args,**(kwargs or {}))
            devices=sorted({t.device.index for t in tree_leaves((args,kwargs,result)) if isinstance(t,torch.Tensor) and t.is_cuda})
            for index in devices:
                with torch.cuda.device(index):
                    marker=torch.cuda.Event()
                    marker.record()
                    markers[index]=marker
            if devices:
                add("dispatch", op=str(func), devices=devices)
            if devices and scenario!='clean' and str(func).startswith(('aten.slice','aten.index','aten.index_select')):
                add('body-failure')
                raise body
            return result
    real_sync=torch.cuda.synchronize
    def sync(index):
        assert owner._replay_lock._is_owned()
        if index==0:
            first_sync.set()
            assert peer_attempt.wait(10)
        real_sync(index)
        marker=markers.get(index)
        assert marker is None or marker.query()
        add('sync',device=index,marker=marker is not None,locked=True)
        raise first if index==0 else second
    check=ReplayCustody._check_custody
    def observe_check(instance):
        if instance is owner and threading.current_thread() is peer:
            assert owner._replay_lock._is_owned()
            add('competitor-acquired',healthy=owner._replay_healthy)
        return check(instance)
    operation=ReplayCustody._owner_operation
    @contextmanager
    def observe_operation(instance,*,mutation):
        if instance is owner and threading.current_thread() is peer:
            add("competitor-enter")
            peer_attempt.set()
        with operation(instance,mutation=mutation):
            yield
    quarantine=ReplayCustody._quarantine_replay
    def observe_quarantine(instance):
        assert instance is owner and owner._replay_lock._is_owned()
        quarantine(instance)
        add('quarantined',healthy=owner._replay_healthy)
    gate_type=core.LocalCUDAGate if route=='local' else core.RNGDeviceInvocation
    completed=gate_type.completion_failed
    def observe_failure(instance):
        failed=completed(instance)
        add('completion-marker',failed=failed,locked=owner._replay_lock._is_owned())
        return failed
    def work():
        native_sync=torch._C._cuda_synchronize
        def profile(frame,event,arg):
            if event=="c_return" and arg is native_sync:
                add("native-sync",device=torch._C._cuda_getDevice(),locked=owner._replay_lock._is_owned())
        sys.setprofile(profile)
        try:
            with Observe():
                escaped.append(owner.serialize() if route=='local' else owner.sample(2,lineage=None))
        except BaseException as exc:
            recorded.append(exc)
        finally:
            sys.setprofile(None)

    def clear():
        try:
            owner.clear()
        except BaseException as exc:
            peer_errors.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=work)
    peer = threading.Thread(target=clear)
    start=time.monotonic_ns()
    with ExitStack() as stack:
        for obj,name,val in [(torch.cuda,'synchronize',sync),(ReplayCustody,'_check_custody',observe_check),
                             (ReplayCustody,'_owner_operation',observe_operation),(ReplayCustody,'_quarantine_replay',observe_quarantine),
                             (gate_type,'completion_failed',observe_failure)]:
            stack.enter_context(patch.object(obj,name,val))
        worker.start()
        try:
            assert first_sync.wait(10),recorded
            peer.start()
        finally:
            if peer.ident is not None:
                peer.join(15)
            worker.join(15)
    assert not worker.is_alive() and not peer.is_alive() and done.is_set()
    assert len(recorded)==len(peer_errors)==1 and not escaped and 'quarantined' in str(peer_errors[0])
    assert (
        not owner._replay_healthy
        and owner._replay_revision == original_revision + 1 + int(route == "operation")
        and torch.equal(owner.observations.cpu(), before)
    )
    actual=list(recorded[0].exceptions) if isinstance(recorded[0],BaseExceptionGroup) else list(recorded)
    expected=([body] if scenario=='body' else [])+[first,second]
    assert len(actual) == len(expected) and all(a is b for a, b in zip(actual, expected)) and domain._poison is first, (
        actual,
        expected,
        domain._poison,
    )
    essential=[v['event'] for v in events if v['event']!='dispatch']
    order = (["body-failure"] if scenario != "clean" else []) + [
        "competitor-enter",
        "native-sync",
        "sync",
        "native-sync",
        "sync",
        "completion-marker",
        "quarantined",
        "competitor-acquired",
    ]
    assert essential==order,(essential,events)
    assert all(v['failed'] and v['locked'] for v in events if v['event']=='completion-marker')
    assert [v['device'] for v in events if v['event']=='sync']==[0,1]
    assert [v["device"] for v in events if v["event"] == "native-sync"] == [0, 1] and all(
        v["locked"] for v in events if v["event"] == "native-sync"
    )
    return dict(
        exception_ids=[id(e) for e in actual],
        body_id=id(body) if scenario != "clean" else None,
        first_id=id(first),
        second_id=id(second),
        poison_id=id(domain._poison),
        result_count=len(escaped),
        family=family,
        route=route,
        scenario=scenario,
        events=events,
        exceptions=[str(e) for e in actual],
        retained=before.tolist(),
        revision=[original_revision, owner._replay_revision],
        poison=str(domain._poison),
        refusal=str(peer_errors[0]),
        physical=["GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-") for i in range(2)],
        pid=os.getpid(),
        birth=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
        start_ns=start,
        end_ns=time.monotonic_ns(),
    )
if __name__=='__main__':
    data=exercise(*sys.argv[1:4])
    with Path(sys.argv[4]).open("x") as f:
        json.dump(data, f, indent=2)
