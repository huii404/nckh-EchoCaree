import asyncio
from collections import deque
import threading
from typing import Any

class EventHub:
    """Bounded in-memory event history for a single-process SSE service."""
    def __init__(self,history_size:int=500)->None:
        self._history:deque[dict[str,Any]]=deque(maxlen=history_size);self._next_id=1;self._lock=threading.Lock();self._condition:asyncio.Condition|None=None;self._loop:asyncio.AbstractEventLoop|None=None
    def bind_loop(self,loop:asyncio.AbstractEventLoop)->None:self._loop,self._condition=loop,asyncio.Condition()
    def _append(self,event_type:str,data:dict[str,Any])->dict[str,Any]:
        with self._lock:
            item={"id":self._next_id,"type":event_type,"data":data};self._next_id+=1;self._history.append(item);return item
    def publish_from_thread(self,event_type:str,data:dict[str,Any])->None:
        self._append(event_type,data);loop,condition=self._loop,self._condition
        if loop and condition and not loop.is_closed():
            async def wake()->None:
                async with condition:condition.notify_all()
            asyncio.run_coroutine_threadsafe(wake(),loop)
    async def publish(self,event_type:str,data:dict[str,Any])->dict[str,Any]:
        item=self._append(event_type,data)
        if self._condition:
            async with self._condition:self._condition.notify_all()
        return item
    def read_after(self,event_id:int)->list[dict[str,Any]]:
        with self._lock:return [dict(item) for item in self._history if item["id"]>event_id]
    def latest_id(self)->int:
        with self._lock:return self._next_id - 1
    async def wait_after(self,event_id:int,timeout:float)->None:
        if not self._condition:
            await asyncio.sleep(min(timeout,1));return
        async with self._condition:
            if self.read_after(event_id):return
            try:await asyncio.wait_for(self._condition.wait(),timeout=timeout)
            except TimeoutError:pass
