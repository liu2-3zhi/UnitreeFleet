import asyncio
import logging
from .webrtc_datachannel import WebRTCDataChannel
from aiortc import RTCPeerConnection

class WebRTCVideoChannel:
    def __init__(self, pc:RTCPeerConnection, datachannel:WebRTCDataChannel) -> None:
        self.pc = pc
        self.pc.addTransceiver("video", direction="recvonly")
        self.datachannel = datachannel
        # List to hold multiple callbacks
        self.track_callbacks = []
        self.track = None
        self._callback_tasks = {}

    def _forget_callback_task(self, callback, task):
        tasks = self._callback_tasks.get(callback)
        if tasks is None:
            return
        tasks.discard(task)
        if not tasks:
            self._callback_tasks.pop(callback, None)

    def _start_callback_task(self, callback, track):
        for task in self._callback_tasks.get(callback, ()):
            if not task.done():
                return task
        task = asyncio.get_running_loop().create_task(callback(track))
        self._callback_tasks.setdefault(callback, set()).add(task)
        task.add_done_callback(
            lambda completed: self._forget_callback_task(callback, completed))
        return task

    def switchVideoChannel(self, switch: bool):
        self.datachannel.switchVideoChannel(switch)

    def add_track_callback(self, callback):
        """
        Adds a callback to be triggered when an audio track is received.
        """
        if callable(callback):
            if callback not in self.track_callbacks:
                self.track_callbacks.append(callback)
            if self.track is not None:
                return self._start_callback_task(callback, self.track)
        else:
            logging.warning(f"Callback {callback} is not callable.")

    def remove_track_callback(self, callback):
        if callback in self.track_callbacks:
            self.track_callbacks.remove(callback)
        tasks = tuple(self._callback_tasks.pop(callback, ()))
        for task in tasks:
            task.cancel()
        return tasks

    async def track_handler(self, track):
        logging.info("Receiving video frame")
        self.track = track
        # Snapshot callbacks so a newly registered consumer is not dispatched
        # twice when a previous track handler is still finishing.
        callbacks = tuple(self.track_callbacks)
        tasks = [self._start_callback_task(callback, track)
                 for callback in callbacks]
        if not tasks:
            return
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for callback, result in zip(callbacks, results):
            if (isinstance(result, Exception)
                    and not isinstance(result, asyncio.CancelledError)):
                logging.error(f"Error in callback {callback}: {result}")

