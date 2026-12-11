"""Opt-in feedback and lock timings for the ROS 2 Humble IK executor."""

import json
import queue
import sys
import threading
import time

from rclpy.executors import MultiThreadedExecutor


class IkTimingLog:
    def __init__(self, path):
        path = path.expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("x", encoding="utf-8")
        self.events = queue.Queue(maxsize=4096)
        self.finished = threading.Event()
        self.dropped = 0
        self.writer = threading.Thread(target=self._write, name="ik-timing-writer")
        self.writer.start()
        print(f"IK timing log: {path}", flush=True)

    def record(self, event, **fields):
        if self.finished.is_set():
            return
        row = dict(event=event, wall_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                   thread=threading.current_thread().name, **fields)
        try:
            self.events.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def _write(self):
        with self.file as stream:
            next_flush = time.monotonic()
            while not self.finished.is_set() or not self.events.empty():
                try:
                    row = self.events.get(timeout=0.1)
                except queue.Empty:
                    pass
                else:
                    stream.write(json.dumps(row) + "\n")
                if time.monotonic() >= next_flush:
                    stream.flush()
                    next_flush = time.monotonic() + 0.25
            stream.write(json.dumps({"event": "log_closed", "dropped": self.dropped}) + "\n")

    def close(self):
        self.finished.set()
        self.writer.join()


class TimedLock:
    def __init__(self, timing):
        self.lock = threading.Lock()
        self.timing = timing

    def __enter__(self):
        started = time.monotonic_ns()
        self.lock.acquire()
        self.acquired = time.monotonic_ns()
        self.wait = self.acquired - started

    def __exit__(self, *_):
        released = time.monotonic_ns()
        acquired, wait = self.acquired, self.wait
        self.lock.release()
        held = released - acquired
        if max(wait, held) >= 5_000_000:
            self.timing.record("publish_lock", caller=sys._getframe(1).f_code.co_name,
                               acquired_ns=acquired, wait_ns=wait, held_ns=held)


class IkTimingExecutor(MultiThreadedExecutor):
    def __init__(self, feedback_subscriber):
        super().__init__(num_threads=2)
        self.feedback_subscriber = feedback_subscriber

    def _make_handler(self, entity, node, take_from_wait_list, call_coroutine):
        # Humble normally discards the RMW timestamps when taking a message.
        if entity is self.feedback_subscriber:
            ready_ns = time.monotonic_ns()

            def take_feedback(sub):
                with sub.handle:
                    result = sub.handle.take_message(sub.msg_type, sub.raw)
                    taken_ns = time.monotonic_ns()
                    taken_wall_ns = time.time_ns()
                if result is not None:
                    msg, info = result
                    return msg, {
                        "ready_ns": ready_ns,
                        "taken_ns": taken_ns,
                        "taken_wall_ns": taken_wall_ns,
                        "dds_source_ns": info.get("source_timestamp"),
                        "dds_received_ns": info.get("received_timestamp"),
                    }
                return None

            take_from_wait_list = take_feedback
        return super()._make_handler(entity, node, take_from_wait_list, call_coroutine)

    async def _execute_subscription(self, sub, msg):
        if sub is self.feedback_subscriber:
            if msg is not None:
                sub.callback(*msg)
        else:
            await super()._execute_subscription(sub, msg)
