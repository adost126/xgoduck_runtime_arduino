"""Jaw motion for local duck calls (gamepad, phone page, Duck.Quack).

The envelope is the one the chat voice uses (speech_mouth.MouthEnvelope), but a
duck call is a short, known clip, so it is analysed in full before playback and
the jaw targets are sent a little ahead of time through the private mouth
socket. The receiving side keeps every safety gate of the speech jaw: hold or
policy mode, enabled servos, fresh jaw feedback and no special action.
"""
import threading
import time

from speech_mouth import MOUTH_ADVANCE_S, SOUND_MOUTH_SESSION, MouthEnvelope

PACKET_POINTS = 5      # 100 ms of the 50 Hz output; the receiver accepts at most 8
SEND_AHEAD_S = .5      # the receiver accepts points up to 1.2 s ahead of now
STALE_S = .1           # points already this late are skipped, never sent
TAIL_S = .3            # silence appended so the jaw closes smoothly
# Time from "playback requested" until the first sample is audible. These are
# estimates, not measurements: if the jaw is early or late, adjust here.
BENCH_DELAY_S = .15    # aplay start-up (no chat running)
APP_DELAY_S = .35      # chat audio output buffer (chat running)


def jaw_points(pcm, rate):
    """Offline envelope of one clip: [(seconds from first sample, degrees)] at 50 Hz."""
    return MouthEnvelope().analyse(bytes(pcm) + bytes(2 * int(rate * TAIL_S)), rate)


class SoundMouth:
    def __init__(self, send, clock=time.monotonic):
        self.send, self.clock = send, clock
        self.lock = threading.Lock()
        self.current = None
        # Wall-clock milliseconds keep the counters ahead of whatever the
        # receiver remembers if this process restarts.
        self.utterance = self.sequence = int(time.time() * 1000)

    @staticmethod
    def prepare(pcm, rate):
        return jaw_points(pcm, rate)

    def start(self, points, delay_s):
        """Move the jaw for a clip that becomes audible delay_s from now."""
        self.stop()
        if not points:
            return
        first = self.clock() + delay_s - MOUTH_ADVANCE_S
        timed = [(first + offset, angle) for offset, angle in points]
        packets = [timed[i:i + PACKET_POINTS] for i in range(0, len(timed), PACKET_POINTS)]
        cancel = threading.Event()
        with self.lock:
            self.utterance += 1
            self.current = (cancel, self.utterance)
            thread = threading.Thread(target=self._run, args=(cancel, self.utterance, packets),
                                      name='sound-mouth', daemon=True)
        thread.start()

    def stop(self):
        """Cancel the running clip and release the jaw."""
        with self.lock:
            current, self.current = self.current, None
        if current is not None:
            current[0].set()
            self._send(current[1], [])

    def _run(self, cancel, utterance, packets):
        for packet in packets:
            if cancel.wait(max(0., packet[0][0] - SEND_AHEAD_S - self.clock())):
                return
            now = self.clock()
            fresh = [[round(at, 3), round(angle, 3)] for at, angle in packet if at >= now - STALE_S]
            if fresh:
                self._send(utterance, fresh)

    def _send(self, utterance, points):
        with self.lock:
            self.sequence += 1
            sequence = self.sequence
        try:
            self.send(dict(session=SOUND_MOUTH_SESSION, utterance=utterance, sequence=sequence, points=points))
        except (OSError, ValueError):
            pass  # A jaw failure must never interrupt the sound.
