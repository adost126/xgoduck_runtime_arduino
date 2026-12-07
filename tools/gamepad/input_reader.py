"""Linux standard gamepad input; evdev is imported only by the board worker."""
import threading
import time


def normalize(value, low, high, deadzone=.14):
    if high <= low:
        return 0.0
    x = max(-1., min(1., 2. * (value - low) / (high - low) - 1.))
    return 0. if abs(x) <= deadzone else round((abs(x) - deadzone) / (1 - deadzone) * (1 if x > 0 else -1), 4)


def is_gamepad(caps):
    # Require two sticks and face buttons; never read keyboards or microphones.
    return {0, 1, 3, 4}.issubset(set(caps.get(3, []))) and 304 in caps.get(1, [])


# Sony pads (DualShock 4 / DualSense) under the generic HID driver put the right
# stick on ABS_Z (2) / ABS_RZ (5) and the L2/R2 triggers on ABS_RX (3) / ABS_RY (4).
# Reading 3/4 as the right stick then shows both triggers at rest as a full
# deflection. Other pads keep the standard ABS_RX / ABS_RY right stick.
SONY_VENDOR = 0x054c
DEFAULT_RIGHT_STICK = (3, 4)
SONY_RIGHT_STICK = (2, 5)


def right_stick_codes(vendor, caps=None):
    if vendor == SONY_VENDOR and (caps is None or {2, 5}.issubset(set(caps.get(3, [])))):
        return SONY_RIGHT_STICK
    return DEFAULT_RIGHT_STICK


# Logical button name -> evdev key code. The names follow Xbox positions: south is
# the bottom face button, east the right one, back is View/-, start is Menu/+.
STANDARD_BUTTON_CODES = {'south': 304, 'east': 305, 'north': 307, 'west': 308,
                         'lb': 310, 'rb': 311, 'back': 314, 'start': 315,
                         'guide': 316, 'ls': 317, 'rs': 318}
# Under the generic HID driver a Sony pad reports its 14 HID buttons in order from
# BTN_SOUTH (304): Square, Cross, Circle, Triangle, L1, R1, L2, R2, Create, Options,
# L3, R3, PS, Touchpad. Map them to the Xbox positions instead of the standard codes,
# which would shift every button (Cross became "B", Options and Create were unseen,
# R3 became Menu/+ and the touchpad became a left stick click). L2/R2 and the touchpad
# stay unbound.
SONY_BUTTON_CODES = {'south': 305, 'east': 306, 'north': 307, 'west': 304,
                     'lb': 308, 'rb': 309, 'back': 312, 'start': 313,
                     'guide': 316, 'ls': 314, 'rs': 315}


def button_codes(vendor, caps=None):
    keys = set((caps or {}).get(1, []))
    if vendor == SONY_VENDOR and {304, 305, 306, 307, 312, 313}.issubset(keys):
        return SONY_BUTTON_CODES
    return STANDARD_BUTTON_CODES


class InputReader:
    def __init__(self):
        self.lock = threading.RLock()
        self.inputs = {}
        self.right_axes = {}
        self.button_maps = {}
        self.selected = None
        self.state = {'connected': False, 'devices': [], 'error': ''}
        threading.Thread(target=self.run, daemon=True, name='gamepad-input').start()

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def select(self, path):
        with self.lock:
            if path not in self.inputs:
                raise ValueError('Gamepad input is not available.')
            self.selected = path

    def run(self):
        import evdev
        last_scan = 0
        previous_id, previous_buttons, press_counts = None, {}, {}
        while True:
            now = time.monotonic()
            with self.lock:
                if now - last_scan > 1:
                    last_scan = now
                    paths = set(evdev.list_devices())
                    for path in paths - self.inputs.keys():
                        try:
                            dev = evdev.InputDevice(path)
                            caps = dev.capabilities(absinfo=False)
                            if not is_gamepad(caps):
                                dev.close()
                                continue
                            self.inputs[path] = (dev, str(time.monotonic_ns()))
                            self.right_axes[path] = right_stick_codes(dev.info.vendor, caps)
                            self.button_maps[path] = button_codes(dev.info.vendor, caps)
                        except OSError:
                            continue
                    for path in list(self.inputs):
                        if path not in paths:
                            self.inputs.pop(path)[0].close()
                            self.right_axes.pop(path, None)
                            self.button_maps.pop(path, None)
                if self.selected not in self.inputs:
                    self.selected = next(iter(self.inputs), None)
                data = {'connected': False, 'devices': [], 'error': '', 'stamp': now}
                if self.selected:
                    dev, identity = self.inputs[self.selected]
                    try:
                        # State ioctls resync even after SYN_DROPPED and detect unplug.
                        try:
                            events = list(dev.read())
                        except BlockingIOError:
                            events = []
                        axes = {}
                        rx_code, ry_code = self.right_axes.get(self.selected, DEFAULT_RIGHT_STICK)
                        for name, code in [('lx', 0), ('ly', 1), ('rx', rx_code), ('ry', ry_code)]:
                            a = dev.absinfo(code)
                            axes[name] = normalize(a.value, a.min, a.max)
                        keys = set(dev.active_keys())
                        button_map = self.button_maps.get(self.selected, STANDARD_BUTTON_CODES)
                        buttons = {name: code in keys for name, code in button_map.items()}
                        if identity != previous_id:
                            previous_id, previous_buttons, press_counts = identity, {}, {}
                        codes = {code: name for name, code in button_map.items()}
                        event_buttons = set()
                        for event in events:
                            if event.type == 1 and event.value == 1 and event.code in codes:
                                name = codes[event.code]
                                press_counts[name] = press_counts.get(name, 0) + 1
                                event_buttons.add(name)
                        for name, down in buttons.items():
                            if down and not previous_buttons.get(name) and name not in event_buttons:
                                press_counts[name] = press_counts.get(name, 0) + 1
                        previous_buttons = buttons
                        data.update(button_presses=dict(press_counts))
                        data.update(connected=True, id=identity, path=dev.path, name=dev.name,
                                    axes=axes, buttons=buttons)
                    except OSError:
                        self.inputs.pop(self.selected)[0].close()
                        self.right_axes.pop(self.selected, None)
                        self.button_maps.pop(self.selected, None)
                        self.selected = None
                data['devices'] = [{'path': p, 'name': d.name, 'selected': p == self.selected}
                                   for p, (d, _) in self.inputs.items()]
                self.state = data
            time.sleep(.025)
