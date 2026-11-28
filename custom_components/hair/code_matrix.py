"""The code matrix: an AC remote's frame layout, written as data.

A climate wig normally carries one complete Pronto code per state, which
for a remote with half-degree steps, six fan speeds, six vane positions
and a preset runs to thousands of cells and several megabytes. Every one
of those codes is the same few frames with a handful of bytes swapped.
A code matrix (hair-wig/6, ``climate.code_matrix``) writes that down
directly: the frames in transmit order, one slot per byte, and for each
slot the value it takes for every setting that changes it. A code is
built by walking the slots and picking each slot's value for the wanted
state.

WHAT THIS IS NOT. It is not a transmit path and it is not a decoder. The
parser expands a code matrix into the ordinary lattice
(``ClimateMatrix.cells``) once, when the file is read, and everything
downstream -- the comb, the fitting checklist, the climate entity, the
send path -- sees exactly the cells it always has. Transmit still
replays stored, validated codes; nothing here is imported by a transmit
module, and this module imports neither the field readers nor anything
that sends. The protocol knowledge lives in the file, where a person can
read every byte of it, rather than in code.

WITNESSES ARE THE SAFETY NET. A code matrix may carry captured codes
from the real remote, each with the state it was captured in. Parsing
rebuilds each witness's state and refuses the file unless the built bits
match the captured bits exactly, so a layout that is wrong about any
byte a witness exercises cannot be imported. The comb then reads every
expanded cell on import, as it does for any matrix.

Shape (all byte values are hex strings such as ``"3A"`` or integers)::

    "code_matrix": {
      "carrier_hz": 38000,
      "bit_order": "lsb_first",
      "timing": {"header_mark": 3500, "header_space": 1750, "bit_mark": 435,
                 "zero_space": 435, "one_space": 1300, "frame_gap": 10000},
      "axes": {"mode": ["cool", "dry"], "fan": ["auto", "low"],
               "swing": ["auto"], "temp": {"min": 16, "max": 30, "step": 0.5},
               "preset": ["none", "nanoe_x"]},
      "frames": [
        ["02", "20", "E0", "04", "00", "00", "00", "06"],
        ["02", "20", "E0", "04", "00",
         {"or": [{"axis": "mode", "values": {"cool": "38", "dry": "28"}},
                 {"axis": "power", "values": {"on": "01", "off": "00"}}]},
         {"axis": "temp", "values": {"16": "20", "16.5": "21"}},
         {"checksum": "sum8", "from": 0, "to": 6}]
      ],
      "off": {"mode": "cool", "fan": "auto", "swing": "auto", "temp": 24},
      "witnesses": [{"state": {"mode": "cool", "temp": 24}, "pronto": "0000 ..."}]
    }

A part may carry ``by_mode``: the value its slot takes in a mode that
ignores the setting (fan-only sends a fixed temperature byte, say). An
axis that every one of its parts fixes for a mode is absent from that
mode's cells, exactly as a hand-written matrix would leave it out.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

PRONTO_CLOCK_US = 0.241246

AXES = ("power", "mode", "fan", "swing", "temp", "preset")
# Axes that become cell coordinates, in cell order.
CELL_AXES = ("fan", "swing", "temp")
BIT_ORDERS = ("lsb_first", "msb_first")
CHECKSUMS = ("sum8", "xor8")
TIMING_REQUIRED = ("bit_mark", "zero_space", "one_space", "frame_gap")
TIMING_OPTIONAL = ("header_mark", "header_space", "footer_mark", "lead_out")

MAX_FRAMES = 8
MAX_FRAME_BYTES = 64
MAX_CELLS = 20_000
MAX_WITNESSES = 64

_KNOWN_KEYS = {
    "carrier_hz", "bit_order", "timing", "axes", "frames", "off",
    "off_pronto", "witnesses", "notes",
}


@dataclass
class Part:
    """One contribution to a slot: a constant, or an axis's value table."""

    axis: str | None = None
    values: dict = field(default_factory=dict)
    by_mode: dict[str, int] = field(default_factory=dict)
    const: int | None = None


@dataclass
class Slot:
    """One byte of a frame: OR of its parts, or a checksum."""

    parts: list[Part] = field(default_factory=list)
    checksum: str | None = None
    span: tuple[int, int] = (0, 0)
    add: int = 0


@dataclass
class CodeMatrix:
    carrier_hz: int
    bit_order: str
    timing: dict[str, int]
    modes: list[str]
    fans: list[str]
    swings: list[str]
    temps: list[float]
    temp_step: float
    presets: list[str]
    frames: list[list[Slot]]
    off_state: dict
    off_pronto: str | None
    witnesses: list[dict]
    raw: dict

    # -- building ----------------------------------------------------------

    def uses(self, axis: str) -> bool:
        return any(
            p.axis == axis for frame in self.frames for s in frame
            for p in s.parts
        )

    def ignores(self, axis: str, mode: str) -> bool:
        """True when every part reading ``axis`` is fixed in ``mode``."""
        parts = [
            p for frame in self.frames for s in frame for p in s.parts
            if p.axis == axis
        ]
        return bool(parts) and all(mode in p.by_mode for p in parts)

    def build_bytes(self, state: dict) -> list[list[int]]:
        """The frames' bytes for ``state`` (axis -> value)."""
        out: list[list[int]] = []
        for frame in self.frames:
            data: list[int] = []
            for slot in frame:
                if slot.checksum is not None:
                    lo, hi = slot.span
                    span = data[lo:hi + 1]
                    if slot.checksum == "sum8":
                        value = sum(span)
                    else:
                        value = 0
                        for b in span:
                            value ^= b
                    data.append((value + slot.add) & 0xFF)
                    continue
                value = 0
                for part in slot.parts:
                    value |= _part_value(part, state)
                data.append(value & 0xFF)
            out.append(data)
        return out

    def bits(self, frames: list[list[int]]) -> list[list[int]]:
        order = range(8) if self.bit_order == "lsb_first" else range(7, -1, -1)
        return [[(b >> i) & 1 for b in frame for i in order] for frame in frames]

    def timings(self, frames: list[list[int]]) -> list[int]:
        """Mark/space durations (us, all positive), whole pairs."""
        t = self.timing
        out: list[int] = []
        for n, frame_bits in enumerate(self.bits(frames)):
            if t.get("header_mark"):
                out += [t["header_mark"], t.get("header_space", 0)]
            for bit in frame_bits:
                out += [t["bit_mark"], t["one_space"] if bit else t["zero_space"]]
            last = n == len(frames) - 1
            out += [
                t.get("footer_mark", t["bit_mark"]),
                t.get("lead_out", t["frame_gap"]) if last else t["frame_gap"],
            ]
        return out

    def pronto(self, state: dict) -> str:
        return timings_to_pronto(self.timings(self.build_bytes(state)),
                                 self.carrier_hz)


def _part_value(part: Part, state: dict) -> int:
    if part.const is not None:
        return part.const
    mode = state.get("mode")
    if mode in part.by_mode:
        return part.by_mode[mode]
    key = state.get(part.axis)
    if part.axis == "temp":
        key = float(key) if key is not None else None
    return part.values[key]


def timings_to_pronto(timings: list[int], carrier_hz: int) -> str:
    freq_word = round(1_000_000 / (carrier_hz * PRONTO_CLOCK_US))
    period = freq_word * PRONTO_CLOCK_US
    words = [0, freq_word, len(timings) // 2, 0]
    words += [min(0xFFFF, max(1, round(v / period))) for v in timings]
    return " ".join(f"{w:04X}" for w in words)


def pronto_pairs(pronto: str) -> tuple[float, list[tuple[float, float]]] | None:
    """(carrier period us, [(mark us, space us), ...]) of a learned Pronto."""
    try:
        words = [int(w, 16) for w in pronto.split()]
    except ValueError:
        return None
    if len(words) < 6 or words[0] != 0 or words[1] == 0:
        return None
    period = words[1] * PRONTO_CLOCK_US
    body = words[4:4 + 2 * (words[2] + words[3])]
    return period, [
        (body[i] * period, body[i + 1] * period)
        for i in range(0, len(body) - 1, 2)
    ]


def read_bits(cm: CodeMatrix, pronto: str) -> list[list[int]] | None:
    """Split a captured code into frames of bits under ``cm``'s timing.

    Only used to compare a witness against what the matrix builds; it
    classifies spaces against midpoints of the file's own timing and
    makes no protocol claim of its own.
    """
    parsed = pronto_pairs(pronto)
    if parsed is None:
        return None
    t = cm.timing
    bit_split = (t["zero_space"] + t["one_space"]) / 2
    gap_split = (t["one_space"] + t["frame_gap"]) / 2
    header_mark = t.get("header_mark") or 0
    header_split = (t["bit_mark"] + header_mark) / 2 if header_mark else None
    frames: list[list[int]] = []
    current: list[int] | None = None
    pairs = parsed[1]
    for n, (mark, space) in enumerate(pairs):
        if header_split is not None and mark > header_split:
            if current is not None:
                frames.append(current)
            current = []
            continue
        if current is None:
            current = []
        # The code's last mark is a footer whatever space a receiver
        # logged after it: a capture ends wherever the receiver stopped
        # listening, so that space is not a bit.
        if n == len(pairs) - 1 or space == 0 or space > gap_split:
            frames.append(current)  # footer mark closes the frame
            current = None
            continue
        current.append(1 if space > bit_split else 0)
    if current:
        frames.append(current)
    return frames


# -- parsing -----------------------------------------------------------------


def _byte(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value <= 0xFF else None
    if isinstance(value, str):
        text = value.strip().lower().removeprefix("0x")
        if 1 <= len(text) <= 2:
            try:
                return int(text, 16)
            except ValueError:
                return None
    return None


def _num(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _str_list(raw: object) -> list[str] | None:
    if not isinstance(raw, list) or not raw:
        return None
    if not all(isinstance(v, str) and v.strip() for v in raw):
        return None
    if len(set(raw)) != len(raw):
        return None
    return list(raw)


def _temp_key(text: object) -> float | None:
    try:
        return float(text)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _parse_part(raw: object, path: str, cm_axes: dict, errors: list[str]) -> Part | None:
    if isinstance(raw, (str, int)) and not isinstance(raw, bool):
        value = _byte(raw)
        if value is None:
            errors.append(f"{path}: not a byte value (00..FF)")
            return None
        return Part(const=value)
    if not isinstance(raw, dict):
        errors.append(f"{path}: must be a byte, an axis part, or a checksum")
        return None
    if "const" in raw:
        value = _byte(raw["const"])
        if value is None:
            errors.append(f"{path}.const: not a byte value (00..FF)")
            return None
        return Part(const=value)
    axis = raw.get("axis")
    if axis not in AXES:
        errors.append(f"{path}.axis: must be one of {', '.join(AXES)}")
        return None
    raw_values = raw.get("values")
    if not isinstance(raw_values, dict) or not raw_values:
        errors.append(f"{path}.values: required, an object of setting -> byte")
        return None
    before = len(errors)
    values: dict = {}
    for key, raw_byte in raw_values.items():
        value = _byte(raw_byte)
        if value is None:
            errors.append(f"{path}.values.{key}: not a byte value (00..FF)")
            continue
        if axis == "temp":
            temp = _temp_key(key)
            if temp is None:
                errors.append(f"{path}.values.{key}: temperature key must be a number")
                continue
            values[temp] = value
        else:
            values[key] = value
    by_mode: dict[str, int] = {}
    raw_by_mode = raw.get("by_mode", {})
    if not isinstance(raw_by_mode, dict):
        errors.append(f"{path}.by_mode: must be an object of mode -> byte")
    else:
        for mode, raw_byte in raw_by_mode.items():
            value = _byte(raw_byte)
            if value is None:
                errors.append(f"{path}.by_mode.{mode}: not a byte value (00..FF)")
            elif mode not in cm_axes.get("mode", []):
                errors.append(f"{path}.by_mode.{mode}: not a declared mode")
            else:
                by_mode[mode] = value
    # Every setting the axis declares must have a value, except in the
    # modes that fix this part.
    if axis == "power":
        wanted = ["on", "off"]
    elif axis == "temp":
        wanted = cm_axes.get("temp", [])
    else:
        wanted = cm_axes.get(axis, [])
    if axis not in ("power",) and axis not in cm_axes:
        errors.append(f"{path}.axis: {axis} is not declared in axes")
    elif axis == "mode" or set(cm_axes.get("mode", [])) - set(by_mode):
        missing = [w for w in wanted if w not in values]
        if missing:
            shown = ", ".join(str(m) if not isinstance(m, float) else f"{m:g}"
                              for m in missing[:6])
            errors.append(f"{path}.values: no value for {shown}"
                          + (" ..." if len(missing) > 6 else ""))
    if len(errors) > before:
        return None
    return Part(axis=axis, values=values, by_mode=by_mode)


def _parse_slot(raw: object, path: str, index: int, cm_axes: dict,
                errors: list[str]) -> Slot | None:
    if isinstance(raw, dict) and "checksum" in raw:
        kind = raw.get("checksum")
        if kind not in CHECKSUMS:
            errors.append(f"{path}.checksum: must be one of {', '.join(CHECKSUMS)}")
            return None
        lo, hi = raw.get("from", 0), raw.get("to", index - 1)
        if not (isinstance(lo, int) and isinstance(hi, int)
                and 0 <= lo <= hi < index):
            errors.append(f"{path}: from/to must name earlier bytes of this frame")
            return None
        add = _byte(raw.get("add", 0))
        if add is None:
            errors.append(f"{path}.add: not a byte value (00..FF)")
            return None
        return Slot(checksum=kind, span=(lo, hi), add=add)
    combined = isinstance(raw, dict) and "or" in raw
    raw_parts = raw["or"] if combined else [raw]
    if not isinstance(raw_parts, list) or not raw_parts:
        errors.append(f"{path}.or: must be a non-empty list of parts")
        return None
    parts: list[Part] = []
    for i, raw_part in enumerate(raw_parts):
        part_path = f"{path}.or[{i}]" if combined else path
        part = _parse_part(raw_part, part_path, cm_axes, errors)
        if part is not None:
            parts.append(part)
    if len(parts) != len(raw_parts):
        return None
    return Slot(parts=parts)


def parse_code_matrix(raw: object, errors: list[str],
                      path: str = "climate.code_matrix") -> CodeMatrix | None:
    """Validate a code matrix, appending field-path errors."""
    if not isinstance(raw, dict):
        errors.append(f"{path}: must be an object")
        return None
    before = len(errors)

    carrier = raw.get("carrier_hz", 38000)
    if not isinstance(carrier, int) or isinstance(carrier, bool) \
            or not 10_000 <= carrier <= 500_000:
        errors.append(f"{path}.carrier_hz: must be an integer 10000..500000")
        carrier = 38000

    bit_order = raw.get("bit_order", "lsb_first")
    if bit_order not in BIT_ORDERS:
        errors.append(f"{path}.bit_order: must be lsb_first or msb_first")

    timing: dict[str, int] = {}
    raw_timing = raw.get("timing")
    if not isinstance(raw_timing, dict):
        errors.append(f"{path}.timing: required object")
    else:
        for key in (*TIMING_REQUIRED, *TIMING_OPTIONAL):
            if key not in raw_timing:
                if key in TIMING_REQUIRED:
                    errors.append(f"{path}.timing.{key}: required")
                continue
            value = raw_timing[key]
            if not isinstance(value, int) or isinstance(value, bool) \
                    or not 0 <= value <= 200_000:
                errors.append(f"{path}.timing.{key}: microseconds, 0..200000")
                continue
            timing[key] = value
        if timing.get("zero_space") == timing.get("one_space"):
            errors.append(f"{path}.timing: zero_space and one_space must differ")

    # Axes. Declared order is display order; preset's first value is
    # the main lattice and every other value rides as an extras lattice.
    cm_axes: dict = {}
    raw_axes = raw.get("axes")
    temps: list[float] = []
    step = 1.0
    if not isinstance(raw_axes, dict):
        errors.append(f"{path}.axes: required object")
        raw_axes = {}
    for key in raw_axes:
        if key not in AXES or key == "power":
            errors.append(f"{path}.axes.{key}: unknown axis "
                          "(mode, fan, swing, temp, preset)")
    modes = _str_list(raw_axes.get("mode"))
    if modes is None:
        errors.append(f"{path}.axes.mode: required, a list of distinct names")
        modes = []
    cm_axes["mode"] = modes
    for key in ("fan", "swing", "preset"):
        if key in raw_axes:
            values = _str_list(raw_axes[key])
            if values is None:
                errors.append(f"{path}.axes.{key}: a list of distinct names")
            else:
                cm_axes[key] = values
    if "temp" in raw_axes:
        t = raw_axes["temp"]
        lo, hi = (_num(t.get("min")), _num(t.get("max"))) if isinstance(t, dict) else (None, None)
        step = _num(t.get("step", 1)) if isinstance(t, dict) else None
        if lo is None or hi is None or step is None or step <= 0 or lo >= hi:
            errors.append(f"{path}.axes.temp: needs min < max and a positive step")
            step = 1.0
        else:
            n = round((hi - lo) / step)
            if abs(lo + n * step - hi) > 1e-6:
                errors.append(f"{path}.axes.temp: max is not a whole number of steps from min")
            temps = [round(lo + i * step, 4) for i in range(n + 1)]
            cm_axes["temp"] = temps

    frames: list[list[Slot]] = []
    raw_frames = raw.get("frames")
    if not isinstance(raw_frames, list) or not 1 <= len(raw_frames) <= MAX_FRAMES:
        errors.append(f"{path}.frames: required, 1..{MAX_FRAMES} frames")
        raw_frames = []
    for f, raw_frame in enumerate(raw_frames):
        if not isinstance(raw_frame, list) or not 1 <= len(raw_frame) <= MAX_FRAME_BYTES:
            errors.append(f"{path}.frames[{f}]: a list of 1..{MAX_FRAME_BYTES} slots")
            continue
        slots = [
            _parse_slot(raw_slot, f"{path}.frames[{f}][{i}]", i, cm_axes, errors)
            for i, raw_slot in enumerate(raw_frame)
        ]
        if all(s is not None for s in slots):
            frames.append(slots)  # type: ignore[arg-type]

    if len(errors) > before:
        return None

    cm = CodeMatrix(
        carrier_hz=carrier, bit_order=bit_order, timing=timing, modes=modes,
        fans=cm_axes.get("fan", []), swings=cm_axes.get("swing", []),
        temps=temps, temp_step=step, presets=cm_axes.get("preset", []),
        frames=frames, off_state={}, off_pronto=None, witnesses=[], raw=raw,
    )
    for axis in ("fan", "swing", "temp", "preset"):
        if axis in cm_axes and not cm.uses(axis):
            errors.append(f"{path}.axes.{axis}: declared, but no slot reads it")
    if not cm.uses("mode") and len(modes) > 1:
        errors.append(f"{path}.axes.mode: several modes, but no slot reads mode")

    # Power-off: built from a state with power off, or a separate code
    # for remotes that send off as its own frame.
    if cm.uses("power"):
        raw_off = raw.get("off", {})
        if not isinstance(raw_off, dict):
            errors.append(f"{path}.off: must be an object naming a state")
            raw_off = {}
        cm.off_state = _complete_state(cm, raw_off, f"{path}.off", errors)
        cm.off_state["power"] = "off"
    else:
        off_pronto = raw.get("off_pronto")
        parsed = pronto_pairs(off_pronto) if isinstance(off_pronto, str) else None
        if parsed is None:
            errors.append(f"{path}: no slot reads power, so off_pronto "
                          "(a Pronto code) is required")
        else:
            cm.off_pronto = off_pronto.strip()

    raw_witnesses = raw.get("witnesses", [])
    if not isinstance(raw_witnesses, list) or len(raw_witnesses) > MAX_WITNESSES:
        errors.append(f"{path}.witnesses: a list of at most {MAX_WITNESSES}")
        raw_witnesses = []
    for i, w in enumerate(raw_witnesses):
        wp = f"{path}.witnesses[{i}]"
        if not isinstance(w, dict) or not isinstance(w.get("state"), dict) \
                or not isinstance(w.get("pronto"), str):
            errors.append(f"{wp}: needs a state object and a pronto string")
            continue
        state = _complete_state(cm, w["state"], f"{wp}.state", errors)
        state["power"] = w["state"].get("power", "on")
        if state["power"] not in ("on", "off"):
            errors.append(f"{wp}.state.power: on or off")
            continue
        if len(errors) > before:
            continue
        captured = read_bits(cm, w["pronto"])
        built = cm.bits(cm.build_bytes(state))
        if captured is None:
            errors.append(f"{wp}.pronto: not a readable learned-format Pronto code")
        elif captured != built:
            errors.append(f"{wp}: the matrix builds {_diff(captured, built)}")
        else:
            cm.witnesses.append({"state": state, "pronto": w["pronto"]})

    count = (len(modes) * max(1, len(cm.fans)) * max(1, len(cm.swings))
             * max(1, len(temps)) * max(1, len(cm.presets)))
    if count > MAX_CELLS:
        errors.append(f"{path}: {count} states is more than {MAX_CELLS}")

    unknown = sorted(set(raw) - _KNOWN_KEYS)
    if unknown:
        errors.append(f"{path}: unknown key(s) {', '.join(unknown)}")
    return None if len(errors) > before else cm


def _complete_state(cm: CodeMatrix, raw: dict, path: str,
                    errors: list[str]) -> dict:
    """``raw`` with every axis filled (first declared value by default)."""
    state: dict = {}
    for axis, choices in (("mode", cm.modes), ("fan", cm.fans),
                          ("swing", cm.swings), ("preset", cm.presets)):
        if not choices:
            continue
        value = raw.get(axis, choices[0])
        if value not in choices:
            errors.append(f"{path}.{axis}: {value!r} is not declared")
        state[axis] = value
    if cm.temps:
        temp = _num(raw.get("temp", cm.temps[len(cm.temps) // 2]))
        if temp is None or round(temp, 4) not in cm.temps:
            errors.append(f"{path}.temp: not a temperature on the axis")
        else:
            state["temp"] = round(temp, 4)
    return state


def _diff(captured: list[list[int]], built: list[list[int]]) -> str:
    if len(captured) != len(built):
        return (f"{len(built)} frame(s) but the capture has {len(captured)}")
    for f, (got, want) in enumerate(zip(captured, built, strict=True)):
        if len(got) != len(want):
            return (f"{len(want)} bits in frame {f}, the capture has {len(got)}")
        for i, (a, b) in enumerate(zip(got, want, strict=True)):
            if a != b:
                return (f"frame {f} byte {i // 8} differently from the capture "
                        f"(bit {i % 8})")
    return "something else"


# -- expansion ---------------------------------------------------------------


@dataclass
class Expansion:
    """What ``ClimateMatrix`` needs, built from a code matrix."""

    min_temp: float
    max_temp: float
    precision: float
    modes: list[str]
    fan_modes: list[str]
    swing_modes: list[str]
    off: str
    lattices: list[tuple[str | None, list[dict]]]


def expand(cm: CodeMatrix) -> Expansion:
    """Every state's code, grouped per preset (main lattice first)."""
    lattices: list[tuple[str | None, list[dict]]] = []
    for preset in cm.presets or [None]:
        cells: list[dict] = []
        for mode in cm.modes:
            dims = {
                "fan": [None] if not cm.fans or cm.ignores("fan", mode) else cm.fans,
                "swing": [None] if not cm.swings or cm.ignores("swing", mode) else cm.swings,
                "temp": [None] if not cm.temps or cm.ignores("temp", mode) else cm.temps,
            }
            for fan, swing, temp in product(dims["fan"], dims["swing"], dims["temp"]):
                state = {"power": "on", "mode": mode,
                         "fan": fan if fan is not None else (cm.fans or [None])[0],
                         "swing": swing if swing is not None else (cm.swings or [None])[0],
                         "temp": temp if temp is not None else (cm.temps or [None])[0]}
                if preset is not None:
                    state["preset"] = preset
                cells.append({"mode": mode, "fan": fan, "swing": swing,
                              "temp": temp, "pronto": cm.pronto(state)})
        lattices.append((preset, cells))
    off = cm.off_pronto or cm.pronto(cm.off_state)
    temps = cm.temps or [0.0, 1.0]
    return Expansion(
        min_temp=temps[0], max_temp=temps[-1], precision=cm.temp_step,
        modes=list(cm.modes), fan_modes=list(cm.fans),
        swing_modes=list(cm.swings), off=off, lattices=lattices,
    )
