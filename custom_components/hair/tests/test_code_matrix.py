"""hair-wig/6: the code matrix (code_matrix.py and its wig_format wiring).

A code matrix writes an AC remote's frames as data, one slot per byte,
and the parser expands it into the ordinary lattice. These tests pin
the expansion, the witness check that keeps a wrong layout out, the
writer's rule for when the compact form may still be written, and the
promise that nothing on the transmit side can reach the builder.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from custom_components.hair import code_matrix as cmx
from custom_components.hair.matrix_store import load_matrix, write_matrix
from custom_components.hair.wig_comb import comb_wig, receipt_summary, stamp_receipt
from custom_components.hair.wig_format import (
    WIG_FORMAT_V3,
    WIG_FORMAT_V4,
    WIG_FORMAT_V6,
    cells_content_hash,
    parse_wig,
    serialize_wig,
    writes_code_matrix,
)

# Kept out of fixtures/: the pinned corpora there count every file.
FIXTURE = Path(__file__).parent / "code_matrix_fixtures" / "panasonic216-captured.wig.json"
MODULE = Path(cmx.__file__)
TX_MODULES = (
    "device_manager", "ir_command", "infrared", "signal_monitor",
    "tx_gate", "send_signal", "pin_retransmit",
)


def _matrix(**changes) -> dict:
    """A small one-frame protocol: a fixed byte, mode|power, temperature
    (fixed in fan_only), fan, and a sum checksum."""
    cm = {
        "carrier_hz": 38000,
        "bit_order": "lsb_first",
        "timing": {"header_mark": 3500, "header_space": 1750, "bit_mark": 435,
                   "zero_space": 435, "one_space": 1300, "frame_gap": 10000},
        "axes": {"mode": ["cool", "fan_only"], "fan": ["auto", "high"],
                 "temp": {"min": 20, "max": 22, "step": 0.5}},
        "frames": [[
            "A5",
            {"or": [{"axis": "mode", "values": {"cool": "30", "fan_only": "60"}},
                    {"axis": "power", "values": {"on": "01", "off": "00"}}]},
            {"axis": "temp", "values": {"20": "28", "20.5": "29", "21": "2A",
                                        "21.5": "2B", "22": "2C"},
             "by_mode": {"fan_only": "36"}},
            {"axis": "fan", "values": {"auto": "0A", "high": "07"}},
            {"checksum": "sum8", "from": 0, "to": 3},
        ]],
        "off": {"mode": "cool", "fan": "auto", "temp": 21},
    }
    cm.update(changes)
    return cm


def _wig(cm: dict | None = None, fmt: str = WIG_FORMAT_V6, **climate) -> str:
    return json.dumps({
        "format": fmt, "name": "Test AC", "kind": "ac",
        "climate": {"code_matrix": cm if cm is not None else _matrix(), **climate},
    })


def _bytes_of(pronto: str, cm: dict) -> list[list[int]]:
    parsed = cmx.parse_code_matrix(cm, [])
    frames = cmx.read_bits(parsed, pronto)
    return [[sum(f[i + j] << j for j in range(8)) for i in range(0, len(f), 8)]
            for f in frames]


class TestExpansion:
    def test_parses_into_the_ordinary_lattice(self):
        result = parse_wig(_wig())
        assert result.ok, result.errors
        m = result.wig.climate
        assert (m.min_temp, m.max_temp, m.precision) == (20.0, 22.0, 0.5)
        assert m.modes == ["cool", "fan_only"]
        assert m.fan_modes == ["auto", "high"]
        # cool: 2 fans x 5 temps; fan_only ignores temperature: 2 fans
        assert len(m.cells) == 12
        assert {c.temp for c in m.cells if c.mode == "fan_only"} == {None}
        assert not m.extras

    def test_each_cell_carries_the_bytes_its_state_selects(self):
        cm = _matrix()
        m = parse_wig(_wig(cm)).wig.climate
        cell = next(c for c in m.cells
                    if (c.mode, c.fan, c.temp) == ("cool", "high", 21.5))
        assert _bytes_of(cell.pronto, cm) == [[0xA5, 0x31, 0x2B, 0x07,
                                               (0xA5 + 0x31 + 0x2B + 0x07) & 0xFF]]
        fan_only = next(c for c in m.cells if c.mode == "fan_only" and c.fan == "auto")
        assert _bytes_of(fan_only.pronto, cm)[0][2] == 0x36

    def test_off_is_built_with_power_off(self):
        cm = _matrix()
        m = parse_wig(_wig(cm)).wig.climate
        assert _bytes_of(m.off, cm)[0][1] == 0x30

    def test_presets_become_extras_lattices(self):
        cm = _matrix()
        cm["axes"]["preset"] = ["none", "eco"]
        cm["frames"][0].insert(4, {"axis": "preset", "values": {"none": "00", "eco": "80"}})
        cm["frames"][0][5] = {"checksum": "sum8", "from": 0, "to": 4}
        m = parse_wig(_wig(cm)).wig.climate
        assert [(e.axis, e.key, len(e.cells)) for e in m.extras] == [("preset", "eco", 12)]
        assert _bytes_of(m.extras[0].cells[0].pronto, cm)[0][4] == 0x80
        assert _bytes_of(m.cells[0].pronto, cm)[0][4] == 0x00

    def test_msb_first_reverses_each_byte(self):
        lsb = parse_wig(_wig(_matrix())).wig.climate.cells[0].pronto
        msb = parse_wig(_wig(_matrix(bit_order="msb_first"))).wig.climate.cells[0].pronto
        assert lsb != msb


class TestWitnesses:
    def _with_witness(self, state: dict, pronto: str) -> dict:
        return _matrix(witnesses=[{"state": state, "pronto": pronto}])

    def test_a_matching_witness_is_accepted(self):
        good = parse_wig(_wig()).wig.climate.cells[3]
        state = {"mode": good.mode, "fan": good.fan, "temp": good.temp}
        assert parse_wig(_wig(self._with_witness(state, good.pronto))).ok

    def test_a_witness_the_matrix_does_not_build_refuses_the_file(self):
        cells = parse_wig(_wig()).wig.climate.cells
        wrong = cells[4]  # a different temperature from cells[3]
        state = {"mode": cells[3].mode, "fan": cells[3].fan, "temp": cells[3].temp}
        result = parse_wig(_wig(self._with_witness(state, wrong.pronto)))
        assert not result.ok
        assert any("byte 2" in e and "witnesses[0]" in e for e in result.errors)

    def test_a_receivers_trailing_space_is_not_read_as_a_bit(self):
        cell = parse_wig(_wig()).wig.climate.cells[0]
        words = cell.pronto.split()
        words[-1] = "0011"  # a receiver that stopped listening early
        state = {"mode": cell.mode, "fan": cell.fan, "temp": cell.temp}
        assert parse_wig(_wig(self._with_witness(state, " ".join(words)))).ok


class TestRefusals:
    @pytest.mark.parametrize("mutate, expected", [
        (lambda cm: cm["frames"][0][2]["values"].pop("21"), "no value for 21"),
        (lambda cm: cm["frames"][0].__setitem__(4, {"checksum": "sum8", "from": 0, "to": 9}),
         "from/to"),
        (lambda cm: cm["frames"][0].__setitem__(3, {"axis": "swing", "values": {"x": "01"}}),
         "not declared"),
        (lambda cm: cm["frames"][0].__setitem__(0, "1FF"), "byte value"),
        (lambda cm: cm.__setitem__("surprise", 1), "unknown key"),
        (lambda cm: cm["axes"].__setitem__("swing", ["auto"]), "no slot reads it"),
        (lambda cm: cm["timing"].pop("one_space"), "one_space: required"),
    ])
    def test_bad_layouts_are_refused_with_a_path(self, mutate, expected):
        cm = _matrix()
        mutate(cm)
        result = parse_wig(_wig(cm))
        assert not result.ok
        assert any(expected in e for e in result.errors), result.errors

    def test_needs_the_v6_stamp(self):
        result = parse_wig(_wig(fmt="hair-wig/5"))
        assert not result.ok
        assert any(WIG_FORMAT_V6 in e for e in result.errors)

    def test_cannot_sit_beside_cells(self):
        result = parse_wig(_wig(cells=[], off="0000"))
        assert not result.ok
        assert any("cannot sit beside" in e for e in result.errors)

    def test_without_a_power_slot_an_off_code_is_required(self):
        cm = _matrix()
        cm["frames"][0][1] = {"axis": "mode", "values": {"cool": "30", "fan_only": "60"}}
        cm.pop("off")
        result = parse_wig(_wig(cm))
        assert any("off_pronto" in e for e in result.errors)
        cm["off_pronto"] = parse_wig(_wig()).wig.climate.off
        assert parse_wig(_wig(cm)).ok

    def test_too_many_states_is_refused(self):
        cm = _matrix()
        cm["axes"]["temp"] = {"min": 0, "max": 6000, "step": 0.5}
        cm["frames"][0][2] = {"axis": "temp", "values": {
            f"{t / 2:g}": "00" for t in range(0, 12001)}}
        result = parse_wig(_wig(cm))
        assert any("more than" in e for e in result.errors)


class TestWriting:
    def test_writes_back_as_a_code_matrix(self):
        wig = parse_wig(_wig()).wig
        text = serialize_wig(wig)
        data = json.loads(text)
        assert data["format"] == WIG_FORMAT_V6
        assert set(data["climate"]) == {"code_matrix"}
        again = parse_wig(text).wig.climate
        assert cells_content_hash(again) == cells_content_hash(wig.climate)

    def test_an_edited_cell_writes_the_full_lattice(self):
        wig = parse_wig(_wig()).wig
        m = wig.climate
        m.cells[0].pronto = m.cells[1].pronto
        assert not writes_code_matrix(m)
        data = json.loads(serialize_wig(wig))
        assert data["format"] == WIG_FORMAT_V3
        assert "code_matrix" not in data["climate"]
        assert len(data["climate"]["cells"]) == 12

    def test_an_edited_preset_cell_stamps_what_extras_need(self):
        cm = _matrix()
        cm["axes"]["preset"] = ["none", "eco"]
        cm["frames"][0].insert(4, {"axis": "preset", "values": {"none": "00", "eco": "80"}})
        cm["frames"][0][5] = {"checksum": "sum8", "from": 0, "to": 4}
        wig = parse_wig(_wig(cm)).wig
        wig.climate.extras[0].cells.pop()
        assert json.loads(serialize_wig(wig))["format"] == WIG_FORMAT_V4

    def test_a_device_matrix_file_stays_small_and_loads(self, tmp_path):
        m = parse_wig(FIXTURE.read_text()).wig.climate
        write_matrix(tmp_path, "dev-1", m)
        path = next(tmp_path.rglob("*.matrix.json"))
        assert path.stat().st_size < 100_000
        loaded = load_matrix(tmp_path, "dev-1")
        assert loaded is not None
        assert cells_content_hash(loaded) == cells_content_hash(m)


@pytest.fixture(scope="module")
def wig():
    result = parse_wig(FIXTURE.read_text())
    assert result.ok, result.errors
    return result.wig


class TestTheCapturedPanasonic:
    """A real remote: every witness is a press captured off the handset."""

    def test_expands_to_both_lattices(self, wig):
        m = wig.climate
        assert len(m.cells) == 2124
        assert [(e.key, len(e.cells)) for e in m.extras] == [("nanoe_x", 2124)]
        assert (m.min_temp, m.max_temp, m.precision) == (16.0, 30.0, 0.5)

    def test_every_witness_is_reproduced(self, wig):
        cm = cmx.parse_code_matrix(wig.climate.code_matrix, [])
        assert len(cm.witnesses) == len(wig.climate.code_matrix["witnesses"]) > 10

    def test_breaking_one_byte_is_caught_by_a_witness(self):
        raw = json.loads(FIXTURE.read_text())
        cm = raw["climate"]["code_matrix"]
        cm["frames"][1][11] = "06"  # the standard Panasonic byte, not this remote's
        result = parse_wig(json.dumps(raw))
        assert not result.ok
        assert any("byte 11" in e for e in result.errors)

    def test_the_comb_reads_every_code_and_finds_nothing(self, wig):
        w = copy.deepcopy(wig)
        stamp_receipt(w, comb_wig(w), "2026-11-28")
        summary = receipt_summary(w)
        assert summary["suspects"] == 0
        protocol = summary["coverage"]["protocol"]
        assert protocol["id"] == "PANASONIC216"
        assert protocol["readable"] == protocol["codes"]


class TestIsolation:
    """The builder runs when a file is read, never on the way out."""

    def test_no_transmit_module_imports_the_builder(self):
        for name in TX_MODULES:
            path = MODULE.parent / f"{name}.py"
            if path.is_file():
                assert "code_matrix" not in path.read_text(encoding="utf-8"), name

    def test_the_builder_imports_nothing_from_hair(self):
        source = MODULE.read_text(encoding="utf-8")
        assert "from ." not in source
        assert "field_readers" not in source
