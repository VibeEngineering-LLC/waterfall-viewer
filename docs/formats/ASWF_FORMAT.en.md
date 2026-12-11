# ASWF File Format — Integration Specification

[🇷🇺 Русская версия](ASWF_FORMAT.md)

**ASWF** (AtomSpectra Waterfall Format) is a binary format for storing a spectrogram
(waterfall): a time series of spectra captured at fixed intervals.
Each `.aswf` file is self-contained — it carries its full header and data, requiring
no external schema to parse.

---

## File Structure

```
┌────────────────────────────────────────────────────────┐
│  Offset 0 │ 4 bytes │ Magic number "ASWF" (ASCII)      │
│  Offset 4 │ 4 bytes │ uint32 LE: JSON area length       │
│  Offset 8 │ N bytes │ JSON header (UTF-8 + spaces pad)  │
│  Offset 8+N         │ Data rows (payload)                │
└────────────────────────────────────────────────────────┘
```

| Field         | Offset   | Size     | Type      | Value                           |
|---------------|----------|----------|-----------|---------------------------------|
| Magic         | 0        | 4        | ASCII     | `41 53 57 46` = `"ASWF"`       |
| `hlen`        | 4        | 4        | uint32 LE | Reserved JSON area size         |
| JSON header   | 8        | `hlen`   | UTF-8     | Metadata (space-padded to hlen) |
| Payload       | 8+`hlen` | N×stride | binary    | Spectrum rows, oldest first     |

**Important:** `hlen` is the **reserved** (padded) JSON area size, not the actual
JSON text length. The current value is always `4096`. Parsers must use `hlen` to
compute the payload offset — do not scan for `}`.

---

## JSON Header

The header is fully self-describing: every field needed for decoding is present
inside the file — no external schema required.

### Header Fields

| Key            | Type             | Required | Description |
|----------------|------------------|:---:|------|
| `format`       | string           | yes | Always `"atomspectra-waterfall"` |
| `version`      | int              | yes | Format version: `1` or `2` |
| `channels`     | int              | yes | Channels per row; current value `8192` |
| `dtype`        | string           | yes | Element type: `"uint16"` |
| `byte_order`   | string           | yes | Byte order: `"little"` |
| `row_stride`   | int              | v2  | Row size in bytes `16386` (v2); absent in v1 |
| `row_time`     | object           | v2  | Duration field descriptor (see below) |
| `interval_sec` | int              | yes | Nominal recording interval, seconds |
| `started_at`   | int (unix ts)    | yes | Timestamp of the first row (UTC, epoch seconds) |
| `saved_rows`   | int              | yes | Rows in the file; `0` for an open (unfinalised) segment |
| `saved_at`     | int (unix ts)    | yes | Finalisation timestamp; `0` for an open segment |
| `serial`       | string           | no  | Device serial number |
| `calibration`  | array of floats  | no  | Energy calibration polynomial coefficients |

#### `row_time` object (v2 only)

```json
{
  "dtype":  "uint16",
  "unit":   "sec",
  "offset": 16384
}
```

`offset` is the byte offset of the duration field **within each row**.

### Example v2 Header

```json
{
  "saved_rows": 660,
  "saved_at": 1783198621,
  "format": "atomspectra-waterfall",
  "version": 2,
  "channels": 8192,
  "dtype": "uint16",
  "byte_order": "little",
  "row_stride": 16386,
  "row_time": {"dtype": "uint16", "unit": "sec", "offset": 16384},
  "interval_sec": 60,
  "started_at": 1783157403,
  "serial": "AS-001",
  "calibration": [0.0, 0.298, 0.0]
}
```

---

## Row Formats

### v1 — 16384 bytes per row

```
Bytes [0 .. 16383]:  8192 × uint16 LE — counts per interval, channel by channel
```

Effective row duration = `interval_sec` (nominal).

### v2 — 16386 bytes per row (current)

```
Bytes [0     .. 16383]:  8192 × uint16 LE — counts per interval
Bytes [16384 .. 16385]:  uint16 LE — actual live time, seconds
```

The duration field holds the **actual live time of the detector** for this interval.
If the value is `0`, substitute `interval_sec`.

### Version Detection

```python
is_v2  = "row_stride" in header
stride = header.get("row_stride", header["channels"] * 2)
```

### Row Count

```python
n_rows = (file_size - (8 + hlen)) // stride
```

If `saved_rows` in the header is `0` (unfinalised segment), compute `n_rows`
from the formula above.

---

## Spectrum Data

Each channel value in a row is a **delta** of the cumulative spectrum: the number of
pulses registered during this interval. Type `uint16` — values `0` to `65535`.

### Absolute Spectrum (sum over all rows)

```python
absolute = [0] * channels
for row in rows:
    for ch in range(channels):
        absolute[ch] += row[ch]
```

### Count Rate (counts/s) for Row i

```python
dur_i = duration[i] if duration[i] > 0 else interval_sec
rate  = [row[i][ch] / dur_i for ch in range(channels)]
```

---

## Row Timestamps

```
t[0] = started_at
t[i] = started_at + sum(duration[0..i-1])
```

For any row where `duration[j] == 0`, substitute `interval_sec` in the sum.

In v1, `duration[j] == interval_sec` for all rows.

---

## Energy Calibration: Channel → keV

If `calibration` is present, energy is computed as a polynomial:

```
E(ch) = a[0] + a[1]·ch + a[2]·ch² + …
```

where `a = calibration` (coefficient array, index = polynomial degree).

Example from the header above: `E(ch) = 0.0 + 0.298·ch` — linear scale.

If absent, the energy scale is unknown; use channel number as the X axis.

---

## Python: Minimal Parser

```python
import json
import struct
from pathlib import Path

def read_aswf(path):
    """Read an .aswf file, return (header, rows, durations).

    rows       -- list of N tuples, each with `channels` uint16 values.
    durations  -- list of N uint16 values (0 = use interval_sec).
                  For v1 all values equal header["interval_sec"].
    """
    buf   = Path(path).read_bytes()
    magic = buf[:4]
    if magic != b"ASWF":
        raise ValueError(f"Not an ASWF file: magic={magic!r}")

    hlen   = struct.unpack_from("<I", buf, 4)[0]
    header = json.loads(buf[8:8 + hlen].decode("utf-8"))

    ch     = header["channels"]
    stride = header.get("row_stride", ch * 2)
    is_v2  = "row_stride" in header

    payload = buf[8 + hlen:]
    n_rows  = len(payload) // stride

    rows      = []
    durations = []
    for i in range(n_rows):
        off  = i * stride
        row  = struct.unpack_from(f"<{ch}H", payload, off)
        rows.append(row)
        if is_v2:
            dur = struct.unpack_from("<H", payload, off + ch * 2)[0]
        else:
            dur = header["interval_sec"]
        durations.append(dur)

    return header, rows, durations


def row_timestamp(header, durations, index):
    """Unix timestamp of the start of row `index`."""
    ts = header["started_at"]
    iv = header["interval_sec"]
    for j in range(index):
        ts += durations[j] if durations[j] > 0 else iv
    return ts


def channel_to_kev(header, ch):
    """Energy of channel ch in keV, or None if no calibration."""
    cal = header.get("calibration")
    if not cal:
        return None
    return sum(a * ch**i for i, a in enumerate(cal))
```

---

## Device HTTP API

Segments are stored on the device's Flash and accessible over HTTP.

### List Segments

```
GET /api/waterfall/segments
```

Response `200 application/json`:

```json
{
  "segments": [
    { "name": "seg_00000.aswf", "size": 1056870, "finalized": true  },
    { "name": "seg_00001.aswf", "size": 524904,  "finalized": false }
  ],
  "ring_capacity": 64,
  "seg_count": 2
}
```

| Field       | Description |
|-------------|-------------|
| `name`      | Filename, used in the download request |
| `size`      | File size in bytes |
| `finalized` | `false` — segment still open (being written); header has `saved_rows=0` |

An unfinalised segment (`finalized: false`) can still be read; compute row count
from file size, not `saved_rows`.

### Download a Segment

```
GET /api/waterfall/segment?name=seg_00000.aswf
Authorization: Basic <base64(login:password)>
```

Response `200 application/octet-stream` — binary `.aswf` file.

### Delete a Segment (confirm receipt)

```
POST /api/waterfall/segment/delete?name=seg_00000.aswf
Authorization: Basic <base64(login:password)>
```

Response `200` — file deleted from Flash.

---

## Segment Ring

The device keeps a bounded number of finalised segments. When the ring is full,
the oldest segment is deleted automatically. The currently open segment
(`finalized: false`) does not count toward the limit.

Each segment holds up to `64` rows (~1 MB payload) and covers at most
10 minutes of recording regardless of interval.

---

## Merging Segments

To reconstruct a continuous file for a long recording period:

1. Fetch all segments (`GET /api/waterfall/segment?name=…`).
2. Sort by `started_at` from each header.
3. Concatenate payloads in chronological order.
4. Take metadata (`calibration`, `serial`, `interval_sec`) from the first segment.
5. Recompute `saved_rows` = sum of row counts from all segments.

Example:

```python
import json, struct
from pathlib import Path

def merge_aswf(paths_sorted, out_path):
    HDR_RESERVE = 4096
    files  = [Path(p).read_bytes() for p in paths_sorted]
    first  = files[0]
    hlen   = struct.unpack_from("<I", first, 4)[0]
    hdr    = json.loads(first[8:8 + hlen].decode("utf-8"))
    stride = hdr.get("row_stride", hdr["channels"] * 2)

    payload = b""
    for buf in files:
        h2 = struct.unpack_from("<I", buf, 4)[0]
        payload += buf[8 + h2:]

    total_rows    = len(payload) // stride
    hdr["saved_rows"] = total_rows
    hdr["saved_at"]   = 0  # unknown for manual merge

    hdr_bytes = json.dumps(hdr, ensure_ascii=False).encode("utf-8")
    hdr_bytes = hdr_bytes.ljust(HDR_RESERVE)

    with open(out_path, "wb") as f:
        f.write(b"ASWF")
        f.write(struct.pack("<I", HDR_RESERVE))
        f.write(hdr_bytes)
        f.write(payload)
```

---

## Edge Cases

| Situation | Behaviour |
|-----------|-----------|
| `saved_rows == 0` | Segment unfinalised. Compute row count from file size. |
| `saved_at == 0`   | Finalisation time unknown (open segment or manual merge). |
| `duration == 0`   | Actual live time unknown. Substitute `interval_sec`. |
| Unknown JSON keys | Ignore (future versions may add fields). |
| `hlen` ≠ 4096     | Reserved for future use. Always use the actual `hlen` from the file. |
| Truncated last row | `len(payload) % stride != 0` → discard the incomplete tail. |

---

## v3 — Self-Describing Rows (Extended Format)

v3 replaces the fixed row layout with a fully self-describing `row_fields` array in the header.
Each row may carry arbitrary typed fields: spectrum, duration, per-row timestamp, GPS coordinates,
dose rate, and any future extension — without breaking older parsers that ignore unknown fields.

### File Layout (v3)

```
ASWF(4) + hlen(4) + JSON(hlen) + baseline_section(B) + payload(N rows)
```

`B = baseline.count × 4` (zero when no `baseline` key in header).  
`payload_offset = 8 + hlen + B`.

### v3 Header Fields

| Key            | Type             | v3   | Description |
|----------------|------------------|:----:|-------------|
| `version`      | int              | yes  | `3` |
| `row_fields`   | array of objects | yes  | Field descriptors — see below |
| `row_stride`   | int              | no*  | Row size in bytes; **absent** when `compressed=true` |
| `compressed`   | bool             | no   | `true` → RLE-encoded rows (default `false`) |
| `baseline`     | object           | no   | `{"count": N}` — N uint32 LE values follow JSON header |

(*) Required for uncompressed v3; absent for compressed.

#### `row_fields` descriptor

```json
{
  "name":   "spectrum",
  "dtype":  "uint16",
  "offset": 0,
  "count":  8192
}
```

| Field    | Description |
|----------|-------------|
| `name`   | `"spectrum"`, `"duration"`, `"timestamp"`, `"latitude"`, `"longitude"`, `"dose_rate_usv_h"`, or any future name |
| `dtype`  | `"uint16"`, `"uint32"`, `"float32"` |
| `offset` | Byte offset of the field **within each row** (uncompressed); in compressed mode fields follow the RLE spectrum sequentially in offset-sort order |
| `count`  | Number of elements; present for `spectrum` (= `channels`); scalar fields omit or set `1` |

### Baseline Section

If the header contains `"baseline": {"count": N}`, a binary block of `N × 4` uint32 LE values
is inserted between the JSON area and the payload. This represents the cumulative spectrum
accumulated before the current session started (used for background subtraction).

```
payload_offset = 8 + hlen + (baseline.count × 4)
```

### Uncompressed v3

`row_stride` is required. Each row is `row_stride` bytes; fields are at their `offset` positions.
The spectrum occupies bytes `[0 .. channels×2 - 1]`.

### RLE-Compressed v3 (`compressed: true`)

`row_stride` is absent. Each row in the payload is encoded as:
1. **RLE spectrum** (variable length) — see encoding below.
2. **Non-spectrum fields** in ascending `offset` order, each at its natural dtype width.

#### RLE Encoding

Each element is a uint16 LE word:

| Word value         | Meaning |
|--------------------|---------|
| `v < 0x8000`       | Literal channel value `v` |
| `0x8000 ≤ v < 0xFFFF` | `v & 0x7FFF` consecutive zero channels |
| `0xFFFF`           | Reserved — parser must raise an error |

### Supported `name` Values (v3)

| Name               | dtype     | Description |
|--------------------|-----------|-------------|
| `spectrum`         | uint16    | Per-interval counts, `channels` elements |
| `duration`         | uint16    | Actual live time, seconds (0 → use `interval_sec`) |
| `timestamp`        | uint32    | Unix timestamp of this row (UTC, epoch seconds); overrides cumsum when > 0 |
| `latitude`         | float32   | GPS latitude (degrees); NaN if no fix |
| `longitude`        | float32   | GPS longitude (degrees); NaN if no fix |
| `dose_rate_usv_h`  | float32   | Dose rate, µSv/h; NaN if unavailable |

### Example v3 Header (uncompressed)

```json
{
  "format":       "atomspectra-waterfall",
  "version":      3,
  "channels":     8192,
  "dtype":        "uint16",
  "byte_order":   "little",
  "interval_sec": 60,
  "started_at":   1783157403,
  "saved_rows":   128,
  "saved_at":     1783165103,
  "serial":       "AS-003",
  "calibration":  [0.0, 0.298, 0.0],
  "row_stride":   16406,
  "baseline":     {"count": 8192},
  "row_fields": [
    {"name": "spectrum",       "dtype": "uint16",  "offset": 0,     "count": 8192},
    {"name": "duration",       "dtype": "uint16",  "offset": 16384},
    {"name": "dose_rate_usv_h","dtype": "float32", "offset": 16386},
    {"name": "latitude",       "dtype": "float32", "offset": 16390},
    {"name": "longitude",      "dtype": "float32", "offset": 16394},
    {"name": "timestamp",      "dtype": "uint32",  "offset": 16398},
    {"name": "dose_rate_msvh", "dtype": "float32", "offset": 16402}
  ]
}
```

---

## Format Version History

| Version | Changes |
|---------|---------|
| v1      | 16384 bytes per row. No duration field. `row_stride` absent from header. |
| v2      | +2-byte uint16 LE duration appended to each row. `row_stride=16386`, `row_time` added to header. |
| v3      | Self-describing `row_fields`; optional `baseline` section; optional RLE compression; per-row `timestamp`, GPS, and `dose_rate_usv_h`. |
| v6      | `row_seq`, `rec_session`, `row_flags` per row; `hdr_crc32` in the header; 64-byte segment trailer `ASWT`; losses counted by continuous row number. See the "v6" section below. |

---

## v6 — Recording Integrity and End-to-End Row Numbering

v6 keeps the self-describing row layout of v3 (`row_fields`, `row_stride`) and adds means of detecting loss and corruption: row numbering within a recording session, row and header checksums, flags giving the cause of a gap, and a 64-byte trailer at the end of the file. Spectrum data and the `duration`, `timestamp`, `latitude`, `longitude`, `dose_rate`, `temperature` fields are read at the offsets given in `row_fields`, as in v3.

### File Layout (v6)

```
ASWF(4) + hlen(4) + JSON(hlen) + baseline_section(B) + payload(R rows of S bytes) + trailer(64)
```

`P = 8 + hlen + B` is the offset of the first row; `B = baseline.channels × 4` (32768 for `channels = 8192`; 0 if there is no `baseline` key). `S = row_stride`, `R = (file size − P) // S`. The trailer is present in a finalized segment and in an `export` file; an open or interrupted segment has none. A reader takes `P` from the header, not from a constant. `row_stride` must equal `offset(crc32) + 4` from `row_fields` (16426 in v6) and be greater than 64: a file where this does not hold is not v6, because with `S ≤ 64` the trailer cannot be told apart from rows by the division remainder.

### v6 Row (`row_stride = 16426`)

| Field         | Type          | Size  | Offset | Description |
|---------------|---------------|------:|-------:|-------------|
| `spectrum`    | uint16[8192]  | 16384 | 0      | Counts per interval, clipped at 65535 |
| `duration`    | uint16        | 2     | 16384  | Row duration by instrument time, s |
| `timestamp`   | uint32        | 4     | 16386  | Unix time of the **end** of the interval; 0 when bit 6 of `row_flags` is set |
| `latitude`    | float32       | 4     | 16390  | NaN — no data |
| `longitude`   | float32       | 4     | 16394  | NaN — no data |
| `dose_rate`   | float32       | 4     | 16398  | µSv/h; NaN — no data |
| `temperature` | float32       | 4     | 16402  | Detector temperature, °C; NaN — no data |
| `rec_session` | uint32        | 4     | 16406  | Recording session identifier |
| `row_seq`     | uint32        | 4     | 16410  | Row number within the session, from 0 |
| `row_flags`   | uint16        | 2     | 16414  | Flags, see below |
| `sat_ch`      | uint16        | 2     | 16416  | Number of channels whose increment over the row exceeded 65535 |
| `sat_lost`    | uint32        | 4     | 16418  | Sum of the clipped counts over all channels (saturating at 0xFFFFFFFF) |
| `crc32`       | uint32        | 4     | 16422  | zlib CRC32 of row bytes `[0, 16422)` |

A reader takes the actual offsets from `row_fields`; the `crc32` descriptor carries `"covers": 16422`, and `timestamp` carries `"meaning": "row_end"`.

#### `row_flags` bits

| Bit | Name             | Meaning |
|----:|------------------|---------|
| 0   | SAT              | `sat_ch > 0` |
| 1   | ZERO_AFTER_RESET | never set: the board does not write a zero row after an instrument reset; reserved, a reader ignores it |
| 2   | RESYNC_BEFORE    | the reference spectrum was resynchronized before this row without writing a row: counts between them are lost |
| 3   | DEV_TIME_BACK    | instrument time went backwards, `duration = 0` |
| 4   | GAP_BEFORE       | a gap in `row_seq` precedes the row; the cause is in bits 8–11; in a segment the bit is set only on row 0, in an `export` on any row |
| 5   | SESSION_FIRST    | the first row of the session actually written (segment only) |
| 6   | CLOCK_UNSYNCED   | the device clock is not synchronized, `timestamp = 0` |
| 7   | REBOOT_BEFORE    | the session was started by a reboot; set together with bit 5 |
| 8   | GAP_RING         | ring buffer overflow (in `export`: the row was evicted before delivery) |
| 9   | GAP_OPEN_FAIL    | the segment failed to open |
| 10  | GAP_WRITE_FAIL   | row write failure |
| 11  | GAP_PERSIST      | persistent storage was switched off |
| 12  | GAP_TAIL_LOST    | tail lost at reset; `row_seq` is not broken, bit 4 is not set |
| 13  | GAP_SHUTDOWN     | never set in rows; occurs only in `gap_causes` of the header |
| 14  | —                | reserved, 0 in rows; CLEARED occurs only in `gap_causes` of the header |
| 15  | DEVICE_RESET     | the instrument cleared its accumulation in this row; the row is counted from zero |

In an `export`, of bits 4 and 8–11 only 4 and 8 occur (eviction during delivery); bits 5 and 7 are never set in an `export`.

#### Row content used for duplicate comparison

The row content is bytes `[0, 16414)` and `[16416, 16422)`, i.e. all fields except `row_flags` and `crc32`: an `export` and a segment may set different bits for the same row, so a comparison by `crc32` would report a false conflict.

### New Header Keys (v6)

`version = 6`. The v5 header keys are retained. The new keys are appended to the end of the JSON in the order of the table; a reader ignores unknown keys.

| Key                      | Type          | Present in | Description |
|--------------------------|---------------|------------|-------------|
| `kind`                   | string        | all        | `"segment"`, `"export"` or `"stitched"` (the last is written by the stitching receiver) |
| `rec_session`            | uint32        | segment, export | recording session; must equal the field of every row (except `stitched`) |
| `row_seq_first`          | uint32        | segment    | `row_seq` of the first row; must equal row 0 |
| `prev_rec_session`       | uint32        | segment, only if the session changed between it and the preceding segment | session of the preceding segment |
| `prev_seg_seq`           | uint32        | segment    | `seg_seq` of the preceding segment (`seg_seq − 1`), if it is known |
| `prev_fin_err`           | uint32, mask  | segment    | finalization outcome of segment `prev_seg_seq`: bit 0 — `fflush`, 1 — `fsync`, 2 — `fclose`, 3 — size differs from the expected one, 4 — row write failure, 5 — row `fsync` failure, 6 — not finalized. No key — outcome unknown |
| `gap_causes`             | uint32, mask  | segment    | bits 8–11, 13 and 14 (there is no bit 12): 8–11 — the same causes as in `row_flags`; bit 13 (GAP_SHUTDOWN) — rows left unwritten at a controlled reboot; bit 14 (CLEARED) — erased by the operator |
| `rows_lost_before`       | uint32        | segment    | number of rows of this session known to the device to be lost since the last written one |
| `prev_session_rows_lost` | uint32        | first segment of a session | number of rows of the previous session left unwritten at stop or at a controlled reboot. Written only if the last segment of the previous session was finalized successfully; otherwise absent |
| `cleared_seq_min`, `cleared_seq_max` | uint32 | segment, only with bit 14 | range of `seg_seq` of segments erased by the operator; gaps within it are not a loss |
| `sat_policy`             | string        | all        | `"clip"` — clipping at 65535 |
| `baseline_crc32`         | uint32        | segment    | CRC32 of bytes `[8 + hlen, P)` (the baseline section) |
| `hdr_crc32`              | uint32        | all        | the **last key**; see the next section |

The header of `kind = "stitched"` (a stitched file, written by the receiver) does not contain `rec_session`, `row_seq_first`, `prev_rec_session`, `prev_seg_seq`, `prev_fin_err`, `gap_causes`, `rows_lost_before`, `prev_session_rows_lost`, `cleared_seq_min`, `cleared_seq_max`, `seg_seq`, `total_at_open`, `baseline_crc32`; `hdr_crc32` is recomputed by the receiver, and the "header field = row field" checks do not apply to such a file.

### Header CRC (`hdr_crc32`)

`hdr_crc32` is the last JSON key. It is the zlib CRC32 of file bytes `[0, 8 + pos)`, where `pos` is the position of the substring `,"hdr_crc32":` in the parsed JSON object (the last occurrence is taken; the JSON is parsed as the first complete object, and the remainder need not consist of spaces). It covers the `ASWF` signature, the `hlen` field, and the whole JSON up to the comma before this key. The key itself, the space padding, and the baseline section are not covered (the baseline section is checked by `baseline_crc32`).

- If the key is present, it is verified regardless of the value of `version`.
- If `row_fields` contains `row_seq`, the key is mandatory; its absence is treated as header corruption.
- A mismatch means the header is damaged.

### ASWT Trailer (64 bytes)

The trailer is written at the end of a finalized segment and of an `export` file. All numbers are little-endian.

| Field           | Type     | Offset | Content |
|-----------------|----------|-------:|---------|
| `magic`         | char[4]  | 0      | `"ASWT"` |
| `trailer_ver`   | uint16   | 4      | `1` |
| `trailer_len`   | uint16   | 6      | `64` |
| `rows`          | uint32   | 8      | number of rows `R` |
| `row_seq_first` | uint32   | 12     | `row_seq` of the first row of the file |
| `row_seq_last`  | uint32   | 16     | `row_seq` of the last row of the file |
| `seg_seq`       | uint32   | 20     | as in the header; 0 for `export` |
| `rec_session`   | uint32   | 24     | as in the header |
| `hdr_crc32`     | uint32   | 28     | as in the header |
| reserved        | —        | 32     | 4 bytes, 0 |
| `sat_rows`      | uint32   | 36     | number of rows with bit 0 set |
| `sat_lost_total`| uint32   | 40     | sum of `sat_lost` |
| `rows_lost_in`  | uint32   | 44     | segment: 0 (a segment is closed at a gap); `export`: number of rows evicted during delivery |
| `seg_flags`     | uint32   | 48     | bit 0 — the segment was closed because `interval_sec` or the calibration changed; the rest 0; 0 for `export` |
| `saved_at`      | uint32   | 52     | finalization time or 0 |
| reserved        | —        | 56     | 4 bytes, 0 |
| `trailer_crc32` | uint32   | 60     | zlib CRC32 of trailer bytes `[0, 60)` |

The `awf` loader accepts a trailer as valid if all of the following hold: exactly 64 bytes follow the last row; `magic = "ASWT"`, `trailer_ver = 1`, `trailer_len = 64`; `trailer_crc32` matches; `rows` equals the number of rows in the file; the trailer `hdr_crc32` equals the header key; `rec_session` equals the header (for `segment` and `export`); `seg_seq` equals the header (for `segment`) or 0 (otherwise); for a non-empty file `row_seq_last` equals `row_seq` of the last row. The loader does not cross-check `sat_rows`, `sat_lost_total`, `rows_lost_in`, `seg_flags`.

### End-to-End Row Numbering and the Loss Rule

Within a recording session (`rec_session`), rows are numbered `row_seq` = 0, 1, 2, … with no gaps in the numbering; a new session starts when recording is started, when it is cleared, and when it is restored after a reboot. In a `kind = "segment"` file, `row_seq` of the first row equals `row_seq_first`, and each following row is greater than the previous one by 1 (modulo 2^32); bit 4 is allowed only on row 0 (in an `export`, on any row); `rec_session` of every row equals the header.

Losses are counted by the pair (`rec_session`, `row_seq`), not by time:

- a gap in `row_seq` within a session means `row_seq[i] − row_seq[i−1] − 1` rows are lost;
- the first received row of a session with `row_seq = k > 0` and without bit 5 means k rows of the session were not received; with bit 5 these are k rows lost on the board before the first write: the row also carries bit 4 with the cause in bits 8–11, and `rows_lost_before` of the header equals k (with cause 11 the writing was switched off deliberately);
- a row with an invalid `crc32` is not taken into account by key: its key cannot be trusted either;
- a row key (`rec_session`, `row_seq`) with the same content is a duplicate (discarded); with different content it is a conflict (kept and reported);
- a `row_seq` smaller than one already seen in the session is a reordering (the `awf` loader also counts rows whose `row_seq` is not greater than the previous one).

**`awf` behaviour.** For the first received row of a session with `row_seq = k > 0` the loader departs from the letter of the rule: if the file is an `export` or `row_seq_first` in the header equals `row_seq` of row 0, the initial gap is not counted as a loss of the file, because the preceding rows lie in other files.

The `awf` loader converts losses to seconds as `missing_rows × interval_sec` and reports the total number of rows lost by `row_seq`.

### Joints of Legacy Stitching

A stitched file assembled by a receiver unaware of v6 keeps `kind = "segment"` in its header. Such a file is considered stitched if there is no valid trailer and at least one of the following holds:

- the number of rows `R > 64`;
- `rec_session` changes within the file;
- the continuity of `row_seq` is broken;
- row `i > 0` has bit 4, 5 or 7 set.

The places where the row-level condition holds are "joints". A joint is a stitching boundary, not a device defect; only per-row fields are verified in a stitched file. The `awf` loader reports a list of joints (up to 256) and the `stitched_legacy` flag.

### Time Base

- The time axis is built from the first row with bit 6 **cleared** and `timestamp > 0`, not from `started_at` of the header: row start = `timestamp − duration`; the axis origin is the start of that row.
- A `timestamp` that does not increase while bit 6 is clear gives the warning "clock was set back", not a data defect.
- In v3–v5 files `timestamp` means something else: in a segment it is the time of writing to storage; in a v5 `export` it is the computed row start. In v6 `timestamp` is the end of the interval.

### Reader Behaviour When the Trailer Is Absent

A missing or invalid trailer does not reject the file: rows are protected by their own `crc32`, so all `R = (size − P) // S` whole rows are read, and the remainder `rem = (size − P) % S` is discarded.

- `rem = 0` — no trailer (the segment is open or interrupted); `rem = 64` — a trailer is present and is verified; any other remainder is a truncated tail.
- A segment without a valid trailer is **unconfirmed**: its rows are intact by CRC, but completeness is not guaranteed. A corrupted trailer is indistinguishable from an interrupted segment.
- A segment is confirmed if it has a valid trailer and bits 0–3 are clear in `prev_fin_err` of the next segment; if the key is absent and the trailer is valid, the segment is confirmed by the trailer. Any set bit among 0–3 means the segment is unconfirmed; bit 6 means the segment was closed without finalization, there is no trailer, the rows are intact by CRC.
- The `awf` loader reports the trailer state: `valid`, `invalid` (a tail exists but verification failed) or `absent`. For legacy readers (v3–v5) the 64-byte trailer is shorter than a row and is discarded as an incomplete tail.

### Session Baseline

The baseline is written when a segment is opened and is the same in all segments of one session (checked by equality of `baseline_crc32`); it differs between sessions. The absolute accumulated instrument spectrum at row `i` equals the session `baseline` plus the sum of the session rows up to and including `i`, but only up to the first row with bit 15 (DEVICE_RESET), 2 (RESYNC_BEFORE) or 12 (GAP_TAIL_LOST): after an instrument reset the sum is counted from the row with bit 15, and after bit 2 or 12 the sum is underestimated by an unknown amount. Clipped counts (`sat_lost`) are not returned to the spectrum. Count rate, the spectrum of a row or window, the sum over an interval and the integrity checks do not need the baseline.
