"""64-Maze Blitz: single-int bit-parallel bidirectional BFS + corridor walk.

Reads a batch of mazes (from /input/<id>.in when run under the harness,
otherwise from stdin) and writes one shortest-path length per maze
(to /output/<id>.out under the harness, otherwise to stdout).

Algorithm: bidirectional breadth-first search where the whole grid is ONE
Python int used as a bitset (bit r*(C+1)+c = cell (r, c); the extra bit
per row is a guard that stops left/right moves wrapping between rows).
One frontier layer is advanced with a handful of big-int ops on the
whole grid at once, which is far cheaper than touching every cell.  The
two sides expand in turns, so a search that can only fail (a pocketed S
or E) ends as soon as the small side is exhausted.

The open-cell bitset is built from the input bytes with a SWAR gather
(bit 8k -> bit k in doubling stages), which runs in C-level big-int ops.

Corridor walk: when a side's frontier shrinks to a single cell, the rest
of the forced corridor is walked directly instead of paying a whole BFS
layer per step.  Straight horizontal runs are jumped in one go (the run
end and any side branch are found with C-level bytes scans, and the
run's cells are checked and marked in bulk), which is what makes long
serpentine corridors cheap.  A walk stops at a branch, a dead end
(unreachable), the exit, or the other side's frontier.
"""

import os
import re
import sys

# byte -> 1 if the cell is open ('.', 'S', 'E'), 0 if it is a wall ('#')
_TAB = bytes(0 if i == 35 else 1 for i in range(256))

_NONWALL = re.compile(rb"[^#]")

_MASKS = {}


# Largest grid the spec allows: 120 rows x (120 cols + 1 guard bit).
_MAX_TOTAL = 120 * 121


def _stage_mask(keep, block):
    """Mask keeping the low `keep` bits of every `block`-bit group.

    Built once per (keep, block) for the largest grid and reused for
    every maze: the pattern repeats from bit 0, so the low bits are the
    same for any smaller grid, and _gather trims to the real total.
    """
    key = (keep, block)
    m = _MASKS.get(key)
    if m is None:
        pat = ((1 << keep) - 1).to_bytes((keep + 7) // 8, "little") + b"\x00" * (
            block // 8 - (keep + 7) // 8
        )
        reps = (8 * _MAX_TOTAL + block - 1) // block + 1
        m = int.from_bytes(pat * reps, "little")
        _MASKS[key] = m
    return m


def _gather(x, total):
    """Compress a spread int (bit 8k set iff cell k is open) to bit-per-cell.

    Doubling SWAR stages: stage with keep=K moves the bits of each group
    of K cells next to each other (shift 7*K/2, mask low K bits per
    8K-bit block), until one group holds every cell.
    """
    keep = 2
    while True:
        shift = 7 * keep // 2
        block = 8 * keep
        x = (x | (x >> shift)) & _stage_mask(keep, block)
        if keep >= total:
            break
        keep <<= 1
    return x & ((1 << total) - 1)


def _range_bits(vb, start, length):
    """The `length` bits of packed bytearray vb starting at bit `start`."""
    if length <= 0:
        return 0
    a = start >> 3
    b = (start + length - 1) >> 3
    v = int.from_bytes(vb[a:b + 1], "little") >> (start & 7)
    return v & ((1 << length) - 1)


def _range_set(vb, start, length):
    """Set `length` bits of packed bytearray vb starting at bit `start`."""
    if length <= 0:
        return
    a = start >> 3
    b = (start + length - 1) >> 3
    v = int.from_bytes(vb[a:b + 1], "little")
    v |= ((1 << length) - 1) << (start & 7)
    vb[a:b + 1] = v.to_bytes(b + 1 - a, "little")


def _branch(rows, r, c_lo, c_hi, rightmost):
    """Column in [c_lo, c_hi) whose cell above/below row r is open.

    Returns the first such column (or the last one when rightmost), or
    None when the whole strip beside the run is wall.
    """
    if c_lo >= c_hi:
        return None
    best = None
    for rr in (r - 1, r + 1):
        if 0 <= rr < len(rows):
            seg = rows[rr][c_lo:c_hi]
            if seg.count(35) != len(seg):
                if rightmost:
                    m = _NONWALL.search(seg[::-1])
                    if m is not None:
                        j = c_hi - 1 - m.start()
                        if best is None or j > best:
                            best = j
                else:
                    m = _NONWALL.search(seg)
                    if m is not None:
                        j = c_lo + m.start()
                        if best is None or j < best:
                            best = j
    return best


def _walk(pos, depth, vis, other_f, target_pos, other_depth,
          g, w, s, nbytes, rows, r_count, c_count):
    """Walk a forced corridor while this side's frontier is one cell.

    pos: bit index of the single frontier cell.  depth: its distance from
    this side's start.  vis: this side's visited bitset (one int).
    other_f: the other side's current frontier bitset (one int).
    target_pos: the other side's start cell, as a bit index.  g: flat
    padded grid (bytearray, '#' is a wall), row width w.  s: bit stride
    between rows (C+1).  nbytes: byte length of a packed bitset.  rows:
    the maze rows as bytes.  r_count, c_count: maze dimensions.

    Returns (answer, pos, depth, vis, f): answer is None when the walk
    stops at a branch (the frontier is then the single cell at (pos,
    depth), with vis/f updated), otherwise the shortest path length, or
    -1 when the side is exhausted (vis/f are None then).
    """
    vb = bytearray(vis.to_bytes(nbytes, "little"))
    ob = bytearray(other_f.to_bytes(nbytes, "little"))
    r, c = divmod(pos, s)
    idx = (r + 1) * w + (c + 1)
    pidx = -1
    d = depth
    h_run = 0
    while True:
        cand = None
        # up
        np_ = pos - s
        ni = idx - w
        if ni != pidx and g[ni] != 35 and not ((vb[np_ >> 3] >> (np_ & 7)) & 1):
            cand = (np_, r - 1, c, ni, -w)
        # down
        np_ = pos + s
        ni = idx + w
        if ni != pidx and g[ni] != 35 and not ((vb[np_ >> 3] >> (np_ & 7)) & 1):
            if cand is not None:
                break
            cand = (np_, r + 1, c, ni, w)
        # left
        np_ = pos - 1
        ni = idx - 1
        if ni != pidx and g[ni] != 35 and not ((vb[np_ >> 3] >> (np_ & 7)) & 1):
            if cand is not None:
                break
            cand = (np_, r, c - 1, ni, -1)
        # right
        np_ = pos + 1
        ni = idx + 1
        if ni != pidx and g[ni] != 35 and not ((vb[np_ >> 3] >> (np_ & 7)) & 1):
            if cand is not None:
                break
            cand = (np_, r, c + 1, ni, 1)
        if cand is None:
            return -1, pos, d, None, None
        np_, nr, nc, ni, step = cand
        # Try to jump a straight horizontal run.
        if step == 1 or step == -1:
            if h_run >= 1:
                jumped = _jump_run(
                    pos, d, idx, vb, ob, target_pos, other_depth,
                    rows, r, c, step, r_count, c_count,
                )
                if jumped is not None:
                    ans, d, pos, c, idx, pidx, h_run = jumped
                    if ans is not None:
                        return ans, pos, d, None, None
                    continue
            h_run += 1
        else:
            h_run = 0
        d += 1
        vb[np_ >> 3] |= 1 << (np_ & 7)
        if np_ == target_pos:
            return d, pos, d, None, None
        if (ob[np_ >> 3] >> (np_ & 7)) & 1:
            return d + other_depth, pos, d, None, None
        pidx = idx
        idx = ni
        pos = np_
        r, c = nr, nc
    return None, pos, d, int.from_bytes(vb, "little"), 1 << pos


def _jump_run(pos, d, idx, vb, ob, target_pos, other_depth,
              rows, r, c, step, r_count, c_count):
    """Jump a straight horizontal run starting at (r, c), moving `step`.

    The caller has already found the single next cell in that direction,
    so the run ahead is open.  Returns None when the run is too short to
    jump, otherwise a 7-tuple (answer, d, pos, c, idx, pidx, h_run):
    answer is None unless the jump settles the maze (exit / meeting
    found); the rest is the walk state after the jump.
    """
    row = rows[r]
    if step == 1:
        end = row.find(b"#", c + 1)
        if end < 0:
            end = c_count
        if end - 1 - c < 4:
            return None
        last = end - 1
        bpos = _branch(rows, r, c + 1, end - 1, False)
        if bpos is not None and bpos - 1 < last:
            last = bpos - 1
        length = last - c  # cells to move right
        if length < 4:
            return None
        start_bit = pos + 1
        # Distance (in steps from the current cell) of the first visited
        # cell inside the run.  A visited cell can only end the run:
        # everything past it is visited too (BFS layering, the frontier
        # being a single cell), so the exit and the meeting point must
        # lie before it when they are in the run at all.
        v = _range_bits(vb, start_bit, length)
        f_v = (v & -v).bit_length() if v else length
        if pos < target_pos <= pos + f_v:
            return (d + (target_pos - pos), d, pos, c, idx, -1, 0)
        m = _range_bits(ob, start_bit, length)
        if m:
            f = (m & -m).bit_length() - 1
            if 1 + f <= f_v:
                return (d + 1 + f + other_depth, d, pos, c, idx, -1, 0)
        if f_v < length:
            if f_v - 1 < 4:
                return None
            length = f_v - 1
        _range_set(vb, start_bit, length)
        return (None, d + length, pos + length, c + length,
                idx + length, idx + length - 1, length)
    else:
        end = row.rfind(b"#", 0, c)
        if c - (end + 1) < 4:
            return None
        last = end + 1
        bpos = _branch(rows, r, end + 2, c, True)
        if bpos is not None and bpos + 1 > last:
            last = bpos + 1
        length = c - last  # cells to move left
        if length < 4:
            return None
        start_bit = pos - length
        v = _range_bits(vb, start_bit, length)
        # Bit i of the range is the cell `length - i` steps away, so the
        # nearest visited cell is the highest set bit.
        f_v = length - (v.bit_length() - 1) if v else length
        if pos - f_v <= target_pos < pos:
            return (d + (pos - target_pos), d, pos, c, idx, -1, 0)
        m = _range_bits(ob, start_bit, length)
        if m:
            f = length - (m.bit_length() - 1)
            if f <= f_v:
                return (d + f + other_depth, d, pos, c, idx, -1, 0)
        if f_v < length:
            if f_v - 1 < 4:
                return None
            length = f_v - 1
        _range_set(vb, pos - length, length)
        return (None, d + length, pos - length, c - length,
                idx - length, idx - length + 1, length)


def _solve_maze(rows, r_count, s, e):
    """Shortest 4-directional path length from s to e, or -1.

    rows: list of bytes, one per grid row.  s, e: (row, col), 0-based.
    """
    sr, sc = s
    er, ec = e
    c_count = len(rows[0])
    s_stride = c_count + 1
    total = r_count * s_stride
    nbytes = (total + 7) // 8

    # Open-cell bitset for the whole grid, via the SWAR gather.  The
    # rows are joined with '#' (a wall byte, translating to 0) so the
    # guard bit between rows is closed.
    open_ = _gather(
        int.from_bytes((b"#".join(rows) + b"#").translate(_TAB), "little"),
        total,
    )

    # Flat padded grid for the corridor walk ('#' everywhere outside).
    w = c_count + 2
    g = bytearray(
        b"#" * w + b"".join(b"#" + row + b"#" for row in rows) + b"#" * w
    )

    spos = sr * s_stride + sc
    epos = er * s_stride + ec
    sbit = 1 << spos
    ebit = 1 << epos

    vis_a = f_a = sbit
    depth_a = 0
    vis_b = f_b = ebit
    depth_b = 0
    # Unvisited-open bitsets, kept in sync with vis (vis is always a
    # subset of the open cells, so open ^ vis is exactly the unvisited
    # open cells).  Expanding against unvis instead of `open & ~vis`
    # saves two big-int ops per BFS layer.
    unvis_a = open_ ^ sbit
    unvis_b = open_ ^ ebit

    # A start cell in a corridor walks before any BFS layer is paid for.
    ans, pos_a, depth_a, vis_a, f_a = _walk(
        spos, 0, vis_a, f_b, epos, 0, g, w, s_stride, nbytes,
        rows, r_count, c_count,
    )
    if ans is not None:
        return ans
    unvis_a = open_ ^ vis_a
    ans, pos_b, depth_b, vis_b, f_b = _walk(
        epos, 0, vis_b, f_a, spos, depth_a, g, w, s_stride, nbytes,
        rows, r_count, c_count,
    )
    if ans is not None:
        return ans
    unvis_b = open_ ^ vis_b

    expand_a = True
    while True:
        if expand_a:
            # Expand the S side one layer.
            nf = (
                ((f_a << 1) | (f_a >> 1) | (f_a << s_stride) | (f_a >> s_stride))
                & unvis_a
            )
            if nf & f_b:
                return depth_a + 1 + depth_b
            if not nf:
                return -1
            if nf & ebit:
                return depth_a + 1
            vis_a |= nf
            unvis_a ^= nf
            f_a = nf
            depth_a += 1
            if not (nf & (nf - 1)):
                pos_a = nf.bit_length() - 1
                ans, pos_a, depth_a, vis_a, f_a = _walk(
                    pos_a, depth_a, vis_a, f_b, epos, depth_b,
                    g, w, s_stride, nbytes, rows, r_count, c_count,
                )
                if ans is not None:
                    return ans
                unvis_a = open_ ^ vis_a
        else:
            # Expand the E side one layer (mirror image).
            nf = (
                ((f_b << 1) | (f_b >> 1) | (f_b << s_stride) | (f_b >> s_stride))
                & unvis_b
            )
            if nf & f_a:
                return depth_b + 1 + depth_a
            if not nf:
                return -1
            if nf & sbit:
                return depth_b + 1
            vis_b |= nf
            unvis_b ^= nf
            f_b = nf
            depth_b += 1
            if not (nf & (nf - 1)):
                pos_b = nf.bit_length() - 1
                ans, pos_b, depth_b, vis_b, f_b = _walk(
                    pos_b, depth_b, vis_b, f_a, spos, depth_a,
                    g, w, s_stride, nbytes, rows, r_count, c_count,
                )
                if ans is not None:
                    return ans
                unvis_b = open_ ^ vis_b
        expand_a = not expand_a


def solve_all(data):
    """Parse the whole input batch and return the list of answers."""
    lines = data.split(b"\n")
    n = len(lines)
    pos = 0
    # Skip any leading blank lines (defensive; the spec has none).
    while pos < n and not lines[pos]:
        pos += 1
    total = int(lines[pos])
    pos += 1
    answers = []
    for _ in range(total):
        while pos < n and not lines[pos]:
            pos += 1
        parts = lines[pos].split()
        pos += 1
        r_count = int(parts[0])
        c_count = int(parts[1])
        rows = []
        s = None
        e = None
        for r in range(r_count):
            row = lines[pos]
            pos += 1
            rows.append(row)
            col = row.find(b"S")
            if col >= 0:
                s = (r, col)
            col = row.find(b"E")
            if col >= 0:
                e = (r, col)
        answers.append(_solve_maze(rows, r_count, s, e))
    return answers


def main():
    # The harness mounts the case's input and output directories and
    # names them in the environment (MAKEFUN_INPUT_DIR /
    # MAKEFUN_OUTPUT_DIR): on the server's container they are /input
    # and /output, on the process driver they are host directories.
    # Fall back to /input and /output when run without the harness.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_path = None
    out_path = None
    if os.path.isdir(in_dir):
        names = sorted(
            name for name in os.listdir(in_dir) if name.endswith(".in")
        )
        if names:
            in_path = in_dir + "/" + names[0]
            out_path = out_dir + "/" + names[0][:-3] + ".out"
    if in_path is not None:
        with open(in_path, "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    text = "\n".join(str(a) for a in solve_all(data)) + "\n"
    if out_path is not None:
        os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
