import os
import sys
from collections import deque

sys.setrecursionlimit(10000)

# Exact Nurikabe: every white island holds exactly one clue and has that
# many cells; black sea cells are one connected group with no 2x2 block.
# Propagation: white-component analysis (size vs clue, frontier forcing,
# two islands never touch), 2x2-black rules, sea connectivity (all black
# cells reachable through black/unknown), isolated unknown -> black.
# Search branches on frontier cells, white first.


def solve_grid(grid, height, width):
    """grid: list of rows of tokens (digit string or '.').
    Return solved grid as list of rows of '#' / '.' chars, or None."""
    clue = [[0] * width for _ in range(height)]  # 0 = no clue
    for r in range(height):
        for c in range(width):
            if grid[r][c] != ".":
                clue[r][c] = int(grid[r][c])

    def neighbours(r, c):
        if r > 0:
            yield r - 1, c
        if r + 1 < height:
            yield r + 1, c
        if c > 0:
            yield r, c - 1
        if c + 1 < width:
            yield r, c + 1

    _NB = []
    for _r in range(height):
        for _c in range(width):
            _lst = []
            if _r > 0: _lst.append((_r - 1) * width + _c)
            if _r + 1 < height: _lst.append((_r + 1) * width + _c)
            if _c > 0: _lst.append(_r * width + _c - 1)
            if _c + 1 < width: _lst.append(_r * width + _c + 1)
            _NB.append(_lst)

    clue_flat = [clue[r][c] for r in range(height) for c in range(width)]
    _RANGE = range(height * width)
    _FULL_MASK = (1 << (height * width)) - 1

    def propagate(state):
        """state: bytearray of length H*W, 0 unknown, 1 white, 2 black.
        Returns False on contradiction. Mutates state."""
        changed = True
        first_round = True
        _nb = _NB
        _st = state
        _dq = deque
        right_edge = 0
        left_edge = 0
        for _r in range(height):
            right_edge |= 1 << (_r * width + width - 1)
            left_edge |= 1 << (_r * width)
        propagate._last_2x2_nblack = -1
        _new_blacks = []
        while changed:
            changed = False
            white_added = False
            black_added = False
            # --- label white components (flat indices) ---
            comp = [-1] * (height * width)
            comps = []  # (cells list[int], clue value or 0, clue count)
            for idx in _RANGE:
                if _st[idx] == 1 and comp[idx] == -1:
                    cells = []
                    clue_val = 0
                    clue_cnt = 0
                    stack = [idx]
                    comp[idx] = len(comps)
                    while stack:
                        ci = stack.pop()
                        cells.append(ci)
                        if clue_flat[ci]:
                            clue_cnt += 1
                            clue_val = clue_flat[ci]
                        for nb in _nb[ci]:
                            if _st[nb] == 1 and comp[nb] == -1:
                                comp[nb] = len(comps)
                                stack.append(nb)
                    comps.append((cells, clue_val, clue_cnt))
            # --- component rules ---
            for gid, (cells, clue_val, clue_cnt) in enumerate(comps):
                if clue_cnt > 1:
                    return False
                frontier = set()
                for ci in cells:
                    for nb in _nb[ci]:
                        if _st[nb] == 0:
                            frontier.add(nb)
                if clue_cnt == 1:
                    if len(cells) > clue_val:
                        return False
                    if len(cells) == clue_val:
                        for nb in frontier:
                            _st[nb] = 2
                            _new_blacks.append(nb)
                            black_added = True
                            changed = True
                    elif not frontier:
                        return False
                    elif len(frontier) <= clue_val - len(cells):
                        # distance-limited reachable set (only useful
                        # when the frontier alone cannot cover `need`)
                        need = clue_val - len(cells)
                        seen = bytearray(height * width)
                        for ci in cells:
                            seen[ci] = 1
                        dq = _dq((ci, 0) for ci in cells)
                        reachable = set()
                        while dq:
                            ci, depth = dq.popleft()
                            if depth == need:
                                continue
                            for nb in _nb[ci]:
                                if seen[nb]:
                                    continue
                                seen[nb] = 1
                                v = _st[nb]
                                if v == 0:
                                    reachable.add(nb)
                                    dq.append((nb, depth + 1))
                                elif v == 1 and comps[comp[nb]][2] == 0:
                                    reachable.add(nb)
                                    dq.append((nb, depth + 1))
                        if len(reachable) < need:
                            return False
                        if len(reachable) == need:
                            for nb in reachable:
                                if _st[nb] == 0:
                                    _st[nb] = 1
                                    white_added = True
                                    changed = True
                        elif len(reachable) <= need + 2:
                            for f in list(frontier):
                                seen = bytearray(height * width)
                                for ci in cells:
                                    seen[ci] = 1
                                dq = _dq((ci, 0) for ci in cells)
                                cnt = 0
                                while dq:
                                    ci, depth = dq.popleft()
                                    if depth == need:
                                        continue
                                    for nb in _nb[ci]:
                                        if seen[nb] or nb == f:
                                            continue
                                        seen[nb] = 1
                                        v = _st[nb]
                                        if v == 0:
                                            cnt += 1
                                            dq.append((nb, depth + 1))
                                        elif v == 1 and comps[comp[nb]][2] == 0:
                                            cnt += 1
                                            dq.append((nb, depth + 1))
                                if cnt < need:
                                    _st[f] = 1
                                    white_added = True
                                    changed = True
                                    break
                else:
                    if not frontier:
                        # labeling lagged: a white neighbour from another
                        # component set this round means it merges now
                        if any(_st[nb] == 1 and comp[nb] != gid
                               for ci in cells for nb in _nb[ci]):
                            continue
                        return False
                    # BFS through unknown/white to a clue cell
                    seen = bytearray(height * width)
                    for ci in cells:
                        seen[ci] = 1
                    dq = _dq(cells)
                    reached_clue = False
                    while dq:
                        ci = dq.popleft()
                        for nb in _nb[ci]:
                            if seen[nb]:
                                continue
                            seen[nb] = 1
                            v = _st[nb]
                            if v == 1 and clue_flat[nb]:
                                reached_clue = True
                                dq.clear()
                                break
                            if v != 2:
                                dq.append(nb)
                    if not reached_clue:
                        return False
            # --- cell-level rules ---
            for idx in _RANGE:
                if _st[idx] != 0:
                    continue
                comps_seen = []
                has_unknown_nb = False
                for nb in _nb[idx]:
                    v = _st[nb]
                    if v == 1:
                        gid = comp[nb]
                        if gid == -1:
                            gid = -2 if clue_flat[nb] else -3
                        if gid not in comps_seen:
                            comps_seen.append(gid)
                    elif v == 0:
                        has_unknown_nb = True
                if len(comps_seen) >= 2 and all(
                        gid == -2 or (gid >= 0 and comps[gid][2] == 1)
                        for gid in comps_seen):
                    _st[idx] = 2
                    _new_blacks.append(idx)
                    black_added = True
                    changed = True
                elif not has_unknown_nb and not comps_seen:
                    _st[idx] = 2
                    _new_blacks.append(idx)
                    black_added = True
                    changed = True
            # --- 2x2 rules: only when a black was added since the
            # last pass (the sea section adds blacks after this point) ---
            _nblack = _st.count(2)
            if first_round or _nblack != propagate._last_2x2_nblack:
                propagate._last_2x2_nblack = _nblack
                if first_round:
                    squares = ((r, c) for r in range(height - 1)
                               for c in range(width - 1))
                else:
                    seen_sq = set()
                    squares = []
                    for nb in _new_blacks:
                        _r, _c = divmod(nb, width)
                        for _dr in (-1, 0):
                            _rr = _r + _dr
                            if not (0 <= _rr < height - 1):
                                continue
                            for _dc in (-1, 0):
                                _cc = _c + _dc
                                if 0 <= _cc < width - 1 and (_rr, _cc) not in seen_sq:
                                    seen_sq.add((_rr, _cc))
                                    squares.append((_rr, _cc))
                _new_blacks.clear()
                for r, c in squares:
                    i00 = r * width + c
                    i01 = i00 + 1
                    i10 = i00 + width
                    i11 = i10 + 1
                    cnt2 = (_st[i00] == 2) + (_st[i01] == 2) \
                        + (_st[i10] == 2) + (_st[i11] == 2)
                    if cnt2 == 4:
                        return False
                    if cnt2 == 3:
                        for ii in (i00, i01, i10, i11):
                            if _st[ii] == 0:
                                _st[ii] = 1
                                white_added = True
                                changed = True
            # --- sea articulation + connectivity (bitmask dilation) ---
            if first_round or white_added or black_added:
                blacks_pre = None
                white_mask = 0
                black_mask = 0
                for ii in _RANGE:
                    v = _st[ii]
                    if v == 1:
                        white_mask |= 1 << ii
                    elif v == 2:
                        black_mask |= 1 << ii
                        if blacks_pre is None:
                            blacks_pre = [ii]
                        else:
                            blacks_pre.append(ii)
            else:
                blacks_pre = None
            if blacks_pre:
                pass
                allowed = (~white_mask) & _FULL_MASK
                _re = ~right_edge; _le = ~left_edge
                def flood(start_bit, allow, _re=_re, _le=_le,
                          _bm=black_mask, _w=width):
                    seen = start_bit
                    while True:
                        grow = (((seen & _re) << 1)
                                | ((seen & _le) >> 1)
                                | (seen << _w) | (seen >> _w)) \
                            & allow & ~seen
                        if not grow:
                            return seen
                        seen |= grow
                        if (seen & _bm) == _bm:
                            return seen
                start = blacks_pre[0]
                # allowed = non-white cells, so articulation results
                # only change when a white cell was added since the
                # last sea pass; black-only changes re-run the same floods
                if len(blacks_pre) >= 2 and (first_round or white_added):
                    for idx in _RANGE:
                        if _st[idx] != 0 or idx == start:
                            continue
                        if not any(_st[nb] == 2 for nb in _nb[idx]):
                            continue  # cut cells touch a black cell
                        if (flood(1 << start, allowed & ~(1 << idx))
                                & black_mask) != black_mask:
                            _st[idx] = 2
                            _new_blacks.append(idx)
                            black_added = True
                            changed = True
                            break  # re-run next round with updated masks
                if (flood(1 << start, allowed) & black_mask) != black_mask:
                    return False
            first_round = False
        return True

    def deep_propagate(state):
        changed_any = True
        while changed_any:
            changed_any = False
            for idx in _RANGE:
                if state[idx] != 0:
                    continue
                if not any(state[nb] != 0 for nb in _NB[idx]):
                    continue  # only frontier cells matter at root
                # try white
                trial = state[:]
                trial[idx] = 1
                if not propagate(trial):
                    state[idx] = 2
                    changed_any = True
                    continue
                # try black
                trial = state[:]
                trial[idx] = 2
                if not propagate(trial):
                    state[idx] = 1
                    changed_any = True
            if changed_any and not propagate(state):
                return False
        return True

    def search(state, depth=0):
        if not propagate(state):
            return None
        if depth == 0 and state.count(0) > 9999 and not deep_propagate(state):
            return None
        # branch on the clue island with the smallest frontier (most
        # constrained island needing growth), if any
        target = -1
        best_frontier = None
        seen_comp = [-1] * (height * width)
        for idx in _RANGE:
            if state[idx] == 1 and seen_comp[idx] == -1:
                stack = [idx]
                seen_comp[idx] = 0
                cells = []
                clue_val = 0
                while stack:
                    ci = stack.pop()
                    cells.append(ci)
                    if clue_flat[ci]:
                        clue_val = clue_flat[ci]
                    for nb in _NB[ci]:
                        if state[nb] == 1 and seen_comp[nb] == -1:
                            seen_comp[nb] = 0
                            stack.append(nb)
                    if clue_val and len(cells) >= clue_val:
                        break
                if clue_val and len(cells) < clue_val:
                    frontier = set()
                    for ci in cells:
                        for nb in _NB[ci]:
                            if state[nb] == 0:
                                frontier.add(nb)
                    if frontier and (best_frontier is None
                                      or len(frontier) < len(best_frontier)):
                        best_frontier = frontier
        if best_frontier:
            def _score(f):
                return sum(1 for nb in _NB[f] if state[nb] != 0)
            target = max(sorted(best_frontier), key=_score)
            order = (2, 1) if sum(1 for nb in _NB[target] if state[nb] == 2) >= 1 else (1, 2)
            for value in order:
                child = state[:]
                child[target] = value
                result = search(child, depth + 1)
                if result is not None:
                    return result
            return None
        # pick unknown cell: prefer frontier cells adjacent to a white
        # component, else any unknown with most decided neighbours
        target_score = -1
        target_frontier = False
        for idx in _RANGE:
            if state[idx] != 0:
                continue
            r, c = divmod(idx, width)
            score = 0
            frontier = False
            for nr, nc in neighbours(r, c):
                if state[nr * width + nc] != 0:
                    score += 1
                if state[nr * width + nc] == 1:
                    frontier = True
            if frontier:
                score += 4
            if score > target_score:
                target = idx
                target_score = score
                target_frontier = frontier
                if frontier and score >= 6:
                    break
        if target == -1:
            return state
        for value in ((1, 2) if target_frontier else (2, 1)):
            child = state[:]
            child[target] = value
            result = search(child, depth + 1)
            if result is not None:
                return result
        return None

    init = bytearray(height * width)
    for r in range(height):
        for c in range(width):
            if clue[r][c]:
                init[r * width + c] = 1
    solved = search(init)
    if solved is None:
        return None
    return [["#" if solved[r * width + c] == 2 else "."
             for c in range(width)] for r in range(height)]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for fn in os.listdir(in_dir):
        if fn.endswith(".in"):
            name = fn
            break
    if name is None:
        return
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    pos = 0
    t = int(lines[pos].strip())
    pos += 1
    out_lines = []
    for _ in range(t):
        parts = lines[pos].split()
        pos += 1
        height, width = int(parts[0]), int(parts[1])
        grid = []
        for _ in range(height):
            grid.append(lines[pos].split())
            pos += 1
        solved = solve_grid(grid, height, width)
        if solved is None:
            solved = [["." for _ in range(width)] for _ in range(height)]
        for row in solved:
            out_lines.append("".join(row))
    os.makedirs(out_dir, exist_ok=True)
    out_id = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, out_id + ".out"), "w", encoding="utf-8") as f:
        f.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
