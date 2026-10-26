# mudrunner_importer.py
# SPDX-License-Identifier: MIT
"""
MudRunner "CombineXMesh" importer for Maya.
彻底废弃暴力扫描，完全基于结构化顶点定义（VertexDefs）解析。
"""

from __future__ import print_function
__VERSION__ = "2026-10-25-v5"

import os
import re
import struct
import math
import traceback

import maya.api.OpenMaya as om
import maya.api.OpenMayaAnim as oma
import maya.cmds as cmds
import maya.mel as mel

# ===========================================================================
# Safe Maya naming
# ===========================================================================

_ILLEGAL_MAYA_CHARS = re.compile(r'[^A-Za-z0-9_]')


def _safe_maya_name(name, fallback="node"):
    if not name:
        return fallback
    s = _ILLEGAL_MAYA_CHARS.sub("_", str(name))
    if not s:
        return fallback
    if s[0].isdigit():
        s = "_" + s
    return s[:200]


def _rename_safe(node, desired_base):
    base = _safe_maya_name(desired_base, "node")
    try:
        return cmds.rename(node, base)
    except Exception as e:
        print("MudRunnerImporter: rename %s -> %s failed: %r"
              % (node, base, e))
        return node


def _unique_scene_name(base):
    base = _safe_maya_name(base, "mesh")
    if not cmds.objExists(base):
        return base
    i = 1
    while cmds.objExists("%s%d" % (base, i)):
        i += 1
    return "%s%d" % (base, i)


# ===========================================================================
# Binary parser constants
# ===========================================================================

ITEM_POSITION = 0x0000
ITEM_UV       = 0x0005
ITEM_NORMAL   = 0x0105
ITEM_UNK205   = 0x0205
ITEM_UNK305   = 0x0305
ITEM_WEIGHT   = 0x0405
ITEM_LINK     = 0x0505
ITEM_UV2      = 0x0605

ITEM_SIZES = {
    ITEM_POSITION: 12, ITEM_UV: 8, ITEM_NORMAL: 4, ITEM_UNK205: 4,
    ITEM_UNK305: 4, ITEM_WEIGHT: 4, ITEM_LINK: 4, ITEM_UV2: 8,
}

# ===========================================================================
# Debug strict mode
# ===========================================================================
# True：任何不变量违反立即 raise RuntimeError（开发/调试用）
# False：保持容错（生产用）
_STRICT_MODE = True


def _strict_check(cond, msg, *args):
    """严格模式断言。_STRICT_MODE=False 时静默。"""
    if not _STRICT_MODE:
        return
    if not cond:
        raise RuntimeError("STRICT: " + (msg % args if args else msg))


class MeshFormatError(Exception):
    pass


class Reader(object):
    __slots__ = ("d", "o")

    def __init__(self, data):
        self.d = data
        self.o = 0

    def tell(self):
        return self.o

    def seek(self, o):
        self.o = o

    def read(self, n):
        b = self.d[self.o:self.o + n]
        if len(b) != n:
            raise MeshFormatError(
                "Unexpected end of file (wanted %d bytes at 0x%X)" % (n, self.o))
        self.o += n
        return b

    def s32(self):
        return struct.unpack_from("<i", self.d, self._adv(4))[0]

    def u32(self):
        return struct.unpack_from("<I", self.d, self._adv(4))[0]

    def s16(self):
        return struct.unpack_from("<h", self.d, self._adv(2))[0]

    def u16(self):
        return struct.unpack_from("<H", self.d, self._adv(2))[0]

    def f32(self):
        return struct.unpack_from("<f", self.d, self._adv(4))[0]

    def f32s(self, n):
        return struct.unpack_from("<%df" % n, self.d, self._adv(4 * n))

    def _adv(self, n):
        o = self.o
        if o + n > len(self.d):
            raise MeshFormatError(
                "Unexpected end of file (wanted %d bytes at 0x%X)" % (n, o))
        self.o = o + n
        return o

    def name(self):
        ln = self.s32()
        if ln <= 0 or ln > 4096:
            raise MeshFormatError("Bad string length %d at 0x%X" % (ln, self.o - 4))
        s = self.read(ln - 1).decode("cp1251", errors="replace")
        self.read(1)
        return s

    def matrix_rows(self):
        return [list(self.f32s(4)) for _ in range(4)]


# ===========================================================================
# Vertex / mesh parsing (Pure Structural)
# ===========================================================================

def _parse_vertex_defs(r):
    """结构化读 VertexDefs（第一层保障）。

    格式：int32 count，count * 8 字节的 (pad, off, cnt, typ)，int32 stride，int32 flag。
    Position 的 offset 必须是 0，其他 item 的 offset 至少 12（在 Position 之后）。
    """
    count = r.s32()
    if not (1 <= count <= 64):
        raise MeshFormatError("Bad vertexDefs count %d at 0x%X"
                              % (count, r.tell() - 4))
    defs = []
    for i in range(count):
        pad, off, cnt, typ = struct.unpack("<4H", r.read(8))
        if pad != 0:
            raise MeshFormatError("Bad vertexDef pad=%d at index %d" % (pad, i))
        if typ not in ITEM_SIZES:
            raise MeshFormatError("Bad vertexDef type=0x%04X at index %d" % (typ, i))
        if typ == ITEM_POSITION:
            if off != 0:
                raise MeshFormatError("Position offset must be 0, got %d" % off)
        elif off < 12:
            raise MeshFormatError("Bad offset %d for type 0x%04X" % (off, typ))
        if off > 1024:
            raise MeshFormatError("Offset too large %d" % off)
        if cnt < 1 or cnt > 64:
            raise MeshFormatError("Bad count %d for type 0x%04X" % (cnt, typ))
        defs.append((off, cnt, typ))
    stride = r.s32()
    r.s32()  # flag
    if stride <= 0 or stride > 4096:
        raise MeshFormatError("Bad stride %d" % stride)
    return defs, stride


def _parse_vertices(r, defs, count, stride_bytes=None):
    if not defs:
        return {"positions": [r.f32s(3) for _ in range(count)],
                "normals": None, "uv": None, "uv2": None,
                "weights": None, "links": None}

    # 推算最小 stride（防御性：若传入 stride 小于推算值，取较大者）
    calc_stride = max(d[0] + ITEM_SIZES[d[2]] for d in defs)
    if stride_bytes is None or stride_bytes < calc_stride:
        stride_bytes = calc_stride

    offsets = {it: off for off, cnt, it in defs}

    pos_off = offsets.get(ITEM_POSITION, 0)
    uv_off = offsets.get(ITEM_UV)
    norm_off = offsets.get(ITEM_NORMAL)
    weight_off = offsets.get(ITEM_WEIGHT)
    link_off = offsets.get(ITEM_LINK)
    uv2_off = offsets.get(ITEM_UV2)

    # 【性能核心】一次性读取全部字节，避免 for 循环里频繁调用 read() 产生开销
    raw_data = r.read(stride_bytes * count)

    positions = []
    normals = [] if norm_off is not None else None
    uv = [] if uv_off is not None else None
    uv2 = [] if uv2_off is not None else None
    weights = [] if weight_off is not None else None
    links = [] if link_off is not None else None

    # 使用内存切片和 struct.unpack_from，速度极快
    for i in range(count):
        start = i * stride_bytes

        x, y, z = struct.unpack_from("<3f", raw_data, start + pos_off)
        positions.append((x, y, z))

        if uv_off is not None:
            uv.append(struct.unpack_from("<2f", raw_data, start + uv_off))
        if norm_off is not None:
            b = raw_data[start + norm_off : start + norm_off + 4]
            normals.append(tuple((float(c) - 128.0) / (127.0 if c >= 128 else 128.0) for c in b[:3]))
        if uv2_off is not None:
            uv2.append(struct.unpack_from("<2f", raw_data, start + uv2_off))
        if weight_off is not None:
            b = raw_data[start + weight_off : start + weight_off + 4]
            weights.append(tuple(b[j] / 255.0 for j in range(4)))
        if link_off is not None:
            links.append(tuple(raw_data[start + link_off : start + link_off + 4]))

    return {"positions": positions, "normals": normals, "uv": uv, "uv2": uv2,
            "weights": weights, "links": links}


def _read_triangles(r, tc, vc):
    """从当前位置读 tc 个三角形。越界或退化的跳过。"""
    data = r.d
    triangles = []
    for _ in range(tc):
        if r.tell() + 6 > len(data):
            break
        a, b, c = struct.unpack_from("<3H", r.read(6))
        if a >= vc or b >= vc or c >= vc:
            continue
        if a == b or b == c or a == c:
            continue
        triangles.append((a, b, c))
    return triangles


def _parse_submesh_header(r):
    return {"materialIndex": r.u32(), "triangleOffset": r.u32(),
            "triangleCount": r.u32(), "vertexOffset": r.u32(),
            "vertexCount": r.u32()}


def _scan_vertex_defs(r, window):
    """在 window 字节内扫描最长合法 def 序列。不提前 break。"""
    data = r.d
    scan_start = r.tell()
    scan_end = min(scan_start + window, len(data) - 16)
    best_defs, best_end = [], -1

    for p in range(scan_start, scan_end):
        defs = []
        has_position = False
        pos = p
        while pos + 8 <= len(data) and len(defs) < 64:
            pad, off, cnt, typ = struct.unpack_from("<4H", data, pos)
            if pad != 0 or typ not in ITEM_SIZES:
                break
            if typ == ITEM_POSITION:
                if off != 0:
                    break
                has_position = True
            elif off < 12:
                break
            if off > 1024:
                break
            if cnt < 1 or cnt > 64:
                break
            defs.append((off, cnt, typ))
            pos += 8
        # 【P0-1b】必须有 Position，且至少 2 个 def（Pos + 一个其他）
        if has_position and len(defs) >= 2 and len(defs) > len(best_defs):
            best_defs, best_end = defs, pos

    if not best_defs:
        return None
    return best_defs, best_end

def _find_next_header(data, start, limit):
    """从 start 开始找第一个合法节点头，返回偏移或 -1。

    近邻优先逐字节扫（MudRunner 节点头不保证 4 字节对齐，
    且可以是紧邻的，如 BoneCep097_cdt → trak_097 @0xEA7）；
    远端按 4 字节对齐加速，避免 4MB 窗口时全逐字节扫太慢。
    """
    end = min(start + limit, len(data) - 100)
    if end <= start:
        return -1

    # 近邻 64 字节：逐字节，覆盖紧邻 + 非对齐
    near_end = min(start + 64, end)
    for p in range(start, near_end):
        if _decode_node_header(data, p)[1]:
            return p

    # 远端：4 字节对齐加速
    aligned = (start + 64 + 3) & ~3
    for p in range(aligned, end, 4):
        if _decode_node_header(data, p)[1]:
            return p
    return -1

def _parse_mesh_structured(r, link_in_count, node_name=""):
    data = r.d
    m = {}
    m["vertexCount"] = r.s32()
    m["triangleCount"] = r.s32()
    m["name"] = r.name()
    m["unk1"] = r.s32()
    link_out = r.s32()

    # 【收紧】256 上限：实际骨架远小于 256，防止误读 float 低位
    if not (0 <= link_out <= 256):
        raise MeshFormatError("Bad linkOutCount %d" % link_out)
    m["linkOutCount"] = link_out
    m["linkMatrices"] = [r.matrix_rows() for _ in range(link_out)]

    vc = m["vertexCount"]
    tc = m["triangleCount"]
    header_end = r.tell()

    # 【第一层】结构化读 VertexDefs（最精确）
    try:
        r.seek(header_end)
        defs, stride = _parse_vertex_defs(r)
        m["vertexDefs"] = defs
        m["stride"] = stride
        m["vdata"] = _parse_vertices(r, defs, vc, stride)
        m["triangles"] = _read_triangles(r, tc, vc)
        m["submeshes"] = []
        m["materials"] = []
        # 用更大的扫描范围覆盖 cdt 网格后可能存在的 submesh/palette 数据
        next_off = _resync_scan(data, r.tell(), limit=2 * 1024 * 1024)
        if next_off != -1:
            r.o = next_off
        return m
    except MeshFormatError:
        pass

    # === FIX: cdt-skip-L2 ===
    # cdt 是碰撞网格，mesh 数据为裸格式（float 坐标 + uint16 索引），
    # 没有标准 VertexDefs 头。L1 失败后若继续 L2 扫描，4KB / 4MB
    # 窗口会跨过 cdt 的 mesh 数据边界，误匹配到紧随其后 trak 节点的
    # VertexDefs，导致 cdt 吞掉 trak 节点。跳过 L2 让 _try_parse_node
    # 走 resync 恢复路径，trak 会被正常到达。
    _mname_lower = (m["name"] or "").lower()
    if _mname_lower in ("cdt", "cdt_mesh") or _mname_lower.startswith("cdt"):
        raise MeshFormatError(
            "cdt mesh %r: L1 failed, L2 skipped (collision mesh)" % m["name"])

    # 【第二层】512 / 4KB / 4MB 三级窗口扫描
    for window in (512, 4096, 4 * 1024 * 1024):
        # === FIX: clamp-window ===
        # 把搜索上限截断到 header_end 之后第一个合法节点头之前，
        # 避免窗口跨过当前节点 mesh 数据边界。
        max_scan = header_end + window
        first_hdr = _find_next_header(data, header_end, window)
        if first_hdr != -1:
            max_scan = min(max_scan, first_hdr)
        actual_window = max_scan - header_end
        if actual_window < 32:
            continue

        r.seek(header_end)
        best = _scan_vertex_defs(r, actual_window)
        if not best:
            continue
        defs, defs_end = best
        r.seek(defs_end)
        try:
            r.u32()  # 0xFF marker
            file_stride = r.s32()
        except MeshFormatError:
            continue
        calc_stride = max(d[0] + ITEM_SIZES[d[2]] for d in defs)
        if file_stride <= 0 or file_stride > 4096:
            stride = calc_stride
        else:
            stride = max(file_stride, calc_stride)
        if not (12 <= stride <= 128):
            continue

        # 【P0-1b】验证前 N 个顶点的坐标合理性
        test_start = r.tell()
        probe = min(vc, 8)
        valid = True
        for i in range(probe):
            try:
                x, y, z = struct.unpack_from(
                    "<3f", data, test_start + i * stride)
            except struct.error:
                valid = False
                break
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                valid = False
                break
            if abs(x) > 1e4 or abs(y) > 1e4 or abs(z) > 1e4:
                valid = False
                break
        if not valid:
            continue  # 顶点坐标垃圾，放弃这个候选

        m["vertexDefs"] = defs
        m["stride"] = stride
        m["vdata"] = _parse_vertices(r, defs, vc, stride)
        m["triangles"] = _read_triangles(r, tc, vc)
        m["submeshes"] = []
        m["materials"] = []
        next_off = _resync_scan(data, r.tell(), limit=2 * 1024 * 1024)
        if next_off != -1:
            r.o = next_off
        return m

    raise MeshFormatError("Cannot parse mesh %r (all strategies failed)"
                          % m["name"])


# ===========================================================================
# 节点头解码与校验
# ===========================================================================

def _decode_node_header(data, offset):
    """解码 MudRunner 节点头，支持 EXTENDED_NAME (nl=255)。"""
    if offset + 16 > len(data):
        return None, False
    try:
        nid = struct.unpack_from("<i", data, offset)[0]
        packed = struct.unpack_from("<I", data, offset + 4)[0]
        lin = struct.unpack_from("<i", data, offset + 8)[0]
        nl = struct.unpack_from("<i", data, offset + 12)[0]
    except struct.error:
        return None, False

    parentIndex = packed & 0xFFFF
    selfIndex = (packed >> 16) & 0xFFFF
    if parentIndex >= 0x8000:
        parentIndex -= 0x10000
    if selfIndex >= 0x8000:
        selfIndex -= 0x10000

    name_hdr_size = 16
    if nl == 255:
        if offset + 20 > len(data):
            return None, False
        try:
            real_nl = struct.unpack_from("<i", data, offset + 16)[0]
        except struct.error:
            return None, False
        if not (1 <= real_nl <= 200):
            return None, False
        nl = real_nl
        name_hdr_size = 20

    if not (2 <= nl <= 200):
        return None, False
    if not (0 <= selfIndex <= 65535):
        return None, False
    if not (-2 <= parentIndex <= 65535):
        return None, False
    if lin < 0 or lin > 0x10000000:
        return None, False

    name_start = offset + name_hdr_size
    name_end = name_start + nl
    if name_end + 64 > len(data):
        return None, False
    if data[name_end - 1] != 0:
        return None, False
    for i in range(name_start, name_end - 1):
        c = data[i]
        if not (32 <= c < 127):
            return None, False

    return {
        "id": nid, "parentIndex": parentIndex, "selfIndex": selfIndex,
        "parentId": parentIndex, "linkInCount": lin,
        "name": data[name_start:name_end - 1].decode("cp1251", errors="replace"),
        "_name_hdr_size": name_hdr_size,
        "nl": nl,
    }, True


def _try_parse_node(r, data, index):
    base = r.tell()
    n, ok = _decode_node_header(data, base)
    if not ok:
        return None, False

    try:
        hdr_size = n.get("_name_hdr_size", 16)
        nl = n.get("nl", len(n["name"].encode("cp1251")) + 1)
        r.seek(base + hdr_size + nl)
        n["matrix"] = r.matrix_rows()

        m = n["matrix"]
        if abs(m[3][0]) > 1e6 or abs(m[3][1]) > 1e6 or abs(m[3][2]) > 1e6:
            return None, False
        for _rr in range(3):
            for _cc in range(3):
                if abs(m[_rr][_cc]) > 1e6:
                    return None, False

    except MeshFormatError:
        return None, False

    pos = r.tell()

    if not n["name"] or not re.match(r'^[A-Za-z0-9_.\-]+$', n["name"]):
        return None, False

    if pos + 8 <= len(r.d):
        try:
            vc, tc = struct.unpack_from("<ii", r.d, pos)
        except struct.error:
            vc = tc = 0
        if 0 < vc <= 2000000 and 0 < tc <= 4000000:
            try:
                n["mesh"] = _parse_mesh_structured(r, n["linkInCount"], n["name"])
                if _decode_node_header(data, r.tell())[1]:
                    return n, True
                return n, False
            except MeshFormatError:
                n["mesh"] = None
                r.seek(pos)
                return n, False

    n["mesh"] = None
    for delta in range(0, 128):
        if _decode_node_header(data, pos + delta)[1]:
            r.o = pos + delta
            return n, True
    return n, False

# ===========================================================================
# 三阶段分离：骨骼扫描 / mesh 解析 / 组合
# ===========================================================================

def _is_rotation_like(m3, tol=0.05):
    lens = [sum(m3[k][i] ** 2 for k in range(3)) for i in range(3)]
    avg = sum(lens) / 3.0
    if avg < 1e-8:
        return False
    for l in lens:
        if abs(l / avg - 1.0) > tol:
            return False
    for i in range(3):
        for j in range(i + 1, 3):
            dot = sum(m3[k][i] * m3[k][j] for k in range(3))
            if abs(dot / avg) > tol:
                return False
    return True


def _is_plausible_bone_matrix(m):
    if not (0.99 < m[3][3] < 1.01):
        return False
    for v in (m[3][0], m[3][1], m[3][2]):
        if not math.isfinite(v) or abs(v) > 1e6:
            return False
    m3 = [list(row[:3]) for row in m[:3]]
    return _is_rotation_like(m3)


def _try_bone_at(data, off):
    n, ok = _decode_node_header(data, off)
    if not ok:
        return None, -1
    hdr_size = n.get("_name_hdr_size", 16)
    mstart = off + hdr_size + n["nl"]
    if mstart + 64 > len(data):
        return None, -1
    try:
        m = [list(struct.unpack_from("<4f", data, mstart + r * 16))
             for r in range(4)]
    except struct.error:
        return None, -1
    if not _is_plausible_bone_matrix(m):
        return None, -1
    n["matrix"] = m
    return n, mstart + 64


def _resync_bone(data, start, limit=5000000):
    end = min(start + limit, len(data) - 100)
    for off in range(start, end):
        try:
            nl = struct.unpack_from("<i", data, off + 12)[0]
        except struct.error:
            return -1
        if not (2 <= nl <= 200):
            continue
        n, _ = _try_bone_at(data, off)
        if n is not None:
            return off
    return -1


def _scan_bones_only(data, start):
    bones = []
    pos = start
    while pos < len(data) - 100:
        n, mend = _try_bone_at(data, pos)
        if n is None:
            nxt = _resync_bone(data, pos + 1)
            if nxt == -1:
                break
            pos = nxt
            continue
        bones.append({
            "offset": pos, "name": n["name"],
            "selfIndex": n["selfIndex"], "parentIndex": n["parentIndex"],
            "linkInCount": n["linkInCount"], "id": n.get("id", 0),
            "matrix_end": mend, "matrix": n["matrix"],
        })
        nxt = _resync_bone(data, mend)
        if nxt == -1:
            break
        pos = nxt
    return bones

# ===========================================================================
# 三阶段分离：骨骼扫描（严格递增 selfIndex）/ magic pi 修正 / SocketPoint / cdt
# ===========================================================================

def _find_next_bone_start(data, start, expected_si):
    """从 start 起找下一个 selfIndex == expected_si 的节点。"""
    end = min(start + 4 * 1024 * 1024, len(data) - 20)
    if end <= start:
        return -1
    # 近邻优先（连续骨骼，最快）
    for d in range(0, min(64, end - start)):
        n, ok = _decode_node_header(data, start + d)
        if ok and n["selfIndex"] == expected_si:
            return start + d
    # 字节模式搜索（selfIndex 在节点头 +6 偏移处）
    target = struct.pack("<H", expected_si)
    hit = data.find(target, start + 1, end)
    while hit != -1:
        cand = hit - 6
        if cand >= start:
            n, ok = _decode_node_header(data, cand)
            if ok and n["selfIndex"] == expected_si:
                return cand
        hit = data.find(target, hit + 1, end)
    return -1


def _scan_sequential_bones(data, start):
    """阶段 1：严格递增 selfIndex 扫描骨骼（2046 模式）。

    只接受 selfIndex == 0, 1, 2, ... 连续递增的节点。
    SocketPoint (si=0 重复) 和 cdt (si 不连续) 因 si 跳跃被自动跳过，
    因此骨骼树不会混入 cdt 或 SocketPoint。
    """
    bones = []
    pos = start
    expected = 0
    max_iter = 5000

    for _ in range(max_iter):
        if pos >= len(data) - 100:
            break
        n, ok = _decode_node_header(data, pos)
        if not ok or n["selfIndex"] != expected:
            nxt = _find_next_bone_start(data, pos, expected)
            if nxt == -1:
                break
            pos = nxt
            continue

        hdr_size = n.get("_name_hdr_size", 16)
        nl = n.get("nl", len(n["name"].encode("cp1251")) + 1)
        mstart = pos + hdr_size + nl
        if mstart + 64 > len(data):
            break
        try:
            m = [list(struct.unpack_from("<4f", data, mstart + r * 16))
                 for r in range(4)]
        except struct.error:
            break

        bones.append({
            "offset": pos,
            "name": n["name"],
            "selfIndex": n["selfIndex"],
            "parentIndex": n["parentIndex"],
            "linkInCount": n["linkInCount"],
            "id": n.get("id", expected),
            "matrix_end": mstart + 64,
            "matrix": m,
        })
        expected += 1
        nxt = _find_next_bone_start(data, mstart + 64, expected)
        if nxt == -1:
            break
        pos = nxt
    return bones

def _scan_remaining_nodes(data, start, bones):
    """Phase 1.5 v3：物理排序 + 相邻 offset 作为覆盖区间。

    判据 A：候选必须落在"首尾空隙"内 —— 第一个 bone 之前，或最后一个
            bone 的 mesh 数据末尾之后。
            中间区域 = 相邻 bone 的 [offset_i, offset_{i+1})，全部视为已覆盖，
            无论 _parse_mesh_structured 成功与否。
    """
    if not bones:
        return []

    _NAME_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_.\-]{2,}$')
    seen = {b["offset"] for b in bones}

    # 按物理 offset 排序
    sorted_bones = sorted(bones, key=lambda b: b["offset"])

    # 计算覆盖区间
    covered = []
    for i, b in enumerate(sorted_bones):
        s = b["offset"]
        if i + 1 < len(sorted_bones):
            e = sorted_bones[i + 1]["offset"]
        else:
            # 最后一个 bone：用 mesh 解析的精确末尾，失败则保守 +4096
            r = Reader(data)
            r.o = b["matrix_end"]
            name_lower = (b["name"] or "").lower()
            try:
                if name_lower.startswith("cdt"):
                    _parse_cdt_mesh(r)
                else:
                    _parse_mesh_structured(r, b["linkInCount"], b["name"])
                e = r.tell()
            except Exception:
                e = b["matrix_end"] + 4096
            # 关键：最后一个 bone 的 covered 上界不能超过文件末尾
            e = min(e, len(data))
        if e > s:
            covered.append((s, e))

    # 合并重叠（物理排序后通常已不重叠，但保险）
    covered.sort()
    merged = []
    for s, e in covered:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    def _in_covered(off):
        for s, e in merged:
            if s <= off < e:
                return True
            if off < s:
                return False
        return False

    # 扫描未覆盖区域
    candidates = []
    pos = start
    while pos < len(data) - 100:
        if _in_covered(pos):
            for s, e in merged:
                if s <= pos < e:
                    pos = e
                    break
            continue

        n, ok = _decode_node_header(data, pos)
        if not ok or pos in seen or not _NAME_RE.match(n["name"]):
            pos += 1
            continue

        hdr_size = n.get("_name_hdr_size", 16)
        mstart = pos + hdr_size + n["nl"]
        if mstart + 64 > len(data):
            pos += 1
            continue
        try:
            m = [list(struct.unpack_from("<4f", data, mstart + r * 16))
                 for r in range(4)]
        except struct.error:
            pos += 1
            continue
        if not _is_plausible_bone_matrix(m):
            pos += 1
            continue

        candidates.append({
            "offset": pos,
            "name": n["name"],
            "selfIndex": n["selfIndex"],
            "parentIndex": n["parentIndex"],
            "linkInCount": n["linkInCount"],
            "id": n.get("id", n["selfIndex"]),
            "matrix_end": mstart + 64,
            "matrix": m,
        })
        pos = mstart + 64

    # 判据 B/C/D 筛选
    pi_counts = {}
    for c in candidates:
        pi_counts[c["parentIndex"]] = pi_counts.get(c["parentIndex"], 0) + 1

    known_si = {b["selfIndex"] for b in bones}
    PREFIX_WHITELIST = ("shaft", "cdt")

    accepted = []
    for c in candidates:
        pi = c["parentIndex"]
        name_lower = (c["name"] or "").lower()
        if pi in (-1, -2, 0) or pi in known_si:
            accepted.append(c)
            continue
        if pi_counts.get(pi, 0) >= 2:
            accepted.append(c)
            continue
        if any(name_lower.startswith(p) for p in PREFIX_WHITELIST):
            accepted.append(c)
            continue
    return accepted

def _fix_magic_parents(bones):
    """记录 magic parentIndex，但不修改任何节点的 parentIndex。

    2046 和 MeshConvert 的逻辑：magic group（如 dt_8 的 pi=447）不做聚拢。
    6 个节点的 pi 全保留为 447，由 _fill_missing_parents 生成
    Placeholder_447 统一挂载它们，达到完全平级的还原。
    """
    si_set = {b["selfIndex"] for b in bones}
    magic_groups = {}
    for b in bones:
        pi = b["parentIndex"]
        if pi in (-1, -2):
            continue
        if pi not in si_set:
            magic_groups.setdefault(pi, []).append(b)

    for magic_pi, children in magic_groups.items():
        print("MudRunnerImporter: magic pi=%d (%d node(s)) -> Placeholder_%d"
              % (magic_pi, len(children), magic_pi))
    return bones

def _parse_socket_points_from_xml(xml):
    """阶段 2：从 XML 读所有 SocketPoint 的 (Name, Pos, ParentFrame)。"""
    result = []
    for match in re.finditer(r'<SocketPoint\s+([^>]*?)/?>', xml):
        attrs_str = match.group(1)
        attrs = dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', attrs_str))
        name = attrs.get("Name")
        if not name:
            continue
        pos_str = attrs.get("Pos", "")
        pos = (0.0, 0.0, 0.0)
        m = re.match(
            r'\(\s*([-\d.eE+]+)\s*[;,]\s*([-\d.eE+]+)\s*[;,]\s*([-\d.eE+]+)\s*\)',
            pos_str)
        if m:
            try:
                pos = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
            except ValueError:
                pass
        result.append({
            "name": name,
            "pos": pos,
            "parent_frame": attrs.get("ParentFrame"),
        })
    return result

def _parse_cdt_mesh(r):
    """解析 cdt 裸格式 mesh。

    结构：
      vc (int32) / tc (int32) / name / unk1 (int32) / link_out (int32)
      [linkMatrices if link_out > 0]
      46 字节私有数据（collision-specific header）
      11 00 00 00 marker
      vc * 12 字节顶点位置（3f per vertex）
      tc * 6 字节三角形索引（3H per triangle）

    标准 _parse_mesh_structured 会因 cdt-skip-L2 拒绝解析，
    或者因 46 字节私有数据不是 VertexDefs 而失败。
    """
    data = r.d
    vc = r.s32()
    tc = r.s32()
    if not (1 <= vc <= 10000):
        raise MeshFormatError("cdt: bad vertexCount=%d" % vc)
    if not (1 <= tc <= 10000):
        raise MeshFormatError("cdt: bad triangleCount=%d" % tc)
    mname = r.name()
    r.s32()  # unk1
    link_out = r.s32()
    if not (0 <= link_out <= 256):
        raise MeshFormatError("cdt: bad linkOutCount=%d" % link_out)
    for _ in range(link_out):
        r.matrix_rows()

    header_end = r.tell()

    # 扫描 11 00 00 00 marker（限制 512 字节）
    marker_offset = -1
    scan_end = min(header_end + 512, len(data) - 4)
    for i in range(header_end, scan_end):
        if data[i:i + 4] == b'\x11\x00\x00\x00':
            marker_offset = i
            break
    if marker_offset == -1:
        raise MeshFormatError("cdt: marker '11 00 00 00' not found")

    vertex_data_start = marker_offset + 4
    if vertex_data_start + vc * 12 > len(data):
        raise MeshFormatError("cdt: vertex data out of range")

    positions = []
    for i in range(vc):
        off = vertex_data_start + i * 12
        x, y, z = struct.unpack_from("<3f", data, off)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise MeshFormatError("cdt: vertex[%d] non-finite" % i)
        if abs(x) > 1e4 or abs(y) > 1e4 or abs(z) > 1e4:
            raise MeshFormatError("cdt: vertex[%d] out of range" % i)
        positions.append((x, y, z))

    tri_start = vertex_data_start + vc * 12
    if tri_start + tc * 6 > len(data):
        raise MeshFormatError("cdt: triangle data out of range")

    triangles = []
    for i in range(tc):
        off = tri_start + i * 6
        a, b, c = struct.unpack_from("<3H", data, off)
        if a >= vc or b >= vc or c >= vc:
            raise MeshFormatError("cdt: triangle[%d] index out of range" % i)
        if a == b or b == c or a == c:
            continue
        triangles.append((a, b, c))

    r.o = tri_start + tc * 6

    return {
        "vertexCount": vc,
        "triangleCount": tc,
        "name": mname or "cdt_mesh",
        "materials": [],
        "linkOutCount": 0,
        "linkMatrices": [],
        "submeshes": [],
        "vdata": {
            "positions": positions,
            "normals": None,
            "uv": None,
            "uv2": None,
            "weights": None,
            "links": None,
        },
        "triangles": triangles,
        "stride": 12,
    }

def _scan_cdt_meshes(data, bones, start):
    """阶段 3：扫描骨骼序列外的 cdt/cdT/cdt_mesh 独立节点。

    用字符串搜索 cdt 前缀，回退到 header 校验。已收录为骨骼的节点
    （如 BoneCep112_cdt）被自动排除，只保留纯碰撞体。
    """
    cdts = []
    seen_offsets = set()
    bone_offsets = {b["offset"] for b in bones}

    for prefix in (b"cdt", b"cdT", b"Cdt", b"CDT"):
        search_pos = start
        while search_pos < len(data) - 100:
            hit = data.find(prefix, search_pos)
            if hit == -1:
                break
            for back in (16, 20):
                cand = hit - back
                if cand < start or cand in seen_offsets or cand in bone_offsets:
                    continue
                n, ok = _decode_node_header(data, cand)
                if not ok:
                    continue
                if not (n["name"] or "").lower().startswith("cdt"):
                    continue
                name_bytes = len(n["name"].encode("cp1251")) + 1
                hdr_size = n.get("_name_hdr_size", 16)
                mstart = cand + hdr_size + name_bytes
                if mstart + 64 > len(data):
                    continue
                try:
                    m = [list(struct.unpack_from("<4f", data,
                                                  mstart + r * 16))
                         for r in range(4)]
                except struct.error:
                    continue

                mesh = None
                r = Reader(data)
                r.o = mstart + 64
                try:
                    mesh = _parse_mesh_structured(
                        r, n["linkInCount"], n["name"])
                except MeshFormatError:
                    # 标准解析失败（cdt-skip-L2 或 46 字节私有数据），
                    # 尝试 cdt 专用裸格式解析
                    try:
                        r.o = mstart + 64
                        mesh = _parse_cdt_mesh(r)
                    except Exception:
                        mesh = None

                # 过滤假 cdt_mesh（内部 mesh 头被误识别为节点，
                # 特征：matrix 3x3 有天文数字）
                if any(abs(m[r][c]) > 1e3
                       for r in range(3) for c in range(3)):
                    continue

                # 过滤 mesh=None 的 cdt（无法导入，无意义保留）
                if mesh is None:
                    continue

                # 找 owning bone：优先使用精确的 parentIndex 匹配
                owning_idx = -1
                parent_si = n["parentIndex"]
                for bi, bb in enumerate(bones):
                    if bb["selfIndex"] == parent_si:
                        owning_idx = bi
                        break
                
                # 兜底：如果精确匹配不到，再用 offset 找最近的骨骼
                if owning_idx == -1:
                    for bi, bb in enumerate(bones):
                        if bb["offset"] < cand:
                            owning_idx = bi
                        else:
                            break

                cdts.append({
                    "offset": cand,
                    "name": n["name"],
                    "selfIndex": n["selfIndex"],
                    "parentIndex": -1,
                    "matrix": m,
                    "mesh": mesh,
                    "owning_bone_index": owning_idx,
                })
                seen_offsets.add(cand)
                break
            search_pos = hit + 1
    return cdts


def _build_socket_locators_from_xml(sockets, nodes, actual_joint_names,
                                    joint_long_names, scale=1.0):
    """阶段 2：从 XML 读的 SocketPoint 创建 Maya locator。"""
    if not sockets:
        return
    name_to_jidx = {}
    for i, n in enumerate(nodes):
        if actual_joint_names[i]:
            name_to_jidx[n.get("name") or ""] = i

    created = 0
    for sp in sockets:
        try:
            name = _safe_maya_name(sp["name"], "socket")
            safe = name
            k = 1
            while cmds.objExists(safe):
                safe = "%s_%03d" % (name, k)
                k += 1
            px, py, pz = sp["pos"]
            tx, ty, tz = -px, py, pz
            if scale != 1.0:
                tx, ty, tz = tx * scale, ty * scale, tz * scale
            loc = cmds.spaceLocator(position=(tx, ty, tz), name=safe)[0]

            pf = sp.get("parent_frame")
            if pf and pf in name_to_jidx:
                pidx = name_to_jidx[pf]
                target = joint_long_names[pidx] or actual_joint_names[pidx]
                if target and cmds.objExists(target):
                    try:
                        cmds.parent(loc, target, absolute=True)
                    except Exception:
                        pass
            created += 1
        except Exception as e:
            print("MudRunnerImporter: socket %r failed: %r"
                  % (sp.get("name"), e))
    if created:
        print("MudRunnerImporter: created %d SocketPoint locator(s)" % created)


def _build_cdt_mesh(cdt, material_builder, parent_long=None, owning_world=None):
    """阶段 3：cdt 碰撞网格挂到 owning bone 下。

    cdt 顶点是相对 owning bone 的局部坐标（cdt 自身 matrix 是 identity）。
    需要乘上 owning bone 的世界矩阵转成世界坐标，然后用 absolute 挂载。
    """
    mesh = cdt.get("mesh")
    if not mesh:
        return None
    vdata = mesh.get("vdata", {})
    positions = vdata.get("positions") or []
    if not positions:
        return None

    verts = []
    if owning_world is not None:
        for p in positions:
            world_p = _mat4_xform_point(owning_world, p)
            verts.append(_mirror_x_point(world_p))
    else:
        verts = [_mirror_x_point(p) for p in positions]

    faces = [(t[0], t[2], t[1]) for t in mesh["triangles"]]

    name = "cdt_%d" % cdt["selfIndex"]
    desired = name
    k = 1
    while cmds.objExists(desired):
        desired = "%s_%03d" % (name, k)
        k += 1

    mesh_long = _create_mesh(desired, verts, faces, [], None, flip_v=True)
    if not mesh_long:
        return None

    # 挂到 owning bone 下（local 坐标 + parent = 世界位置正确）
    if parent_long and cmds.objExists(parent_long):
        try:
            res = cmds.parent(mesh_long, parent_long, absolute=True, shape=False)
            if res:
                res_longs = cmds.ls(res[0], long=True)
                mesh_long = res_longs[0] if res_longs else res[0]
        except Exception:
            pass

    sg = material_builder.get_collision() if material_builder else None
    if sg:
        shapes = cmds.listRelatives(mesh_long, shapes=True, fullPath=True) or []
        shape = shapes[0] if shapes else mesh_long
        try:
            cmds.select(shape, r=True)
            cmds.sets(edit=True, forceElement=sg)
        except Exception:
            pass
    return mesh_long


def _looks_like_mesh_head(data, off):
    if off + 16 > len(data):
        return False
    try:
        vc, tc = struct.unpack_from("<ii", data, off)
        name_len = struct.unpack_from("<i", data, off + 8)[0]
    except struct.error:
        return False
    if not (0 < vc <= 2000000 and 0 < tc <= 4000000):
        return False
    if not (1 <= name_len <= 200):
        return False
    name_end = off + 12 + name_len
    if name_end > len(data):
        return False
    if data[name_end - 1] != 0:
        return False
    for i in range(off + 12, name_end - 1):
        if not (32 <= data[i] < 127):
            return False
    return True


def _parse_mesh_structured_at(r):
    m = {}
    m["vertexCount"] = r.s32()
    m["triangleCount"] = r.s32()
    m["name"] = r.name()
    m["unk1"] = r.s32()
    link_out = r.s32()
    if not (0 <= link_out <= 256):
        raise MeshFormatError("Bad linkOutCount %d" % link_out)
    m["linkOutCount"] = link_out
    m["linkMatrices"] = [r.matrix_rows() for _ in range(link_out)]
    vc = m["vertexCount"]
    tc = m["triangleCount"]
    defs, stride = _parse_vertex_defs(r)
    m["vertexDefs"] = defs
    m["stride"] = stride
    m["vdata"] = _parse_vertices(r, defs, vc, stride)
    m["triangles"] = _read_triangles(r, tc, vc)
    m["submeshes"] = []
    m["materials"] = []
    return m


def _parse_meshes_for_bones(data, bones):
    meshes = {}
    for i, bone in enumerate(bones):
        name_lower = (bone["name"] or "").lower()
        r = Reader(data)
        r.o = bone["matrix_end"]
        
        # 骨骼树里的 cdt（如 si=442 的主体 cdt）：用裸格式解析器
        if name_lower.startswith("cdt"):
            try:
                m = _parse_cdt_mesh(r)
                meshes[i] = m
            except Exception:
                pass
            continue

        # 普通骨骼网格：标准结构解析
        try:
            m = _parse_mesh_structured(r, bone["linkInCount"], bone["name"])
            meshes[i] = m
        except MeshFormatError:
            pass
        except Exception:
            pass
    return meshes

# ===========================================================================
# Resync scan
# ===========================================================================

_RESYNC_SCAN_LIMIT = 1048576


def _resync_scan(data, start, limit=_RESYNC_SCAN_LIMIT, next_index_hint=None,
                 excluded_self_indices=None):
    """扫描下一个合法节点头。

    next_index_hint: 若提供，只接受 selfIndex == hint 的节点（严格匹配）
    excluded_self_indices: 若提供，排除这些 selfIndex（默认 None，不用此过滤）
                           注意：MudRunner 的 selfIndex 既不单调也不唯一
                           （Shaft1a 等特殊节点可能与根节点 selfIndex=0 重复）
    """
    end = min(start + limit, len(data) - 100)
    if end <= start:
        return -1

    def _accept(cand):
        n, ok = _decode_node_header(data, cand)
        if not ok:
            return None
        si = n["selfIndex"]
        if next_index_hint is not None and si != next_index_hint:
            return None
        if excluded_self_indices is not None and si in excluded_self_indices:
            return None
        return n

    # 步骤 0：直接检查 start 附近
    if next_index_hint is not None or excluded_self_indices is not None:
        # 先扫 start 附近 20 字节（覆盖非对齐 + 对齐边缘）
        head_end = min(start + 20, end)
        for delta in range(0, head_end - start):
            if _accept(start + delta) is not None:
                return start + delta
        # 全局 4 字节对齐扫描
        aligned_start = (start + 20 + 3) & ~3
        for cand in range(aligned_start, end, 4):
            if _accept(cand) is not None:
                return cand
    elif _decode_node_header(data, start)[1]:
        return start

    # 步骤 1：前缀扫描
    for prefix in (b"Mesh_", b"Bone", b"mesh_", b"wheel", b"Wheel",
                   b"cdt", b"cdT", b"Shaft", b"Socket", b"node_"):
        pos = start + 1
        while pos < end:
            hit = data.find(prefix, pos, end)
            if hit == -1:
                break
            for back in (12, 16, 8, 20, 24):
                cand = hit - back
                if cand > start and _accept(cand) is not None:
                    return cand
            pos = hit + 1

    # 步骤 2：全局 4 字节对齐兜底
    # 注意：excluded_self_indices 是"过滤条件"，不满足就 continue
    aligned_start = (start + 3) & ~3
    for cand in range(aligned_start, end, 4):
        n, ok = _decode_node_header(data, cand)
        if not ok:
            continue
        if excluded_self_indices is not None and n["selfIndex"] in excluded_self_indices:
            continue  # 过滤：已解析过的 selfIndex 丢弃，继续找下一个
        return cand

    return -1


# ===========================================================================
# Parse file entirely
# ===========================================================================
def _estimate_node_skip(data, base):
    """估算从节点起始到下一节点的大致距离。

    节点头后面是 4x4 matrix + 网格数据（可选）。
    网格数据 = 网格头 + linkMatrices + VertexDefs + 顶点 + 三角形 + padding。
    保守估计：vc * 48 + tc * 6 + 4096（48 = 最大常见 stride）。

    注意：此函数当前不被主循环调用，保留作为未来可能的兜底参考。
    """
    if base + 8 > len(data):
        return 0
    n, ok = _decode_node_header(data, base)
    if not ok:
        return 0
    name_len = n.get("nl", 0)
    hdr_size = n.get("_name_hdr_size", 16)
    mesh_start = base + hdr_size + name_len + 64
    if mesh_start + 8 > len(data):
        return 0
    try:
        vc, tc = struct.unpack_from("<ii", data, mesh_start)
    except struct.error:
        return 0
    if not (0 < vc <= 2000000 and 0 < tc <= 4000000):
        return 0
    return (mesh_start - base) + vc * 48 + tc * 6 + 4096


def parse_combinexmesh(filepath, enable_resync=True):
    with open(filepath, "rb") as fh:
        data = fh.read()
    r = Reader(data)

    xml_length = r.s32()
    if not (2 < xml_length < len(data)):
        raise MeshFormatError("Not a CombineXMesh file (bad XML header length)")
    xml = r.read(xml_length - 2).decode("cp1251", errors="replace")
    if "<" not in xml[:64]:
        raise MeshFormatError("Not a CombineXMesh file (missing XML header)")
    r.read(6)

    node_count = r.s32()
    r.f32s(6)
    r.s32()
    if not (0 < node_count <= 65535):
        raise MeshFormatError("Bad node count %d" % node_count)

    xml_end = r.tell()

    aligned = False
    # 【修复 1】扩大搜索范围到 8192，并排除 cdt_mesh 假节点
    for off in range(xml_end, min(xml_end + 8192, len(data) - 100)):
        n, ok = _decode_node_header(data, off)
        if ok and n["selfIndex"] == 0 and "cdt_mesh" not in n["name"].lower():
            r.seek(off)
            aligned = True
            print("MudRunnerImporter: first node at 0x%X" % off)
            break
    if not aligned:
        for off in range(xml_end, min(xml_end + 8192, len(data) - 100)):
            if _decode_node_header(data, off)[1]:
                r.seek(off)
                aligned = True
                print("MudRunnerImporter: first node at 0x%X (loose)" % off)
                break
    if not aligned:
        print("MudRunnerImporter: WARNING: cannot find first node")
        return {"xml": xml, "nodes": [], "node_count": node_count}

    nodes = []
    _seen_self_indices = set()
    last_self_index = -1  # 仅用于日志，不作为不变量
    i = 0
    # 【关键】不信任 node_count（XML 里的定义数 ≠ binary 节点数）
    # 改为"读到文件末尾"，用 max_iter 防死循环
    max_iter = node_count * 4 + 100  # 宽松上限，防止解析器本身死循环
    while i < max_iter:
        base = r.tell()
        n, clean = _try_parse_node(r, data, i)

        if n is None:
            if not enable_resync:
                print("MudRunnerImporter: node %d header fail at 0x%X, stop"
                      % (i, base))
                break
            # 【关键】用 excluded_self_indices 而非 min_self_index
            # Shaft1a 这种 selfIndex=0 的特殊节点可能被 min_self_index 误过滤
            # 【关键】不传 excluded_self_indices，因为 Shaft1a 可能复用 selfIndex
            found = _resync_scan(data, base + 4, limit=2 * 1024 * 1024)
            if found == -1:
                found = _resync_scan(data, base + 4, limit=8 * 1024 * 1024)
            if found == -1:
                print("MudRunnerImporter: cannot resync at node %d, "
                      "no valid header within 8MB, stopping" % i)
                break

            # ---- 严格模式：只保证位置前进 ----
            _strict_check(found > base,
                          "n is None resync 往回跳: found=0x%X, base=0x%X, node %d",
                          found, base, i)
            n_check, ok = _decode_node_header(data, found)
            _strict_check(ok,
                          "n is None resync 命中位置 header 失败 @0x%X", found)
            # ---- 严格模式结束 ----

            r.seek(found)
            continue

         # 【关键】不检查 selfIndex 唯一性/单调性
        # Shaft1a 等特殊节点可能与根节点 selfIndex=0 重复
        # 只保证位置单调前进（在 _resync_scan 里用 found > cur 保证）
        _seen_self_indices.add(n["selfIndex"])  # 仅记录，不用于过滤
        last_self_index = max(last_self_index, n["selfIndex"])  # 仅日志
        nodes.append(n)
        i += 1
        # 不再 i >= node_count 就 break，改为判断"是否到达文件末尾"
        if r.tell() >= len(data) - 100:
            break

        if clean:
            continue
        if not enable_resync:
            break

        cur = r.tell()
        # 【关键】不传 excluded_self_indices
        found = _resync_scan(data, cur + 4, limit=64 * 1024)
        if found == -1:
            found = _resync_scan(data, cur + 4, limit=2 * 1024 * 1024)
        if found == -1:
            found = _resync_scan(data, cur + 4, limit=8 * 1024 * 1024)
        if found == -1:
            print("MudRunnerImporter: cannot resync after node %d (%r), stopping"
                  % (i - 1, n.get("name", "?")))
            break

        # ---- 严格模式：只保证位置前进 ----
        _strict_check(found > cur,
                      "resync 往回跳: found=0x%X, cur=0x%X, node %d",
                      found, cur, i - 1)
        n_check, ok = _decode_node_header(data, found)
        _strict_check(ok,
                      "resync 命中位置 header 失败 @0x%X", found)
        # ---- 严格模式结束 ----

        if (found - cur) > 64 * 1024:
            print("MudRunnerImporter: resync after node %d (%r): +%d bytes"
                  % (i - 1, n.get("name", "?"), found - cur))
        r.seek(found)

    print("MudRunnerImporter: parsed %d / %d node(s)" % (len(nodes), node_count))
    meshes = sum(1 for n in nodes if n.get("mesh"))
    print("MudRunnerImporter: %d mesh(es) parsed at node level" % meshes)

    return {"xml": xml, "nodes": nodes, "node_count": node_count}


def _fill_missing_parents(bones):
    """为悬空的 parentIndex 创建 Placeholder 骨骼（虚拟根）。"""
    scanned_si = {b["selfIndex"] for b in bones}
    missing = {}
    for b in bones:
        pi = b["parentIndex"]
        # -1 / -2 都表示真根，不需要补 Placeholder
        if pi in (-1, -2):
            continue
        if pi not in scanned_si:
            missing.setdefault(pi, []).append(b)

    placeholders = []
    for si, children in missing.items():
        # 强制 Placeholder 坐标为原点 (0,0,0)，不使用子节点重心
        m = [[1.0, 0.0, 0.0, 0.0],
             [0.0, 1.0, 0.0, 0.0],
             [0.0, 0.0, 1.0, 0.0],
             [0.0, 0.0, 0.0, 1.0]]
        placeholders.append({
            "offset": -1,
            "name": "Placeholder_%d" % si,
            "selfIndex": si,
            "parentIndex": -1,
            "linkInCount": 0,
            "id": -si - 1,
            "matrix_end": -1,
            "matrix": m,
        })
    return placeholders


def parse_combinexmesh_v2(filepath, enable_resync=True):
    with open(filepath, "rb") as fh:
        data = fh.read()
    r = Reader(data)

    xml_length = r.s32()
    if not (2 < xml_length < len(data)):
        raise MeshFormatError("Not a CombineXMesh file (bad XML header length)")
    xml = r.read(xml_length - 2).decode("cp1251", errors="replace")
    if "<" not in xml[:64]:
        raise MeshFormatError("Not a CombineXMesh file (missing XML header)")
    r.read(6)
    node_count = r.s32()
    r.f32s(6)
    r.s32()
    if not (0 < node_count <= 65535):
        raise MeshFormatError("Bad node count %d" % node_count)
    v4_end = r.tell()  # v4 的起点（多 38 字节），仅用于对比打印
    scan_start = 4 + xml_length - 2
    print("MudRunnerImporter: scan starts at 0x%X (xml_end=0x%X, v4_would_be=0x%X)"
          % (scan_start, scan_start, v4_end))

    # 阶段 1：骨骼扫描（严格递增 selfIndex）
    bones = _scan_sequential_bones(data, scan_start)
    print("MudRunnerImporter: scanned %d bone(s) sequentially" % len(bones))

    # 阶段 1.2：提前解析 SocketPoint（用于过滤 binary 占位符）
    sockets = _parse_socket_points_from_xml(xml)
    socket_names = {sp["name"] for sp in sockets}
    print("MudRunnerImporter: %d socket(s) from XML" % len(sockets))

    # 阶段 1.5：补扫
    extra = _scan_remaining_nodes(data, scan_start, bones)
    if extra:
        # 过滤 SocketPoint 的 binary 占位符：
        # 这类节点有 header + matrix 但无 mesh，是 XML SocketPoint 在 binary
        # 里的占位，应该由 XML 创建 Locator，不应该建 Joint。
        filtered = [n for n in extra
                    if not (n["name"] in socket_names and not n.get("mesh"))]
        skipped = len(extra) - len(filtered)
        if skipped:
            print("MudRunnerImporter: filtered %d SocketPoint placeholder(s)" % skipped)
        if filtered:
            print("MudRunnerImporter: scan+ kept %d extra node(s)" % len(filtered))
            bones = bones + filtered

    # 阶段 1.6：magic pi 修正
    bones = _fix_magic_parents(bones)

    # 阶段 2：从 XML 读 SocketPoint
    sockets = _parse_socket_points_from_xml(xml)
    print("MudRunnerImporter: %d socket(s) from XML" % len(sockets))

    # 阶段 3：cdt 扫描（独立碰撞网格）
    cdts = _scan_cdt_meshes(data, bones, scan_start)
    print("MudRunnerImporter: %d cdt mesh(es) discovered" % len(cdts))

    meshes_by_bone = _parse_meshes_for_bones(data, bones)
    print("MudRunnerImporter: parsed %d mesh(es) from bones"
          % len(meshes_by_bone))

    placeholders = _fill_missing_parents(bones)
    if placeholders:
        print("MudRunnerImporter: added %d placeholder(s) for missing parents"
              % len(placeholders))
        bones = bones + placeholders

    nodes = []
    for i, bone in enumerate(bones):
        nodes.append({
            "id": bone.get("id", i),
            "parentIndex": bone["parentIndex"],
            "selfIndex": bone["selfIndex"],
            "parentId": bone["parentIndex"],
            "linkInCount": bone["linkInCount"],
            "name": bone["name"],
            "_name_hdr_size": 16,
            "nl": len(bone["name"].encode("cp1251")) + 1,
            "matrix": bone["matrix"],
            "mesh": meshes_by_bone.get(i),
        })

    print("MudRunnerImporter: parsed %d / %d node(s)"
          % (len(nodes), node_count))
    meshes = sum(1 for n in nodes if n.get("mesh"))
    print("MudRunnerImporter: %d mesh(es) parsed at node level" % meshes)
    return {"xml": xml, "nodes": nodes, "node_count": node_count,
            "sockets": sockets, "cdts": cdts}

# ===========================================================================
# XML 材质解析
# ===========================================================================

def parse_xml_materials(xml):
    materials = {}
    mesh_to_material = {}
    for block in re.findall(r"<Material\b([^>]*?)/>", xml, re.S):
        attrs = dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', block))

        name = attrs.get("Name")
        mesh_parts = attrs.get("MeshParts", "")

        if not name:
            parts = [p.strip() for p in mesh_parts.split(",") if p.strip()]
            if not parts:
                continue
            name = parts[0]

        materials[name] = attrs

        for part in mesh_parts.split(","):
            part = part.strip()
            if not part:
                continue
            m = re.match(r"^(.+?)(?:\s+(\d+))?$", part)
            if not m:
                continue
            base = m.group(1).strip().lower()
            submesh = int(m.group(2)) if m.group(2) is not None else None
            mesh_to_material.setdefault(base, []).append((submesh, name))

    return materials, mesh_to_material


# ===========================================================================
# Matrix helpers
# ===========================================================================

def _mat4_mul(a, b):
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        ai0, ai1, ai2, ai3 = a[i]
        for j in range(4):
            out[i][j] = (ai0 * b[0][j] + ai1 * b[1][j] +
                         ai2 * b[2][j] + ai3 * b[3][j])
    return out


def _mat4_xform_point(m, p):
    x, y, z = p[0], p[1], p[2]
    return (x * m[0][0] + y * m[1][0] + z * m[2][0] + m[3][0],
            x * m[0][1] + y * m[1][1] + z * m[2][1] + m[3][1],
            x * m[0][2] + y * m[1][2] + z * m[2][2] + m[3][2])


def _mat3_inverse_transpose(m3):
    a, b, c = m3[0]
    d, e, f = m3[1]
    g, h, i = m3[2]
    det = (a * (e * i - f * h)
           - b * (d * i - f * g)
           + c * (d * h - e * g))
    if abs(det) < 1e-12:
        return None
    inv_det = 1.0 / det
    return [
        [(e * i - f * h) * inv_det, (c * h - b * i) * inv_det,
         (b * f - c * e) * inv_det],
        [(f * g - d * i) * inv_det, (a * i - c * g) * inv_det,
         (c * d - a * f) * inv_det],
        [(d * h - e * g) * inv_det, (b * g - a * h) * inv_det,
         (a * e - b * d) * inv_det],
    ]


def _mat3_xform_vec(m3, v):
    x, y, z = v[0], v[1], v[2]
    return (x * m3[0][0] + y * m3[1][0] + z * m3[2][0],
            x * m3[0][1] + y * m3[1][1] + z * m3[2][1],
            x * m3[0][2] + y * m3[1][2] + z * m3[2][2])


def _mirror_x_point(p):
    return (-p[0], p[1], p[2])


def _build_self_index_map(nodes):
    """建立 selfIndex -> 数组下标 的映射（跳过节点时 selfIndex 会带空洞）。"""
    m = {}
    for i, n in enumerate(nodes):
        si = n.get("selfIndex", i)
        if si not in m:
            m[si] = i
    return m


def _compute_world_matrices(nodes):
    self_to_idx = _build_self_index_map(nodes)
    worlds = [None] * len(nodes)
    visiting = set()

    def world(i):
        if worlds[i] is not None:
            return worlds[i]
        if i in visiting:
            return nodes[i]["matrix"]
        visiting.add(i)
        n = nodes[i]
        local = n["matrix"]
        psi = n.get("parentIndex", -1)
        pidx = self_to_idx.get(psi, -1)
        if 0 <= pidx < len(nodes) and pidx != i:
            m = _mat4_mul(local, world(pidx))
        else:
            m = local
        visiting.discard(i)
        worlds[i] = m
        return m

    for i in range(len(nodes)):
        world(i)
    return worlds, self_to_idx


# ===========================================================================
# Joint determination & Skeleton
# ===========================================================================

def _nodes_needing_joint(nodes, self_to_idx):
    needed = set()
    # 收集所有被作为父级的 selfIndex
    parent_sis = {n.get("parentIndex") for n in nodes if n.get("parentIndex") >= 0}
    
    for i, n in enumerate(nodes):
        name_lower = (n.get("name") or "").lower()
        if name_lower.startswith("socket"):
            continue
        # 如果是叶子网格（有 mesh 且不是任何节点的父级），不建 Joint
        if n.get("mesh") and n.get("selfIndex") not in parent_sis:
            continue
        needed.add(i)
    return needed


def _nearest_joint_ancestor_index(nodes, need_joint, i, self_to_idx):
    psi = nodes[i].get("parentIndex", -1)
    seen = {i}
    while True:
        pidx = self_to_idx.get(psi, -1)
        if not (0 <= pidx < len(nodes)):
            return None
        if pidx in seen:
            return None
        seen.add(pidx)
        if pidx in need_joint:
            return pidx
        psi = nodes[pidx].get("parentIndex", -1)


def _get_maya_matrix(w):
    tx, ty, tz = -w[3][0], w[3][1], w[3][2]

    def normalize(v):
        l = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        if l > 1e-8:
            return [x / l for x in v]
        return v

    x_axis = normalize([-w[0][0], -w[1][0], -w[2][0]])
    y_axis = normalize([w[0][1], w[1][1], w[2][1]])
    z_axis = normalize([w[0][2], w[1][2], w[2][2]])

    return [
        x_axis[0], x_axis[1], x_axis[2], 0.0,
        y_axis[0], y_axis[1], y_axis[2], 0.0,
        z_axis[0], z_axis[1], z_axis[2], 0.0,
        tx, ty, tz, 1.0
    ]


def _build_skeleton(nodes, worlds, need_joint, self_to_idx, prefix="", scale=1.0):
    joint_by_index = [None] * len(nodes)
    actual_names = [None] * len(nodes)
    joint_long_names = [None] * len(nodes)

    visiting = set()

    def make_joint_name(i):
        raw = nodes[i].get("name") or ("node_%d" % i)
        base = _safe_maya_name((prefix + "_" + raw) if prefix else raw, "joint_%d" % i)
        name = base
        k = 1
        while cmds.objExists(name):
            name = "%s_%03d" % (base, k)
            k += 1
        return name

    def create_joint(i):
        if joint_by_index[i] is not None:
            return joint_by_index[i]
        if i in visiting:
            return None
        visiting.add(i)

        parent_j = None
        pidx = _nearest_joint_ancestor_index(nodes, need_joint, i, self_to_idx)
        if pidx is not None:
            parent_j = create_joint(pidx)

        cmds.select(clear=True)

        if i >= len(worlds):
            visiting.discard(i)
            return None

        w = worlds[i]
        if abs(w[3][0]) > 100000.0 or abs(w[3][1]) > 100000.0 or abs(w[3][2]) > 100000.0:
            w = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

        m = _get_maya_matrix(w)
        if scale != 1.0:
            for r in range(3):
                for c in range(4):
                    m[r * 4 + c] *= scale

        temp = cmds.spaceLocator(absolute=True)[0]
        cmds.xform(temp, matrix=m, worldSpace=True)
        rot = cmds.getAttr(temp + ".rotate")[0]
        cmds.delete(temp)

        pos = (-w[3][0], w[3][1], w[3][2])
        if scale != 1.0:
            pos = (pos[0] * scale, pos[1] * scale, pos[2] * scale)

        jname = make_joint_name(i)
        j = cmds.joint(position=pos, orientation=rot, name=jname)
        actual_names[i] = j
        joint_by_index[i] = j

        if parent_j:
            plongs = cmds.ls(parent_j, long=True)
            ptarget = plongs[0] if plongs else parent_j
            # 参考 2046 的关键：使用 absolute 保证骨骼不偏移
            cmds.parent(j, ptarget, absolute=True)

        try:
            longs = cmds.ls(j, long=True)
            if longs:
                joint_long_names[i] = longs[0]
        except Exception:
            pass

        visiting.discard(i)
        return j

    for i in range(len(nodes)):
        if i in need_joint:
            create_joint(i)
    cmds.select(clear=True)

    created = sum(1 for j in joint_by_index if j is not None)
    print("MudRunnerImporter: created %d joint(s) (of %d node(s))"
          % (created, len(nodes)))

    return actual_names, joint_long_names


def _build_socket_locators(nodes, worlds, self_to_idx, need_joint,
                            actual_joint_names, joint_long_names, scale=1.0):
    """SocketPoint 节点用 Maya locator 表示（不生成 joint）。"""
    created = 0
    for i, n in enumerate(nodes):
        name = (n.get("name") or "")
        if not name.lower().startswith("socket"):
            continue
        if i >= len(worlds) or worlds[i] is None:
            continue
        w = worlds[i]
        tx, ty, tz = -w[3][0], w[3][1], w[3][2]
        if scale != 1.0:
            tx, ty, tz = tx * scale, ty * scale, tz * scale
        base = _safe_maya_name(name, "socket_%d" % i)
        safe = base
        k = 1
        while cmds.objExists(safe):
            safe = "%s_%03d" % (base, k)
            k += 1
        loc = cmds.spaceLocator(position=(tx, ty, tz), name=safe)[0]
        pidx = _nearest_joint_ancestor_index(nodes, need_joint, i, self_to_idx)
        if pidx is not None:
            target = joint_long_names[pidx] or actual_joint_names[pidx]
            if target and cmds.objExists(target):
                try:
                    cmds.parent(loc, target, absolute=True)
                except Exception:
                    pass
        created += 1
    if created:
        print("MudRunnerImporter: created %d SocketPoint locator(s)" % created)


# ===========================================================================
# Mesh creation & UV
# ===========================================================================

def _make_mpoint_array(positions):
    arr = om.MPointArray()
    arr.setLength(len(positions))
    for i, p in enumerate(positions):
        arr[i] = om.MPoint(p[0], p[1], p[2])
    return arr


def _create_mesh(desired_name, verts, faces, uv_layers, normals, flip_v=True):
    pts = _make_mpoint_array(verts)

    poly_counts = om.MIntArray()
    poly_connects = om.MIntArray()
    for f in faces:
        poly_counts.append(3)
        poly_connects.append(f[0])
        poly_connects.append(f[1])
        poly_connects.append(f[2])

    mesh_fn = om.MFnMesh()
    transform_mobj = mesh_fn.create(pts, poly_counts, poly_connects)
    if transform_mobj is None or transform_mobj.isNull():
        return None

    transform_long = ""
    try:
        dag_fn = om.MFnDagNode(transform_mobj)
        short_name = dag_fn.partialPathName()
        ls_res = cmds.ls(short_name, long=True)
        transform_long = ls_res[0] if ls_res else short_name
    except Exception:
        return None

    safe = _safe_maya_name(desired_name, "mesh")
    try:
        transform_long = cmds.rename(transform_long, safe)
        if transform_long and not transform_long.startswith("|"):
            transform_long = (cmds.ls(transform_long, long=True) or [transform_long])[0]
    except Exception:
        pass

    try:
        shapes = cmds.listRelatives(transform_long, shapes=True) or []
        for s in shapes:
            cmds.setAttr(s + ".doubleSided", 1)
        for i in range(mesh_fn.numEdges):
            mesh_fn.setEdgeSmoothing(i, True)
    except Exception:
        pass

    if normals:
        n_arr = om.MFloatVectorArray()
        for n in normals:
            n_arr.append(om.MFloatVector(n[0], n[1], n[2]))
        try:
            mesh_fn.setVertexNormals(n_arr)
        except Exception:
            pass

    return transform_long


def _apply_uvs_to_mesh(mesh_long, faces, uv_layers, flip_v):
    if not uv_layers:
        return
    try:
        shapes = cmds.listRelatives(mesh_long, shapes=True, fullPath=True) or []
        if not shapes:
            return
        shape_name = shapes[0]

        sel = om.MSelectionList()
        sel.add(shape_name)
        dag = sel.getDagPath(0)
        mesh_fn = om.MFnMesh(dag)

        for layer_idx, (uv_name, uv_data) in enumerate(uv_layers):
            if not uv_data:
                continue
            uv_set_name = "map1" if layer_idx == 0 else _safe_maya_name(uv_name, "uvSet")
            uv_sets = mesh_fn.getUVSetNames()
            if uv_set_name not in uv_sets:
                mesh_fn.createUVSet(uv_set_name)

            vert_to_uv = {}
            u_vals = []
            v_vals = []
            for face in faces:
                for vert_idx in face:
                    if vert_idx not in vert_to_uv:
                        if 0 <= vert_idx < len(uv_data):
                            u, v = uv_data[vert_idx]
                            vert_to_uv[vert_idx] = len(u_vals)
                            u_vals.append(float(u))
                            v_vals.append(1.0 - float(v) if flip_v else float(v))
                        else:
                            vert_to_uv[vert_idx] = len(u_vals)
                            u_vals.append(0.0)
                            v_vals.append(0.0)

            u_array = om.MFloatArray(u_vals)
            v_array = om.MFloatArray(v_vals)
            mesh_fn.setUVs(u_array, v_array, uv_set_name)

            actual_polys = mesh_fn.numPolygons
            if actual_polys != len(faces):
                continue

            face_counts = om.MIntArray()
            face_uv_ids = om.MIntArray()
            for face in faces:
                face_counts.append(len(face))
                for vert_idx in face:
                    face_uv_ids.append(vert_to_uv[vert_idx])

            try:
                mesh_fn.assignUVs(face_counts, face_uv_ids, uv_set_name)
            except RuntimeError:
                continue

        cmds.polyUVSet(shape_name, currentUVSet=True, uvSet="map1")
    except Exception:
        print("MudRunnerImporter: UV setup failed for %r" % mesh_long)


# ===========================================================================
# Material System
# ===========================================================================

TEXTURE_EXTS = (".dds", ".tga", ".png", ".jpg", ".tif")
NONCOLOR_KEYS = ("NormalMap", "ShadingMap")
COLLISION_MATERIAL_NAME = "MudRunner_Collision"
COLLISION_COLOR = (1.0, 0.30, 0.05)
COLLISION_TRANSPARENCY = 0.35
_MATERIAL_CACHE = {}


def _color_for_name(name):
    """根据材质名生成稳定的 fallback 颜色（无贴图时用）。"""
    if not name:
        return (0.5, 0.5, 0.5)
    h = 0
    for c in str(name):
        h = (h * 131 + ord(c)) & 0xFFFFFFFF
    r = 0.35 + ((h) & 0xFF) / 255.0 * 0.55
    g = 0.35 + ((h >> 8) & 0xFF) / 255.0 * 0.55
    b = 0.35 + ((h >> 16) & 0xFF) / 255.0 * 0.55
    return (r, g, b)


def _set_file_color_space(file_node, key):
    if key in NONCOLOR_KEYS:
        cs_str, cs_int = "Raw", 1
    else:
        cs_str, cs_int = "sRGB", 0
    try:
        cmds.setAttr(file_node + ".colorSpace", cs_str, type="string")
        return
    except Exception:
        pass
    try:
        cmds.setAttr(file_node + ".colorSpace", cs_int)
    except Exception:
        pass


class MaterialBuilder(object):
    def __init__(self, tex_dir):
        self.tex_dir = tex_dir
        self.file_index = self._index_textures(tex_dir)
        self.cache = {}
        self._missing_texture_mats = []

    @staticmethod
    def _index_textures(tex_dir):
        index = {}
        if tex_dir and os.path.isdir(tex_dir):
            for root, _dirs, files in os.walk(tex_dir):
                for f in files:
                    index.setdefault(f.lower(), os.path.join(root, f))
        return index

    def resolve_texture(self, ref):
        if not ref or (not self.file_index and not self.tex_dir):
            return None
        rel = ref.replace("\\", "/").strip("/")
        direct = os.path.join(self.tex_dir, rel)
        if os.path.isfile(direct):
            return direct
        stem = os.path.splitext(os.path.basename(rel))[0].lower()
        flat = os.path.splitext(rel)[0].replace("/", "_").lower()
        for base in (stem, flat):
            for ext in TEXTURE_EXTS:
                hit = self.file_index.get(base + ext)
                if hit:
                    return hit
        for ext in TEXTURE_EXTS:
            suffix = stem + ext
            for fname, path in self.file_index.items():
                if fname.endswith(suffix):
                    return path
        return None

    def get(self, name, props=None, fallback_color=None):
        if name in self.cache:
            cached = self.cache[name]
            if cached is None or cmds.objExists(cached):
                return cached
            else:
                del self.cache[name]

        if name in _MATERIAL_CACHE:
            cached = _MATERIAL_CACHE[name]
            if cached is None or cmds.objExists(cached):
                self.cache[name] = cached
                return cached
            else:
                del _MATERIAL_CACHE[name]

        props = props or {}
        resolved = {}
        for key, value in props.items():
            if key.endswith("Map") and value:
                path = self.resolve_texture(value)
                if path:
                    resolved[key] = path

        try:
            if resolved:
                sg = self._build_textured(name, resolved, props)
            else:
                if props and name not in self._missing_texture_mats:
                    self._missing_texture_mats.append(name)
                color = fallback_color or _color_for_name(name)
                sg = self._build_solid_phong(name, color)
        except Exception:
            sg = None

        self.cache[name] = sg
        _MATERIAL_CACHE[name] = sg
        return sg

    def report_missing_textures(self):
        if not self._missing_texture_mats:
            return
        mats = self._missing_texture_mats
        self._missing_texture_mats = []
        print("MudRunnerImporter: WARNING: no textures found for %d material(s): %s"
              % (len(mats), ", ".join(repr(m) for m in mats)))

    def get_collision(self):
        if COLLISION_MATERIAL_NAME in _MATERIAL_CACHE:
            return _MATERIAL_CACHE[COLLISION_MATERIAL_NAME]
        try:
            sg = self._build_solid_phong(
                COLLISION_MATERIAL_NAME, COLLISION_COLOR,
                transparency=COLLISION_TRANSPARENCY)
        except Exception:
            sg = None
        _MATERIAL_CACHE[COLLISION_MATERIAL_NAME] = sg
        return sg

    @staticmethod
    def _acquire_phong(name):
        safe = _safe_maya_name(name, "phong")
        if cmds.objExists(safe):
            if cmds.nodeType(safe) == "phong":
                return safe
            safe = safe + "#"
        try:
            return cmds.shadingNode("phong", asShader=True, name=safe)
        except Exception:
            return cmds.shadingNode("phong", asShader=True, name=safe + "#")

    def _build_solid_phong(self, name, rgb, transparency=0.0):
        sg_name = _safe_maya_name(name, "mat") + "_SG"
        shader = self._acquire_phong(name)
        cmds.setAttr(shader + ".color", rgb[0], rgb[1], rgb[2], type="double3")
        cmds.setAttr(shader + ".cosinePower", 15.0)
        cmds.setAttr(shader + ".specularColor", 0.15, 0.15, 0.15, type="double3")
        if transparency > 0.0:
            cmds.setAttr(shader + ".transparency",
                         transparency, transparency, transparency,
                         type="double3")
        return self._ensure_shading_group(sg_name, shader)

    def _build_textured(self, name, resolved_maps, props=None):
        sg_name = _safe_maya_name(name, "mat") + "_SG"
        shader = self._acquire_phong(name)

        try:
            cmds.setAttr(shader + ".specularColor", lock=False)
            cmds.setAttr(shader + ".color", lock=False)
            cmds.setAttr(shader + ".cosinePower", lock=False)
            existing = cmds.listConnections(shader + ".specularColor",
                                            source=True, destination=False)
            if existing:
                for e in existing:
                    try:
                        cmds.disconnectAttr(e + ".outAlpha", shader + ".specularColorR")
                        cmds.disconnectAttr(e + ".outAlpha", shader + ".specularColorG")
                        cmds.disconnectAttr(e + ".outAlpha", shader + ".specularColorB")
                    except Exception:
                        pass
        except Exception:
            pass

        try:
            cmds.setAttr(shader + ".color", 1.0, 1.0, 1.0, type="double3")
            cmds.setAttr(shader + ".cosinePower", 15.0)
            cmds.setAttr(shader + ".specularColor", 0.15, 0.15, 0.15, type="double3")
        except Exception:
            pass

        for key, path in resolved_maps.items():
            self._wire_texture(shader, name, key, path)
        return self._ensure_shading_group(sg_name, shader)

    @staticmethod
    def _ensure_shading_group(sg_name, shader):
        if cmds.objExists(sg_name):
            sg = sg_name
        else:
            sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True)
            try:
                sg = cmds.rename(sg, sg_name)
            except Exception:
                try:
                    sg = cmds.rename(sg, sg_name + "#")
                except Exception:
                    pass
        try:
            cmds.connectAttr(shader + ".outColor", sg + ".surfaceShader", force=True)
        except Exception:
            pass
        return sg

    def _wire_texture(self, shader, mat_name, key, path):
        safe = _safe_maya_name(mat_name, "mat")
        file_node = cmds.shadingNode("file", asTexture=True,
                                     name="%s_%s_file#" % (safe, key))
        cmds.setAttr(file_node + ".fileTextureName", path, type="string")
        _set_file_color_space(file_node, key)
        p2d = cmds.shadingNode("place2dTexture", asUtility=True,
                               name="%s_%s_p2d#" % (safe, key))
        cmds.connectAttr(p2d + ".outUV", file_node + ".uvCoord", force=True)
        cmds.connectAttr(p2d + ".outUvFilterSize", file_node + ".uvFilterSize", force=True)
        if key in ("DiffuseMap", "AlbedoMap", "BaseColorMap", "ColorMap"):
            cmds.connectAttr(file_node + ".outColor", shader + ".color", force=True)
        elif key in ("NormalMap", "BumpMap"):
            bump = cmds.shadingNode("bump2d", asUtility=True,
                                    name="%s_%s_bump#" % (safe, key))
            cmds.connectAttr(file_node + ".outAlpha", bump + ".bumpValue", force=True)
            cmds.connectAttr(bump + ".outNormal", shader + ".normalCamera", force=True)
        elif key in ("SpecularMap", "GlossMap", "ShadingMap"):
            for ch in "RGB":
                cmds.connectAttr(file_node + ".outAlpha",
                                 shader + ".specularColor" + ch, force=True)
        elif key == "IllumMap":
            cmds.connectAttr(file_node + ".outColor", shader + ".incandescence", force=True)


# ===========================================================================
# Per-node mesh assembly
# ===========================================================================

def _is_collision_mesh(m, vdata):
    return (vdata["uv"] is None and vdata["normals"] is None) or \
           (m.get("name", "").lower() in ("cdt", "cdt_mesh"))


def _build_normals(m, vdata, world, skinned, options):
    if not vdata["normals"] or not options.get("import_normals", True):
        return None

    force_ws = options.get("debug_force_worldspace", False)

    if skinned and not force_ws:
        normal_mat = None
    else:
        world_3 = [row[:3] for row in world[:3]]
        normal_mat = _mat3_inverse_transpose(world_3)

    out = []
    for n in vdata["normals"]:
        if normal_mat is None:
            nx, ny, nz = n[0], n[1], n[2]
        else:
            nx, ny, nz = _mat3_xform_vec(normal_mat, n)
        nx = -nx
        length = (nx * nx + ny * ny + nz * nz) ** 0.5
        if length > 1e-8:
            out.append((nx / length, ny / length, nz / length))
        else:
            out.append((0.0, 0.0, 1.0))
    return out


def _parent_joint_index(node_index, nodes, need_joint, self_to_idx):
    if node_index in need_joint:
        return node_index
    return _nearest_joint_ancestor_index(nodes, need_joint, node_index, self_to_idx)


def _identity_matrix():
    return [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def _build_mesh_for_node(node, node_index, nodes, worlds, self_to_idx,
                         actual_joint_names, joint_long_names, need_joint,
                         material_builder, overrides, options):
    m = node["mesh"]
    vdata = m["vdata"]
    positions = vdata["positions"]
    if not positions:
        return None

    node_name_lower = (node.get("name") or "").lower()
    mesh_name_lower = m.get("name", "").lower()
    is_collision = (
        _is_collision_mesh(m, vdata) or
        mesh_name_lower in ("cdt", "cdt_mesh") or
        mesh_name_lower.startswith("cdt")
    )

    is_joint = node_index in need_joint
    print("  [mesh] %-45s v=%-6d t=%-6d mats=%d collision=%s joint=%s"
          % ((m["name"] or node["name"] or "?")[:45],
             len(positions), len(m["triangles"]),
             len(m["materials"]), is_collision, is_joint))

    skinned = m["linkOutCount"] > 0
    if node_index < len(worlds):
        world = worlds[node_index]
    else:
        pidx_w = node.get("parentIndex", -1)
        if 0 <= pidx_w < len(worlds):
            world = worlds[pidx_w]
        else:
            world = _identity_matrix()
    scale = options.get("scale", 1.0)

    # 检查是否勾选了 Debug 强制世界坐标选项
    force_ws = options.get("debug_force_worldspace", False)

    verts = []
    if not skinned or force_ws:
        # 静态网格，或者勾选了 Debug 强制世界坐标
        for p in positions:
            world_p = _mat4_xform_point(world, p)
            mp = _mirror_x_point(world_p)
            if scale != 1.0:
                verts.append((mp[0] * scale, mp[1] * scale, mp[2] * scale))
            else:
                verts.append(mp)
    else:
        # 蒙皮网格且未勾选 Debug：保持原始局部坐标
        for p in positions:
            mp = _mirror_x_point(p)
            if scale != 1.0:
                verts.append((mp[0] * scale, mp[1] * scale, mp[2] * scale))
            else:
                verts.append(mp)

    faces = [(t[0], t[2], t[1]) for t in m["triangles"]]

    uv_layers = []
    if vdata["uv"]:
        uv_layers.append(("UVMap", vdata["uv"]))
    if vdata["uv2"]:
        uv_layers.append(("UVMap2", vdata["uv2"]))

    normals_out = _build_normals(m, vdata, world, skinned, options)

    node_name_safe = _safe_maya_name(node.get("name") or "node", "node")
    if is_collision:
        base_desired = node.get("name") or "cdt"
    else:
        base_desired = node.get("name") or m["name"] or node_name_safe

    desired_base = _safe_maya_name(base_desired, "mesh")
    if cmds.objExists(desired_base):
        # 名字被占用（通常是同名的 joint），使用 _mesh 后缀，避免 _001 等不明后缀
        desired = desired_base + "_mesh"
        k = 1
        while cmds.objExists(desired):
            desired = "%s_%03d" % (desired_base + "_mesh", k)
            k += 1
    else:
        desired = desired_base

    mesh_long = _create_mesh(
        desired, verts, faces, uv_layers, normals_out,
        flip_v=options.get("flip_v", True))
    if not mesh_long:
        return None

    parent_idx = _parent_joint_index(node_index, nodes, need_joint, self_to_idx)
    parent_short = (actual_joint_names[parent_idx] if parent_idx is not None else None)
    parent_long = (joint_long_names[parent_idx] if parent_idx is not None else None)

    # --- 网格挂载层级（不分刚体/蒙皮，全部挂到正确的 Joint 下） ---
    parent_target = parent_long or parent_short
    if parent_target and cmds.objExists(parent_target):
        try:
            # absolute=True 保证蒙皮网格的顶点坐标在挂载时不发生偏移
            res = cmds.parent(mesh_long, parent_target, absolute=True, shape=False)
            if res:
                res_longs = cmds.ls(res[0], long=True)
                mesh_long = res_longs[0] if res_longs else res[0]
        except Exception:
            pass

    # CenterPivot 仅对静态网格执行，因为蒙皮网格的 Pivot 通常是世界原点或绑定骨骼
    if not skinned:
        try:
            cmds.CenterPivot(mesh_long)
        except Exception:
            pass

    # --- 材质分配 ---
    shapes = cmds.listRelatives(mesh_long, shapes=True, fullPath=True) or []
    mesh_shape_long = shapes[0] if shapes else mesh_long

    if is_collision:
        sg = material_builder.get_collision()
        if sg:
            _assign_faces_to_sg(mesh_shape_long, list(range(len(faces))), sg)
    else:
        mesh_to_material = options.get("_mesh_to_material") or {}
        all_materials = options.get("_all_materials") or {}

        lookup_names = []
        m_name = m.get("name", "").lower()
        node_name = node_name_lower

        if m_name and m_name != "unknown_mesh":
            lookup_names.append(m_name)
            if m_name.startswith("mesh_"):
                lookup_names.append(m_name[5:])
            if m_name.replace("__", "_") != m_name:
                lookup_names.append(m_name.replace("__", "_"))

        if node_name and node_name not in lookup_names:
            lookup_names.append(node_name)
            if node_name.startswith("mesh_"):
                lookup_names.append(node_name[5:])

        special_fallbacks = {
            "_windshield": "window",
            "windshield": "window",
            "_cockpit": "interior",
            "cockpit": "interior"
        }
        for sn, fallback_mat in special_fallbacks.items():
            if sn in lookup_names:
                lookup_names.append(fallback_mat)

        entries = None
        for ln in lookup_names:
            entries = mesh_to_material.get(ln)
            if entries:
                break

        assigned = False
        if entries:
            by_mat = {}
            for submesh_idx, mat_name in entries:
                props = all_materials.get(mat_name, {})
                sg = material_builder.get(mat_name, props,
                                          fallback_color=_color_for_name(mat_name))
                if not sg:
                    continue
                if submesh_idx is None:
                    by_mat[mat_name] = list(range(len(faces)))
                else:
                    if submesh_idx < len(m["submeshes"]):
                        s = m["submeshes"][submesh_idx]
                        face_list = list(range(
                            s["triangleOffset"],
                            min(s["triangleOffset"] + s["triangleCount"],
                                len(faces))))
                        by_mat.setdefault(mat_name, []).extend(face_list)
                    else:
                        by_mat.setdefault(mat_name, []).extend(range(len(faces)))
            if by_mat:
                for mat_name, face_list in by_mat.items():
                    props = all_materials.get(mat_name, {})
                    sg = material_builder.get(mat_name, props)
                    if sg:
                        _assign_faces_to_sg(mesh_shape_long, face_list, sg)
                assigned = True

        if not assigned:
            default_name = desired + "_default"
            sg = material_builder.get(default_name, {},
                                      fallback_color=_color_for_name(default_name))
            if sg:
                _assign_faces_to_sg(mesh_shape_long, list(range(len(faces))), sg)

    _apply_uvs_to_mesh(mesh_long, faces, uv_layers, options.get("flip_v", True))

    return mesh_long


def _assign_faces_to_sg(mesh_name, face_list, sg):
    if not face_list or not sg:
        return
    if not cmds.objExists(sg):
        return
    try:
        cmds.select(mesh_name, r=True)
        cmds.sets(edit=True, forceElement=sg)
    except Exception:
        pass


# ===========================================================================
# Import High-level flow
# ===========================================================================

def import_combinexmesh(filepath, options):
    try:
        parsed = parse_combinexmesh_v2(filepath, enable_resync=True)
        nodes = parsed.get("nodes", [])
    except Exception as e:
        print("MudRunnerImporter: parse_combinexmesh failed: %r" % e)
        return 0, 0

    mesh_count = sum(1 for n in nodes if n.get("mesh"))
    print("MudRunnerImporter: %d mesh(es) parsed from structured data" % mesh_count)
    if mesh_count == 0:
        print("MudRunnerImporter: WARNING: 0 mesh found")
        return 0, len(nodes)

    all_materials, mesh_to_material = parse_xml_materials(parsed["xml"])
    options["_all_materials"] = all_materials
    options["_mesh_to_material"] = mesh_to_material
    overrides = all_materials

    base = os.path.splitext(os.path.basename(filepath))[0] or "mesh"

    cmds.undoInfo(stateWithoutFlush=False)
    try:
        worlds, self_to_idx = _compute_world_matrices(nodes)

        need_joint = _nodes_needing_joint(nodes, self_to_idx)
        skipped = len(nodes) - len(need_joint)
        if skipped:
            print("MudRunnerImporter: %d node(s) treated as pure mesh carriers"
                  % skipped)

        actual_joint_names, joint_long_names = _build_skeleton(
            nodes, worlds, need_joint, self_to_idx, scale=options.get("scale", 1.0))

        # 阶段 2：从 XML 读的 SocketPoint 创建 locator
        _build_socket_locators_from_xml(
            parsed.get("sockets", []),
            nodes, actual_joint_names, joint_long_names,
            scale=options.get("scale", 1.0))

        builder = options.get("material_builder")
        if builder is None:
            builder = MaterialBuilder(options.get("tex_dir", ""))
            options["material_builder"] = builder

        # 阶段 3：cdt 碰撞网格（挂到 owning bone 下）
        if options.get("import_collision", False):
            for cdt in parsed.get("cdts", []):
                owning_idx = cdt.get("owning_bone_index", -1)
                parent_long = None
                owning_world = None
                if 0 <= owning_idx < len(joint_long_names):
                    parent_long = joint_long_names[owning_idx]
                if 0 <= owning_idx < len(worlds):
                    owning_world = worlds[owning_idx]
                _build_cdt_mesh(cdt, builder, parent_long=parent_long,
                                owning_world=owning_world)

        imported = 0
        for i, n in enumerate(nodes):
            m = n["mesh"]
            if not m:
                continue
            is_collision = _is_collision_mesh(m, m["vdata"])
            if is_collision and not options.get("import_collision", False):
                continue
            try:
                result = _build_mesh_for_node(
                    n, i, nodes, worlds, self_to_idx,
                    actual_joint_names, joint_long_names,
                    need_joint, builder, overrides, options)
                if result:
                    imported += 1
            except Exception:
                traceback.print_exc()
                print("MudRunnerImporter: mesh %s failed" % n.get("name", "?"))

        print("MudRunnerImporter: %s -> %d mesh(es), %d joint(s), %d node(s)"
              % (base, imported, len(need_joint), len(nodes)))
        builder.report_missing_textures()
        return imported, len(nodes)
    finally:
        cmds.undoInfo(stateWithoutFlush=True)
        cmds.flushUndo()


# ===========================================================================
# UI
# ===========================================================================

_UI_WINDOW = "mudrunnerImporterWin"
_XML_WINDOW = "mudrunnerXmlViewerWin"
_OPT_TEX_DIR = "mudrunnerTexDir"
_OPT_LAST_MESH = "mudrunnerLastCombineXMesh"


def _load_tex_dir():
    try:
        if cmds.optionVar(exists=_OPT_TEX_DIR):
            return cmds.optionVar(q=_OPT_TEX_DIR) or ""
    except Exception:
        pass
    return ""


def _save_tex_dir(path):
    try:
        cmds.optionVar(sv=(_OPT_TEX_DIR, path or ""))
    except Exception:
        pass


def _load_last_mesh_path():
    try:
        if cmds.optionVar(exists=_OPT_LAST_MESH):
            return cmds.optionVar(q=_OPT_LAST_MESH) or ""
    except Exception:
        pass
    return ""


def _save_last_mesh_path(path):
    try:
        cmds.optionVar(sv=(_OPT_LAST_MESH, path or ""))
    except Exception:
        pass


def _on_tex_dir_changed(*args):
    try:
        v = cmds.textFieldButtonGrp("srTexDir", q=True, text=True) or ""
    except Exception:
        v = ""
    _save_tex_dir(v)


def _browse_tex_dir(*args):
    kwargs = dict(fileMode=3, dialogStyle=2, caption="Select Textures folder")
    cur = ""
    try:
        cur = cmds.textFieldButtonGrp("srTexDir", q=True, text=True) or ""
    except Exception:
        cur = ""
    if not cur:
        cur = _load_tex_dir()
    if cur and os.path.isdir(cur):
        kwargs["startingDirectory"] = cur

    result = cmds.fileDialog2(**kwargs)
    if result:
        cmds.textFieldButtonGrp("srTexDir", edit=True, text=result[0])
        _save_tex_dir(result[0])


def _get_tex_dir_for_import():
    tex_dir = ""
    if cmds.textFieldButtonGrp("srTexDir", exists=True):
        tex_dir = cmds.textFieldButtonGrp("srTexDir", q=True, text=True) or ""
    if not tex_dir:
        tex_dir = _load_tex_dir()
    return tex_dir


def _format_xml_for_display(xml, max_chars=4 * 1024 * 1024):
    if not xml:
        return "(empty)"
    pretty = xml.replace("><", ">\n<")
    if len(pretty) > max_chars:
        pretty = pretty[:max_chars] + "\n\n... (truncated)"
    return pretty


def _show_xml_window(title, xml_text, note=""):
    if cmds.window(_XML_WINDOW, exists=True):
        cmds.deleteUI(_XML_WINDOW)
    cmds.window(_XML_WINDOW, title=title, width=1000, height=800, sizeable=True)
    form = cmds.formLayout()
    if note:
        note_text = cmds.text(label=note, align="left", font="smallObliqueLabelFont")
        sf = cmds.scrollField(editable=False, wordWrap=False,
                              text=_format_xml_for_display(xml_text))
        cmds.formLayout(form, edit=True,
                        attachForm=[(note_text, 'top', 6),
                                    (note_text, 'left', 6),
                                    (note_text, 'right', 6),
                                    (sf, 'left', 6), (sf, 'right', 6),
                                    (sf, 'bottom', 6)],
                        attachControl=[(sf, 'top', 6, note_text)])
    else:
        sf = cmds.scrollField(editable=False, wordWrap=False,
                              text=_format_xml_for_display(xml_text))
        cmds.formLayout(form, edit=True,
                        attachForm=[(sf, 'top', 6), (sf, 'left', 6),
                                    (sf, 'right', 6), (sf, 'bottom', 6)])
    cmds.showWindow(_XML_WINDOW)


def _show_combinexmesh_xml_window(path, xml):
    note = ("XML header from: %s  (%d byte(s))"
            % (os.path.basename(path), len(xml)))
    _show_xml_window("MudRunner XML - " + os.path.basename(path), xml, note)


def _prompt_for_combinexmesh_path(caption="Select a CombineXMesh file to inspect"):
    kwargs = dict(fileMode=1, dialogStyle=2, caption=caption,
                  fileFilter="All files (*)")
    start = ""
    last = _load_last_mesh_path()
    if last and os.path.isfile(last):
        start = os.path.dirname(last)
    if not start:
        start = _load_tex_dir()
    if start and os.path.isdir(start):
        kwargs["startingDirectory"] = start
    files = cmds.fileDialog2(**kwargs)
    if not files:
        return None
    return files[0]


def _read_xml_header_only(filepath):
    with open(filepath, "rb") as fh:
        head = fh.read(4)
        if len(head) < 4:
            return ""
        xml_len = struct.unpack("<i", head)[0]
        if not (2 < xml_len < 10 * 1024 * 1024):
            return ""
        fh.seek(4)
        xml_data = fh.read(xml_len - 2)
        return xml_data.decode("cp1251", errors="replace")


def _view_xml_from_combinexmesh(*args):
    path = _load_last_mesh_path()
    if path and os.path.isfile(path):
        try:
            xml_text = _read_xml_header_only(path)
            if not xml_text:
                raise ValueError("无法读取 XML 头部")
        except Exception:
            _save_last_mesh_path("")
            path = None
        else:
            _show_combinexmesh_xml_window(path, xml_text)
            return
    elif path:
        _save_last_mesh_path("")

    path = _prompt_for_combinexmesh_path()
    if not path:
        return
    _save_last_mesh_path(path)
    try:
        xml_text = _read_xml_header_only(path)
    except Exception:
        return
    _show_combinexmesh_xml_window(path, xml_text)


def _show_material_dialog():
    files = cmds.fileDialog2(
        fileMode=4, dialogStyle=2,
        caption="Select MudRunner material XML file(s)",
        fileFilter="XML files (*.xml);;All files (*)")
    if not files:
        return
    tex_dir = _get_tex_dir_for_import()
    builder = MaterialBuilder(tex_dir)
    count = 0
    for path in files:
        try:
            with open(path, "r", encoding="cp1251", errors="replace") as fh:
                xml = fh.read()
        except OSError:
            continue
        materials, _ = parse_xml_materials(xml)
        for name, props in materials.items():
            builder.get(name, props)
            count += 1
    builder.report_missing_textures()
    cmds.inViewMessage(
        amg="MudRunner: built/updated <hl>%d</hl> material(s)." % count,
        pos="midCenter", fade=True)


def _do_import_files(*args):
    files = cmds.fileDialog2(
        fileMode=4, dialogStyle=2,
        caption="Select CombineXMesh file(s)",
        fileFilter="All files (*)")
    if not files:
        return

    _save_last_mesh_path(files[0])
    _MATERIAL_CACHE.clear()

    tex_dir = _get_tex_dir_for_import()
    options = {
        "import_collision": cmds.checkBox("srImportCollision", q=True, v=True),
        "import_normals":   cmds.checkBox("srImportNormals", q=True, v=True),
        "flip_v":           cmds.checkBox("srFlipV", q=True, v=True),
        "debug_force_worldspace": cmds.checkBox("srDebugForceWorldSpace", q=True, v=True), # <-- 新增
        "matrix_mode":      "auto",
        "scale":            1.0,
        "tex_dir":          tex_dir,
        "material_builder": MaterialBuilder(tex_dir),
    }
    total = 0
    failed = []
    for path in files:
        try:
            count, _ = import_combinexmesh(path, options)
            total += count
        except Exception as e:
            failed.append("%s: %r" % (os.path.basename(path), e))
    if failed:
        cmds.warning("MudRunner: failed to import: " + "; ".join(failed))
    if total:
        cmds.inViewMessage(
            amg="MudRunner: imported <hl>%d</hl> mesh(es)." % total,
            pos="midCenter", fade=True)


def show_ui():
    if cmds.window(_UI_WINDOW, exists=True):
        cmds.deleteUI(_UI_WINDOW)
    cmds.window(_UI_WINDOW, title="MudRunner Model Importer", width=460, sizeable=True)
    cmds.columnLayout(adjustableColumn=True, rowSpacing=8, columnAttach=("both", 10))
    cmds.separator(height=6, style="none")
    cmds.text(label="MudRunner CombineXMesh Importer", font="boldLabelFont", align="left")
    cmds.text(label="Import .[meshes] files as rigs + materials.",
              align="left", font="smallObliqueLabelFont")
    cmds.separator(height=6, style="in")
    cmds.textFieldButtonGrp(
        "srTexDir", label="Textures folder:",
        text=_load_tex_dir(),
        buttonLabel="Browse",
        buttonCommand=_browse_tex_dir,
        changeCommand=_on_tex_dir_changed,
        adjustableColumn=2, columnWidth3=(100, 280, 70))
    cmds.checkBox("srImportCollision",
                  label="Import collision meshes (bright orange Phong)",
                  value=False)
    cmds.checkBox("srImportNormals",
                  label="Import custom per-vertex normals", value=True)
    cmds.checkBox("srFlipV", label="Flip V (UV convention)", value=True)
    # 【新增 Debug 选项】
    cmds.checkBox("srDebugForceWorldSpace",
                  label="[Debug] Force World Space for Skinned Meshes",
                  value=False)
    cmds.separator(height=8, style="in")
    cmds.button(label="Import CombineXMesh File(s)...", height=32,
                command=_do_import_files)
    cmds.button(label="Import / Refresh Material XML...", height=28,
                command=lambda *a: _show_material_dialog())
    cmds.separator(height=6, style="in")
    cmds.button(label="View XML (CombineXMesh header)...", height=26,
                command=_view_xml_from_combinexmesh)
    cmds.separator(height=6, style="none")
    cmds.showWindow(_UI_WINDOW)


# ===========================================================================
# Maya plugin entry points
# ===========================================================================

_MENU_NAME = "mudrunnerMenu"


def _menu_cb_import(*args):
    try:
        show_ui()
    except Exception:
        traceback.print_exc()


def _menu_cb_materials(*args):
    try:
        _show_material_dialog()
    except Exception:
        traceback.print_exc()


def _menu_cb_view_combinexmesh_xml(*args):
    try:
        _view_xml_from_combinexmesh()
    except Exception:
        traceback.print_exc()


def _install_menu():
    if cmds.menu(_MENU_NAME, exists=True):
        cmds.deleteUI(_MENU_NAME)
    try:
        gmain = mel.eval("$temp1 = $gMainWindow")
    except Exception:
        gmain = "MayaWindow"
    cmds.menu(_MENU_NAME, label="MudRunner", parent=gmain, tearOff=True)
    cmds.menuItem(label="Import CombineXMesh...", command=_menu_cb_import)
    cmds.menuItem(label="Import / Refresh Material XML...", command=_menu_cb_materials)
    cmds.menuItem(divider=True)
    cmds.menuItem(label="View XML (CombineXMesh header)...",
                  command=_menu_cb_view_combinexmesh_xml)


def _remove_menu():
    if cmds.menu(_MENU_NAME, exists=True):
        try:
            cmds.deleteUI(_MENU_NAME)
        except Exception:
            pass


def initializePlugin(mobject):
    _install_menu()
    cmds.mudrunnerImport = show_ui
    cmds.mudrunnerImportMaterials = _show_material_dialog
    cmds.mudrunnerViewXmlFromMesh = _view_xml_from_combinexmesh
    print("[mudrunner_importer] Plugin loaded.")


def uninitializePlugin(mobject):
    _remove_menu()
    for name in ("mudrunnerImport", "mudrunnerImportMaterials",
                 "mudrunnerViewXmlFromMesh"):
        if hasattr(cmds, name):
            try:
                delattr(cmds, name)
            except AttributeError:
                pass
    print("[mudrunner_importer] Plugin unloaded.")


if __name__ == "__main__":
    show_ui()