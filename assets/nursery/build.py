"""Build the photo-textured nursery in Blender. Coordinates in metres, Y up in the GLB."""

import math
import random
from bisect import bisect_right
from math import cos, exp, pi, sin, sqrt
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

D = Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
OUT = D / "generated"
OUT.mkdir(exist_ok=True)
# Use packed PNGs from the supplied Blender project when no separate plates are present.
if not all((D / name).is_file() for name in ("portrait.png", "clothes.png", "space.png")):
    with bpy.data.libraries.load(str(D / "CHARITH.blend"), link=False) as (src, dst):
        dst.images = [name for name in src.images if name in ("portrait.png", "clothes.png", "space.png")]


def blender(p):
    x, y, z = p
    return x, -z, y


def group(name, target=None, pos=(0, 0, 0)):
    a = bpy.data.objects.new(name, None)
    scene.collection.objects.link(a)
    a.parent = target
    a.location = blender(pos)
    a.empty_display_size = 0.016
    return a


def clamp(x, l=0, h=1):
    return min(h, max(l, x))


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def mix(x, y, t):
    return x + (y - x) * t


def interp(points, x):
    """Non-overshooting longitudinal cubic profile."""
    keys = [row[0] for row in points]
    i = max(0, min(len(keys) - 2, bisect_right(keys, x) - 1))
    a, b, c, d = [points[max(0, min(len(keys) - 1, k))] for k in (i - 1, i, i + 1, i + 2)]
    dt = c[0] - b[0]
    u = clamp((x - b[0]) / dt)

    def val(a0, b0, c0, d0):
        m = (c0 - a0) * dt / (c[0] - a[0])
        n = (d0 - b0) * dt / (d[0] - b[0])
        if (a0 - b0) * (c0 - b0) >= 0:
            m = 0
        if (b0 - c0) * (d0 - c0) >= 0:
            n = 0
        return mix(b0, c0, smooth(u)) + u * (1 - u) * ((1 - u) * m - u * n)

    return [val(a[k], b[k], c[k], d[k]) for k in range(1, len(b))]


def rgb(v):
    return tuple(((int(v[i : i + 2], 16) / 255 + 0.055) / 1.055) ** 2.4 for i in (0, 2, 4)) + (1,)


def material(name, col=None, image=None, rough=0.77):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.get("Principled BSDF")
    bs.inputs["Roughness"].default_value = rough
    if image:
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.get(image + ".png") or bpy.data.images.load(
            str(D / (image + ".png")), check_existing=True
        )
        tex.location = (-530, 240)
        tex.extension = "EXTEND"
        tree.links.new(tex.outputs["Color"], bs.inputs["Base Color"])
    else:
        mat.diffuse_color = rgb(col)
        bs.inputs["Base Color"].default_value = mat.diffuse_color
    return mat


def mesh(name, parent, verts, faces, mat, uv=None, pos=(0, 0, 0)):
    data = bpy.data.meshes.new(name)
    data.from_pydata([blender(a) for a in verts], [], faces)
    data.update()
    if uv:
        layer = data.uv_layers.new(name="Surface")
        layer.data.foreach_set(
            "uv", [q for l in data.loops for q in (uv[l.vertex_index][0], 1 - uv[l.vertex_index][1])]
        )
    for f in data.polygons:
        f.use_smooth = True
    o = bpy.data.objects.new(name, data)
    scene.collection.objects.link(o)
    o.data.materials.append(mat)
    o.parent = parent
    o.location = blender(pos)
    return o


def grid(n, m, reverse=False, skip=None):
    fs = []
    for j in range(m - 1):
        for i in range(n - 1):
            if skip and skip(i, j):
                continue
            k = j * n + i
            face = (k, k + n, k + n + 1, k + 1)
            fs.append(face[::-1] if reverse else face)
    return fs


def ball(name, parent, pos, scale, mat, uvfn=None, seg=32, rows=20):
    vs = []
    uv = []
    for j in range(rows + 1):
        phi = pi * (0.5 - j / rows)
        for i in range(seg + 1):
            a = pi * (2 * i / seg - 1)
            x, y, z = sin(a) * cos(phi), sin(phi), cos(a) * cos(phi)
            vs.append(tuple(w * s for w, s in zip((x, y, z), scale)))
            if uvfn:
                uv.append(uvfn(x, y, z))
    return mesh(name, parent, vs, grid(seg + 1, rows + 1), mat, uv, pos)


def tube(name, parent, chains, mat, sides=5):
    vs = []
    fs = []
    for points, rs in chains:
        pts = [Vector(p) for p in points]
        v = Vector((0, 0, 1))
        for j, (p, r) in enumerate(zip(pts, rs)):
            d = (pts[min(j + 1, len(pts) - 1)] - pts[max(j - 1, 0)]).normalized()
            if abs(v.dot(d)) > 0.98:
                v = Vector((0, 1, 0))
            w = v.cross(d).normalized()
            v = d.cross(w).normalized()
            k = len(vs)
            for i in range(sides):
                a = 2 * pi * i / sides
                vs.append(tuple(p + r * (cos(a) * w + sin(a) * v)))
                if j:
                    h = (i + 1) % sides
                    fs.append((k - sides + i, k - sides + h, k + h, k + i))
    return mesh(name, parent, vs, fs, mat)


def shape(o, name, delta):
    if not o.data.shape_keys:
        o.shape_key_add(name="Basis")
    sk = o.shape_key_add(name=name)
    for p, d in zip(sk.data, delta):
        p.co += Vector(blender(d))
    return sk


portrait = material("Skin • portrait UV", image="portrait")
fabric = material("Cotton and corduroy", image="clothes", rough=0.91)
walls = material("Nursery • daylight", image="space", rough=0.95)
hair = material("Hair • umber", "241511")
curl = material("Hair • sunlit", "462720")
interior = material("Inner mouth", "4c1920")
white = material("Eyes • sclera", "ad9390", rough=0.75)
irismat = material("Eyes • camera reflection", image="portrait", rough=0.35)
root = group("Charith")
head = group("Head", root, (0, 0.387, 0.054))
head.scale = (1.123, 1.101, 1.123)
S = 0.000184


def uv(u, v):
    return u / 1254, v / 1254


def local(u, v, d):
    return ((u - 641) * S, (527 - v) * S, d * S)


# Cross-sections from the crown to the submental crease, with depth for the entire cranium.
outline = [
    (19, 491, 747, 46, 0),
    (37, 426, 799, 141, -3),
    (72, 361, 843, 218, -12),
    (119, 315, 886, 274, -15),
    (178, 288, 946, 344, -18),
    (226, 264, 987, 388, -22),
    (287, 254, 1014, 424, -22),
    (344, 235, 1015, 451, -24),
    (423, 220, 1027, 466, -23),
    (473, 219, 1028, 459, -18),
    (529, 230, 1013, 449, -16),
    (577, 255, 991, 428, -5),
    (640, 303, 972, 391, 9),
    (691, 319, 965, 365, 33),
    (763, 343, 944, 342, 44),
    (832, 361, 926, 312, 58),
    (893, 383, 893, 273, 78),
    (943, 426, 854, 234, 97),
    (994, 501, 793, 161, 126),
    (1022, 565, 727, 106, 157),
    (1033, 619, 674, 61, 175),
    (1035, 637, 661, 12, 191),
]


def blob(u, v, x, y, w, h):
    return exp(-(((u - x) / w) ** 2) - ((v - y) / h) ** 2)


# Eyelid and lip boundaries. Each is a real aperture in the facial mesh.
eyes = [
    [
        (435, 598, 599),
        (453, 581, 604),
        (478, 563, 613),
        (506, 559, 614),
        (532, 562, 609),
        (552, 574, 603),
        (566, 592, 593),
    ],
    [
        (725, 584, 585),
        (741, 560, 595),
        (763, 547, 599),
        (787, 544, 598),
        (812, 551, 593),
        (833, 563, 583),
        (847, 576, 577),
    ],
]
lips = [
    (588, 838, 839),
    (611, 822, 841),
    (632, 814, 841),
    (656, 816, 841),
    (687, 811, 839),
    (710, 820, 837),
    (732, 830, 831),
]


def details(u, v):
    def B(x, y, w, h):
        return blob(u, v, x, y, w, h)

    cheek = 42 * (B(430, 718, 139, 133) + B(866, 702, 140, 130))
    orbit = -30 * (B(504, 584, 90, 70) + B(786, 571, 88, 70))
    brow = 10 * (B(489, 487, 110, 49) + B(785, 478, 110, 49))
    bridge = 42 * B(652, 634, 52, 111) + 61 * B(653, 686, 49, 42)
    alae = 29 * (B(599, 708, 27, 23) + B(702, 699, 27, 23))
    nostril = -20 * (B(611, 716, 12, 7) + B(695, 709, 12, 7))
    chin = 45 * B(661, 948, 124, 96)
    muzzle = 24 * B(653, 827, 136, 110) + 13 * B(652, 849, 79, 28) + 12 * B(656, 809, 71, 20)
    return cheek + orbit + brow + bridge + alae + nostril + chin + muzzle


# Local eye centres are placed just below the soft tissue. Match the surface to the globe.
globe = [(504, 587, 278, 103), (784, 572, 279, 103)]


def surface(u, v, pr=None):
    left, right, depth, base = pr or interp(outline, v)
    n = clamp(2 * (u - left) / (right - left) - 1, -1, 1)
    power = 1.99 + 0.59 * smooth((v - 300) / 215)
    d = base + depth * max(0, 1 - abs(n) ** power) ** 0.5 + details(u, v)
    if v < 457:
        d += smooth((457 - v) / 153) * (
            9 * sin(u / 28 + v / 43) + 6 * sin(u / 16 - v / 56) + 4 * cos(v / 19)
        )
    for ex, ey, ez, r in globe:
        q = (u - ex) ** 2 + (v - ey) ** 2
        w = smooth((1 - q / (r * r)) / 0.56)
        if w:
            g = ez + sqrt(max(0, r * r - q))
            d = mix(d, g + 3.4, w)
    return d


def make_face():
    verts = []
    uvs = []
    ranges = []
    # Fixed angular columns on the cheeks make the silhouette round in profile.
    cols = 175
    segs = [(0, 18), (1, 21), (2, 22), (3, 17), (4, 21), (5, 19)]
    samples = [(k, i / n) for k, n in segs for i in range(n + int(k in (2, 4)))] + [(5, 1)]
    for j, (k, t) in enumerate(samples):
        for i in range(cols):
            angle = (i / (cols - 1) - 0.5) * pi
            frac = 0.5 + 0.5 * sin(angle)

            def U(y, frac=frac):
                l, r, _, _ = interp(outline, y)
                return mix(l, r, frac)

            # Force the two seams through the measured contours. Interpolate to regular rings.
            a, b = interp(eyes[0] if i < cols / 2 else eyes[1], U(580))
            for rep in range(2):
                a = interp(eyes[0] if i < cols / 2 else eyes[1], U(a))[0]
                b = interp(eyes[0] if i < cols / 2 else eyes[1], U(b))[1]
            c, d = interp(lips, U(831))
            for rep in range(2):
                c = interp(lips, U(c))[0]
                d = interp(lips, U(d))[1]
            seq = [19, 289, 457, a, b, 741, c, d, 934, 1035]
            if k == 0:
                v = mix(seq[0], seq[1], t)
            if k == 1:
                v = mix(seq[1], seq[2], t)
            if k == 2:
                v = mix(seq[2], seq[3], t)
            if k == 3:
                v = mix(seq[4], seq[5], t)
            if k == 4:
                v = mix(seq[5], seq[6], t)
            if k == 5:
                v = (
                    mix(seq[7], seq[8], t * 1.9)
                    if t < 1 / 1.9
                    else mix(seq[8], seq[9], (t * 1.9 - 1) / 0.9)
                )
            if k == 2 and t == 1:
                v = a
            if k == 4 and t == 1:
                v = c
            u = U(v)
            z = surface(u, v)
            verts.append(local(u, v, z))
            uvs.append(uv(u, v))
            ranges.append((u, v, a, b, c, d, k))
    return verts, uvs, ranges, samples, cols


vs, uvs, info, rows, n = make_face()


def skip(i, j):
    k, t = rows[j]
    if t != 1 or k not in (2, 4):
        return False
    x = (info[j * n + i][0] + info[j * n + i + 1][0]) * 0.5
    return any(line[0][0] < x < line[-1][0] for line in (eyes if k == 2 else [lips]))


face = mesh("Face", head, vs, grid(n, len(rows), skip=skip), portrait, uvs)
blink = []
openjaw = []
rounded = []
alert = []
for (x, y, a, b, c, d, k), p in zip(info, vs):
    cx = 504 if x < 642 else 784
    weight = exp(-(((x - cx) / 88) ** 4))
    dy = (b - a) * (0.84 if k <= 2 else -0.16) * exp(-(((y - (a if k <= 2 else b)) / 59) ** 2))
    newz = surface(x, y + dy) if abs(dy) > 0.01 else p[2] / S
    blink.append((0, -dy * S, min(20, max(-18, newz - p[2] / S)) * S))
    mouthweight = exp(-(((x - 660) / 99) ** 2))
    # Upper and lower vermilion roll apart. The lower jaw follows the lower lip.
    dy = (-8 * exp(-(((y - c) / 22) ** 2)) if k <= 4 else 37 * exp(-(((y - d) / 125) ** 2))) * mouthweight
    openjaw.append((0, -dy * S, -dy * S * 0.41))
    rweight = blob(x, y, 659, 833, 104, 72)
    rounded.append((-0.37 * (x - 659) * S * rweight, 0, 16 * S * rweight))
    alert.append(
        (0, (14 * exp(-(((y - 484) / 50) ** 2)) + 5 * exp(-(((y - a) / 18) ** 2))) * weight * S, 0)
    )
for key, deltas in [("Blink", blink), ("Babble", openjaw), ("Round", rounded), ("Binding", alert)]:
    shape(face, key, deltas)
# Complete the far side of the skull with continuous curved cross sections.
back = []
bu = []
m = 53
for j, (k, t) in enumerate(rows):
    l = vs[j * n]
    r = vs[j * n + n - 1]
    for i in range(m):
        a = pi * i / (m - 1)
        f = (1 - cos(a)) * 0.5
        u, v, *_ = info[j * n if i < m // 2 else j * n + n - 1]
        x = mix(l[0], r[0], f)
        y = mix(l[1], r[1], f)
        z = mix(l[2], r[2], f) - (r[0] - l[0]) * 0.567 * sin(a)
        back.append((x, y, z))
        if v < 546 + 320 * sin(a):
            bu.append(uv(640 + 299 * cos(a), 124 + 68 * sin(v / 98 + 3 * a)))
        else:
            bu.append(uv(mix(560, 717, f), 874 + min(95, (v - 681) * 0.2)))
rear = mesh("Skull", head, back, grid(m, len(rows), True), portrait, bu)
for side, label in [(-1, "L"), (1, "R")]:
    # Lobes, shell and helix have local ear colour taken from the matching side.
    ex = 284 if side < 0 else 991
    ey = 716 if side < 0 else 694
    pos = local(ex + side * 7, ey, -9)
    ball(
        "Ear_" + label,
        head,
        pos,
        (0.0111, 0.0229, 0.0083),
        portrait,
        lambda x, y, z, ex=ex, ey=ey: uv(ex + x * 46, ey - 94 * y + 12 * x),
    )
    ball(
        "Lobe_" + label,
        head,
        local(ex + side * 3, ey + 85, 3),
        (0.0069, 0.0068, 0.0067),
        portrait,
        lambda x, y, z, ex=ex, ey=ey: uv(ex + x * 23, ey + 74 - 26 * y),
    )
    ex, ey, ez, r = globe[0 if side < 0 else 1]
    pivot = group("Eye_" + label, head, local(ex, ey, ez))
    ball("Globe_" + label, pivot, (0, 0, 0), (r * S,) * 3, white, seg=44, rows=28)
    irisv = []
    irisu = []
    ringcount = 8
    for j in range(ringcount + 1):
        rr = 39.2 * j / ringcount + 0.0001
        for i in range(57):
            theta = pi * i / 28
            x = rr * cos(theta)
            y = rr * sin(theta)
            z = sqrt(r * r - rr * rr) + 1
            irisv.append((x * S, y * S, z * S))
            irisu.append(
                uv((507 if side < 0 else 778) + x * 0.908, (587 if side < 0 else 572) - y * 0.70)
            )
    mesh("Iris_" + label, pivot, irisv, grid(57, ringcount + 1), irismat, irisu)
# The cavity sits within the lips and extends vertically as the jaw opens.
ball("OralCavity", head, local(657, 841, 317), (0.0186, 0.010, 0.005), interior, seg=36)
# Loose flyaways follow the shape of the locks, including the crown and temples.
rng = random.Random(32)
wisps = [[], []]
for i in range(147):
    side = rng.choice([-1, 1])
    v0 = rng.uniform(51, 561)
    pts = []
    rs = []
    amp = rng.uniform(10, 46)
    length = rng.uniform(38, 126)
    k = rng.uniform(0, pi * 2)
    for j in range(14):
        a = j / 13
        v = v0 + a * length - 11 * cos(a * pi * 1.5)
        l, r, d, z = interp(outline, v)
        x = (l if side < 0 else r) + side * (sin(pi * a) * amp + 5 * sin(k + 7 * a) - 8)
        pts.append(local(x, v, z + 18 + 74 * cos(pi * a + k)))
        rs.append((0.000031 + 0.000026 * sin(pi * a)) * (1 - a * 0.84))
    wisps[i % 2].append((pts, rs))
for i in range(105):
    x0 = rng.uniform(380, 734)
    pts = []
    rs = []
    for j in range(12):
        a = j / 11
        y = 68 + ((x0 - 556) / 36) ** 2 - 60 * sin(pi * a) + rng.uniform(-1, 1) + 16 * sin(4 * a + i)
        pts.append(local(x0 + 116 * a, y, 31 + 56 * cos(i) + a * 88))
        rs.append(0.000062 * (1 - 0.90 * a))
    wisps[i % 2].append((pts, rs))
for i, chains in enumerate(wisps):
    tube("Curls" + str(i), head, chains, [hair, curl][i], 3)
# Torso with continuous circumference and a knit collar.
body = group("Body", root)
bodyprofile = [
    (0, 485, 764, 0.300, 0.042, 0.012),
    (45, 380, 876, 0.291, 0.053, 0.017),
    (118, 344, 899, 0.272, 0.072, 0.022),
    (211, 365, 882, 0.244, 0.076, 0.024),
    (336, 376, 868, 0.210, 0.081, 0.022),
    (441, 354, 883, 0.177, 0.090, 0.021),
    (520, 335, 904, 0.150, 0.093, 0.026),
    (551, 320, 909, 0.142, 0.091, 0.031),
    (572, 317, 916, 0.136, 0.095, 0.034),
    (640, 303, 920, 0.112, 0.095, 0.037),
    (751, 355, 883, 0.075, 0.102, 0.041),
    (830, 404, 852, 0.046, 0.099, 0.044),
    (910, 500, 754, 0.017, 0.068, 0.049),
    (919, 562, 688, 0.010, 0.030, 0.047),
]


def torso_point(y, a):
    l, r, h, d, z = interp(bodyprofile, y)
    x = sin(a) * 0.000322 * (r - l) / 2
    f = cos(a)
    zz = z + d * (abs(f) ** 0.80) * (1 if f > 0 else -1)
    xx = (r + l) / 2 + sin(a) * (r - l) / 2
    if f > 0:
        zz += 0.003 * (blob(xx, y, 453, 240, 36, 29) + blob(xx, y, 813, 240, 36, 29))
        zz += 0.0025 * exp(-(((y - 536) / 115) ** 2)) * sin(y * 0.096 + 0.4 * sin(16 * a)) * f
        zz += 0.0021 * exp(-(((y - 128) / 22) ** 2)) * f
    ytex = y
    if f < 0:
        xx = 590 + sin(a) * 56
        ytex = (163 if y < 209 else 475) + 20 * sin(a)
    return (x, h, zz), uv(xx, ytex)


vs = []
tu = []
for j in range(102):
    for i in range(145):
        p, t = torso_point(919 * j / 101, 2 * pi * i / 144 - pi)
        vs.append(p)
        tu.append(t)
mesh("Romper", body, vs, grid(145, 102), fabric, tu)
ball(
    "Neck",
    body,
    (0, 0.298, 0.009),
    (0.048, 0.043, 0.046),
    fabric,
    lambda x, y, z: uv(628 + x * 109, 73 - 38 * y),
    seg=44,
)


# A continuous softly tapered limb or garment, with centre line and two elliptical radii.
def sweep(name, par, profile, texture, texcoords, steps=40, cols=44):
    verts = []
    tex = []
    p1 = profile[-1][0]
    for i in range(steps + 1):
        t = i / steps * p1
        x, y, z, w, d = interp(profile, t)
        prev = interp(profile, max(0, t - 0.015 * p1))
        nxt = interp(profile, min(p1, t + 0.015 * p1))
        axis = Vector([nxt[l] - prev[l] for l in range(3)]).normalized()
        right = Vector((0, 0, 1)).cross(axis).normalized()
        if right.x < 0:
            right = -right
        front = axis.cross(right).normalized()
        if front.z < 0:
            front = -front
        for j in range(cols + 1):
            a = (2 * j / cols - 1) * pi
            p = Vector((x, y, z)) + right * (sin(a) * w) + front * (cos(a) * d)
            verts.append(p)
            tex.append(texcoords(t, sin(a), cos(a), p))
    return mesh(name, par, verts, grid(cols + 1, steps + 1), texture, tex)


for s, lr in [(-1, "L"), (1, "R")]:
    # Folded knees, elasticated shorts and socks.
    # Plump bent thighs in the legs of the romper and a rolled hem.
    def leguv(x, y, z, s=s):
        return uv((369 if s < 0 else 879) + 101 * x, 609 - 73 * y + s * x * 25)

    ball("Shorts_" + lr, body, (0.082 * s, 0.080, 0.078), (0.071, 0.057, 0.061), fabric, leguv)

    def hemt(x, y, z, s=s):
        return uv((350 if s < 0 else 893) + 80 * x, 620 - 22 * y + 21 * s * x)

    cuff = ball("Hem_" + lr, body, (0.099 * s, 0.080, 0.100), (0.060, 0.054, 0.042), fabric, hemt)
    cuff.rotation_euler.y = s * 0.33
    # Map the knee, shin and foot surfaces to their region of the garment plate.
    knee = [
        (0, 0.116 * s, 0.102, 0.113, 0.014, 0.014),
        (0.14, 0.127 * s, 0.092, 0.123, 0.033, 0.037),
        (0.29, 0.128 * s, 0.074, 0.134, 0.043, 0.046),
        (0.49, 0.107 * s, 0.051, 0.149, 0.045, 0.049),
        (0.71, 0.081 * s, 0.041, 0.165, 0.040, 0.043),
        (0.88, 0.06 * s, 0.037, 0.178, 0.034, 0.038),
        (1, 0.044 * s, 0.035, 0.189, 0.030, 0.03),
    ]

    def kneeTex(t, x, z, p, s=s):
        return uv((316 if s < 0 else 926) - s * t * 108 + x * 92, 734 + 206 * t + 34 * s * x)

    sweep("Leg_" + lr, body, knee, fabric, kneeTex, 44)

    def sockuv(x, y, z, s=s):
        return uv((520 if s < 0 else 734) + x * 84, 1084 - 84 * y + 20 * s * x)

    def cuffuv(x, y, z, s=s):
        return uv((509 if s < 0 else 739) + x * 89, 989 - 39 * y + 26 * s * x)

    boot = ball(
        "Bootie_" + lr, body, (0.038 * s, 0.036, 0.206), (0.035, 0.035, 0.052), fabric, sockuv, seg=48
    )
    boot.rotation_euler.z = s * 0.10
    boot.rotation_euler.x = 0.08
    band = ball(
        "SoftCuff_" + lr, body, (0.047 * s, 0.041, 0.184), (0.037, 0.039, 0.028), fabric, cuffuv, seg=44
    )
    band.rotation_euler.z = -s * 0.62
    band.rotation_euler.y = s * 0.44
nail = material("Fingernails", "e3a080", rough=0.48)
for s, lr in [(-1, "L"), (1, "R")]:
    upper = group("Upper_" + lr, root, (s * 0.076, 0.262, 0.017))
    fore = group("Lower_" + lr, root, (s * 0.145, 0.152, 0.041))
    hand = group("Palm_" + lr, root, (s * 0.168, 0.044, 0.114))
    # Local bone axes run from the shoulder towards -Y. The browser solves the two-link pose.
    upperarm = [
        (0, 0, 0.011, 0, 0.017, 0.016),
        (0.4, 0, -0.045, 0, 0.032, 0.034),
        (0.72, 0, -0.085, 0, 0.034, 0.034),
        (0.89, 0, -0.106, 0, 0.030, 0.031),
        (1, 0, -0.128, 0, 0.006, 0.005),
    ]
    sweep(
        "Biceps_" + lr,
        upper,
        upperarm,
        fabric,
        lambda t, x, z, p, s=s: uv(
            (240 if s < 0 else 1001) + x * 71 + s * 48 * t, 383 + 83 * t - s * x * 25
        ),
        19,
    )
    sleeve = [
        (0, 0, 0.027, 0, 0.002, 0.003),
        (0.12, 0, 0.025, 0, 0.024, 0.025),
        (0.31, 0, 0.010, 0, 0.037, 0.038),
        (0.69, 0, -0.025, 0, 0.038, 0.041),
        (0.90, 0, -0.052, 0, 0.039, 0.040),
        (0.957, 0, -0.055, 0, 0.039, 0.041),
        (1, 0, -0.057, 0, 0.035, 0.036),
    ]

    def sleevemap(t, x, z, p, s=s):
        u = (362 if s < 0 else 894) + s * 97 * t + x * 71
        return uv(u, 100 + t * 195 - s * x * 29)

    sweep("Knit_" + lr, upper, sleeve, fabric, sleevemap, 26)
    low = [
        (0, 0, 0.025, 0, 0.006, 0.005),
        (0.11, 0, 0.015, 0, 0.025, 0.024),
        (0.225, 0, 0, 0, 0.031, 0.033),
        (0.43, 0, -0.033, 0, 0.032, 0.032),
        (0.74, 0, -0.079, 0, 0.028, 0.028),
        (0.91, 0, -0.104, 0, 0.022, 0.022),
        (1, 0, -0.119, 0, 0.019, 0.017),
    ]
    sweep(
        "Forearm_" + lr,
        fore,
        low,
        fabric,
        lambda t, x, z, p, s=s: uv(
            (205 if s < 0 else 1029) + s * 75 * t + x * 56, 434 + 232 * t - s * x * 20
        ),
        32,
    )

    def skinUv(x, y, z, s=s):
        return uv((100 if s < 0 else 1136) + x * 47, 751 - 47 * y)

    ball("Wrist_" + lr, fore, (0, -0.111, 0), (0.021, 0.020, 0.020), fabric, skinUv)
    ball("Hand_" + lr, hand, (0, -0.014, 0), (0.026, 0.029, 0.018), fabric, skinUv)
    for j in range(4):
        lng = [0.026, 0.029, 0.026, 0.021][j]
        pivot = group(f"D{j}_{lr}", hand, (s * (j - 1.5) * 0.0109, -0.029, 0))
        ball(
            f"Finger{j}_{lr}",
            pivot,
            (0, -lng * 0.37, 0),
            (0.0066, lng * 0.69, 0.0076),
            fabric,
            skinUv,
            seg=16,
            rows=12,
        )
        ball(
            f"Nail{j}_{lr}",
            pivot,
            (0, -lng * 0.731, 0.006),
            (0.0037, 0.0045, 0.0009),
            nail,
            seg=12,
            rows=8,
        )
    thumb = group("Thumb_" + lr, hand, (-s * 0.019, -0.009, 0.003))
    thumb.rotation_euler.y = s * 0.83
    ball(
        "Thumb tip_" + lr, thumb, (0, -0.01, 0), (0.0098, 0.020, 0.0105), fabric, skinUv, seg=20, rows=14
    )
    ball("Thumbnail_" + lr, thumb, (0, -0.020, 0.0086), (0.0045, 0.0043, 0.0013), nail, seg=14, rows=10)
# The nursery has a camera-matched texture over a separate floor, quilt, walls and furnishings.
room = group("Nursery")
F = 2350
CAM = (0, 0.205, 1.34)
theta = math.atan2(0.221 - 0.205, 1.34 - 0.075)
ct = cos(theta)
st = sin(theta)


def ray(u, v):
    sy = (512 - v) / F
    return Vector(((u - 768) / F, st + sy * ct, -ct + sy * st))


def worldpt(u, v, depth):
    return Vector(CAM) + ray(u, v) * depth


def edge_y(u):
    return interp(
        [(-320, 705), (0, 647), (296, 609), (510, 589), (1024, 613), (1536, 650), (1900, 686)], u
    )[0]


def ground(u, v, h=0):
    return worldpt(u, v, (h - CAM[1]) / ray(u, v).y)


def lift(u, v):
    # Real depth at the sill, shelf and mobile. In geometric shadow and parallax these
    # planes move independently of the play surface.
    def square(x1, x2, y1, y2, w):
        return smooth((u - x1) / w) * smooth((x2 - u) / w) * smooth((v - y1) / w) * smooth((y2 - v) / w)

    w = clamp((edge_y(u) - v) / 26)
    dz = 0.40 * square(1201, 1750, 260, 662, 18) + 0.14 * square(1284, 1668, 53, 266, 21)
    dz += 0.36 * square(270, 501, -330, 609, 15) * (0.88 + 0.12 * cos(u / 15))
    dz += 0.40 * square(-164, 289, 216, 401, 53)
    dz += 0.027 * square(474, 1205, 280, 323, 14)
    for xx, yy, rad in [(973, 98, 52), (1058, 154, 43), (807, 108, 46), (1140, 54, 52)]:
        dz += 0.48 * smooth((rad - math.hypot(u - xx, v - yy)) / 18)
    return w * dz


def extend(q):
    # Ease the very edge of the plate into view at wider screen aspect ratios.
    t = (q - 0.5) * 0.883
    return (
        0.5 + math.copysign(0.342 + 0.157 * math.tanh((abs(t) - 0.342) / 0.157), t)
        if abs(t) > 0.342
        else 0.5 + t
    )


vwall = []
twall = []
nx = 191
ny = 99
for j in range(ny):
    for k in range(nx):
        u = mix(-264, 1800, k / (nx - 1))
        b = edge_y(u)
        v = mix(-248, b, j / (ny - 1))
        # The room recedes behind the infant. Preserve a level skirting line.
        depth = (CAM[1] / -ray(u, b).y) - lift(u, v)
        vwall.append(worldpt(u, v, depth))
        twall.append((extend(u / 1536), extend(v / 1024)))
mesh("Wall_and_furniture", room, vwall, grid(nx, ny), walls, twall)
floor = []
uvf = []
mx = 169
my = 90
for j in range(my):
    for k in range(mx):
        u = mix(-320, 1856, k / (mx - 1))
        b = edge_y(u) - 4
        v = mix(b, 1212, j / (my - 1))
        h = smooth((v - 661) / 22) * 0.003 * sin(u / 25) ** 2 * sin((v - 666) / 35) ** 2
        floor.append(ground(u, v, h))
        uvf.append((extend(u / 1536), extend(v / 1024)))
mesh("Quilt_and_oak", room, floor, grid(mx, my), walls, uvf)
# Lights, camera and packed textures make the .blend self-contained.
cam = bpy.data.cameras.new("Caregiver")
cam.lens = 36 * F / 1536
cam.clip_start = 0.004
cam.clip_end = 20
co = bpy.data.objects.new("Camera", cam)
scene.collection.objects.link(co)
co.location = blender((0, 0.205, 1.425))
co.rotation_euler = (Vector(blender((0, 0.225, 0.075))) - co.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = co
world = bpy.data.worlds.new("Daytime")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 0.986, 0.96, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.88
scene.world = world
lamp = bpy.data.lights.new("Window", "AREA")
lamp.energy = 1.48
lamp.size = 1.26
source = bpy.data.objects.new("Daylight", lamp)
scene.collection.objects.link(source)
source.location = blender((-0.71, 1.22, 0.88))
source.rotation_euler = (Vector((0, 0, 0.25)) - source.location).to_track_quat("-Z", "Y").to_euler()
scene.render.engine = "CYCLES"
scene.view_settings.view_transform = "Standard"
scene.render.resolution_x = 1536
scene.render.resolution_y = 1024
scene.render.resolution_percentage = 100
scene.cycles.samples = 96
scene.cycles.use_denoising = False
for screen in bpy.data.screens:
    for a in screen.areas:
        if a.type == "VIEW_3D":
            sp = a.spaces.active
            sp.overlay.show_overlays = False
            sp.region_3d.view_perspective = "CAMERA"
            sp.shading.color_type = "TEXTURE"
            sp.shading.light = "FLAT"
            sp.shading.show_object_outline = False
            sp.clip_start = 0.001
bpy.ops.export_scene.gltf(
    filepath=str(OUT / "charith.glb"),
    export_format="GLB",
    export_image_format="JPEG",
    export_jpeg_quality=95,
    export_materials="EXPORT",
    export_animations=False,
    export_cameras=False,
    export_lights=False,
    export_yup=True,
)

# Balance the illumination baked in the texture plates against the Cycles window light.
# Do this after export. The real-time version uses the corresponding settings in room.js.
for mat, mix_level in [(portrait, 0.52), (fabric, 0.46), (irismat, 0.55), (walls, 0.70)]:
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    shader = nodes.get("Principled BSDF")
    out = nodes.get("Material Output")
    tex = next(node for node in nodes if node.type == "TEX_IMAGE")
    emit = nodes.new("ShaderNodeEmission")
    emit.location = (-40, 535)
    mixnode = nodes.new("ShaderNodeMixShader")
    mixnode.location = (350, 340)
    out.location = (610, 300)
    mixnode.inputs[0].default_value = mix_level
    links.new(tex.outputs[0], emit.inputs[0])
    links.new(shader.outputs[0], mixnode.inputs[1])
    links.new(emit.outputs[0], mixnode.inputs[2])
    links.new(mixnode.outputs[0], out.inputs[0])


# The browser creates the interactive toys from the world configuration. Use the matching
# default set for the editable Blender camera shot. Only the avatar and room go in the GLB.
def pose(side, label):
    upper = bpy.data.objects["Upper_" + label]
    lower = bpy.data.objects["Lower_" + label]
    hand = bpy.data.objects["Palm_" + label]
    start = upper.location.copy()
    wrist = Vector(blender((side * 0.065, 0.136, 0.196)))
    axis = (wrist - start).normalized()
    guide = Vector(blender((side, -0.5, -0.65)))
    guide = (guide - guide.project(axis)).normalized()
    elbow = (start + wrist) / 2 + guide * sqrt(0.128**2 - (start - wrist).length_squared * 0.25)
    for bone, a, b, length in ((upper, start, elbow, 0.115), (lower, elbow, wrist, 0.114)):
        bone.location = a
        bone.scale.z = (a - b).length / length
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = Vector((0, 0, -1)).rotation_difference(b - a)
    hand.location = wrist
    hand.rotation_mode = "QUATERNION"
    hand.rotation_quaternion = (
        Quaternion((0, -1, 0), -side * 1.31)
        @ Quaternion((1, 0, 0), -0.6)
        @ Quaternion((0, 0, 1), side * 0.18)
    )
    for j in range(4):
        finger = bpy.data.objects[f"D{j}_{label}"]
        finger.rotation_euler.x = 0.62
        finger.rotation_euler.y = -side * (j - 1.5) * 0.027
    bpy.data.objects["Thumb_" + label].rotation_euler.y = side * 0.43
    bpy.data.objects["Eye_" + label].rotation_euler.z = -side * 0.023


pose(-1, "L")
pose(1, "R")
head.rotation_euler.x = 0.130
head.rotation_euler.y = -0.037
props = group("Playthings • reference pose")


def board(name, p, where, dims, mat, radius=0.004):
    x, y, z = [s / 2 for s in dims]
    vs = [(i * x, j * y, k * z) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    fs = [(0, 1, 3, 2), (4, 6, 7, 5), (2, 3, 7, 6), (0, 4, 5, 1), (1, 5, 7, 3), (0, 2, 6, 4)]
    o = mesh(name, p, vs, fs, mat, pos=where)
    bevel = o.modifiers.new("Rounded edges", "BEVEL")
    bevel.width = radius
    bevel.segments = 4
    o.modifiers.new("Board normals", "WEIGHTED_NORMAL")
    return o


def ring(name, parent, pos, radius, section, mat, vertical=False):
    pts = []
    rs = []
    for i in range(81):
        a = pi * i / 40
        x, y, z = pos
        pts.append(
            (x + radius * cos(a), y + radius * sin(a), z)
            if vertical
            else (x + radius * cos(a), y, z + radius * sin(a))
        )
        rs.append(section)
    tube(name, parent, [(pts, rs)], mat, 12)


rubber = material("Rubber • daffodil", "ffbb1c", rough=0.42)
bill = material("Rubber • orange", "f77716", rough=0.4)
amber = material("Rubber • amber", "ff9c0e", rough=0.44)
duck = group("Duck", props, (0, 0.148, 0.18))
duck.rotation_euler.z = 2.15
ball("Duck body", duck, (0, -0.018, 0), (0.041, 0.026, 0.032), rubber)
ball("Duck head", duck, (-0.015, 0.018, 0.004), (0.029, 0.03, 0.029), rubber)
tail = ball("Duck tail", duck, (0.03, -0.01, 0), (0.016, 0.025, 0.02), rubber)
tail.rotation_euler.y = 0.7
ball("Bill", duck, (-0.044, 0.013, 0.005), (0.018, 0.006, 0.017), bill)
shine = material("Reflection", "fffbef")
for side in (-1, 1):
    ball("Duck eye", duck, (-0.032, 0.023, side * 0.02 + 0.004), (0.0045,) * 3, hair)
    ball("Reflection", duck, (-0.033, 0.025, side * 0.023 + 0.004), (0.0014,) * 3, shine)
    ball("Wing", duck, (0.009, -0.014, side * 0.027), (0.022, 0.013, 0.008), amber)
red = material("Ball • cranberry", "b31524", rough=0.55)
green = material("Wood • sage", "a2af76")
blue = material("Cup • sky", "5f87a4", rough=0.38)
oak = material("Oak • honey", "d8985a")
cream = material("Stripe • ivory", "f9dab3")
toyball = group("Ball", props, (-0.229, 0.046, 0.326))
toyball.rotation_euler.y = 0.36
ball("Red ball", toyball, (0, 0, 0), (0.045,) * 3, red, seg=64, rows=40)
ring("Band", toyball, (0, 0, 0), 0.041, 0.0047, cream)
for i, (x, z) in enumerate([(0.119, 0.259), (0.23, 0.185)]):
    block = board("Block", props, (x, 0.038, z), (0.074,) * 3, green, 0.008)
    block.rotation_euler.z = 0.23 if i == 0 else -0.16
cup = group("Cup", props, (0.232, 0.039, 0.325))
cup.rotation_euler.z = 0.29
cupverts = []
for radius, h in [
    (0.001, -0.037),
    (0.03, -0.037),
    (0.038, 0.036),
    (0.035, 0.036),
    (0.026, -0.032),
    (0.001, -0.032),
]:
    for k in range(65):
        a = pi * k / 32
        cupverts.append((radius * sin(a), h, radius * cos(a)))
mesh("Cup shell", cup, cupverts, grid(65, 6, True), blue)
ring("Rim", cup, (0, 0.036, 0), 0.036, 0.0028, blue)
ring("Handle", cup, (0.036, 0, 0), 0.020, 0.005, blue, True)
crate = group("Box", props, (-0.336, 0.043, 0.104))
crate.rotation_euler.z = -0.15
board("Base", crate, (0, -0.037, 0), (0.124, 0.009, 0.109), oak)
for side in (-1, 1):
    board("End", crate, (side * 0.058, 0, 0), (0.011, 0.081, 0.109), oak)
    board("Side", crate, (0, 0, side * 0.050), (0.107, 0.081, 0.011), oak)
    board("Handle", crate, (0, 0.023, side * 0.056), (0.042, 0.009, 0.003), curl)

for img in bpy.data.images:
    if img.source == "FILE" and not img.packed_file:
        img.pack()
    if img.packed_file:
        img.filepath_raw = "//" + img.name
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "CHARITH.blend"), compress=True)
