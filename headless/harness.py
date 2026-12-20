"""Headless port of vlm-robustness-lab (index.html) for batched CLIP inference.

Scene parameters use the same mulberry32 PRNG as the page, so scene geometry is
identical. Rasterisation uses cairo rather than HTML canvas, so anti-aliased
edges differ by a pixel or so.
"""
import ctypes, math, json, os
import numpy as np, cairo, cv2

S = 224
COLORS = {'red':'#e53935','green':'#43a047','blue':'#1e88e5','yellow':'#fdd835'}
CKEYS = list(COLORS)
SHAPES = ['circle','square','triangle']
NUMW = {1:'one',2:'two',3:'three',4:'four'}
TASKS = [('attr',1/12), ('count',1/4), ('spatial',1/2)]
PERTS = ['blur','noise','lowlight','contrast','occlusion','pixelate']
LV = {'blur':[0,2,4,8,14],'noise':[0,20,40,70,110],'lowlight':[1,.6,.35,.18,.08],
      'contrast':[1,.6,.35,.18,.08],'occlusion':[0,.1,.2,.35,.5],'pixelate':[224,64,32,16,8]}

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'libprng.so'))
for fn in ('rand_fill','gauss_fill'):
    getattr(_lib, fn).argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_double), ctypes.c_int]

def draws(seed, n):
    o = np.zeros(n, dtype=np.float64)
    _lib.rand_fill(ctypes.c_uint32(int(seed) & 0xFFFFFFFF), o.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
    return o

def gausses(seed, n):
    o = np.zeros(n, dtype=np.float64)
    _lib.gauss_fill(ctypes.c_uint32(int(seed) & 0xFFFFFFFF), o.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), n)
    return o

class R:
    """Sequential view over the PRNG stream (pulled in blocks)."""
    def __init__(self, seed, block=4096):
        self.v = draws(seed, block); self.i = 0
    def __call__(self):
        x = self.v[self.i]; self.i += 1; return x

def between(r, lo, hi): return lo + (hi-lo)*r()
def pick(r, a): return a[int(r()*len(a))]

def make_scene(task, seed):
    r = R(seed)
    color = pick(r, CKEYS); shape = pick(r, SHAPES)
    sc = {'task':task,'color':color,'shape':shape,'items':[],'n':1,'side':None}
    if task == 'attr':
        rad = between(r,45,70)
        sc['items'].append({'x':between(r,rad+8,S-rad-8),'y':between(r,rad+8,S-rad-8),'r':rad})
    elif task == 'count':
        sc['n'] = 1 + int(r()*4)
        rad = between(r,45,65) if sc['n']==1 else between(r,26,34)
        guard = 0
        while len(sc['items']) < sc['n'] and guard < 500:
            guard += 1
            p = {'x':between(r,rad+8,S-rad-8),'y':between(r,rad+8,S-rad-8),'r':rad}
            if all(math.hypot(q['x']-p['x'], q['y']-p['y']) > 2.4*rad for q in sc['items']):
                sc['items'].append(p)
        if len(sc['items']) < sc['n']: sc['n'] = len(sc['items'])
    else:
        sc['side'] = 'left' if r() < .5 else 'right'
        rad = between(r,26,38)
        x = between(r,rad+8,S/2-rad-14) if sc['side']=='left' else between(r,S/2+rad+14,S-rad-8)
        sc['items'].append({'x':x,'y':between(r,rad+8,S-rad-8),'r':rad})
    return sc

def _hex(h): return tuple(int(h[i:i+2],16)/255 for i in (1,3,5))

def draw_scene(sc):
    surf = cairo.ImageSurface(cairo.FORMAT_RGB24, S, S)
    cx = cairo.Context(surf); cx.set_antialias(cairo.ANTIALIAS_BEST)
    cx.set_source_rgb(*_hex('#ececec')); cx.paint()
    cx.set_source_rgb(*_hex(COLORS[sc['color']]))
    for it in sc['items']:
        x,y,rad = it['x'], it['y'], it['r']
        if sc['shape']=='circle':
            cx.new_path(); cx.arc(x,y,rad,0,2*math.pi)
        elif sc['shape']=='square':
            cx.new_path(); cx.rectangle(x-rad*.9, y-rad*.9, rad*1.8, rad*1.8)
        else:
            cx.new_path(); cx.move_to(x, y-rad); cx.line_to(x+rad*.95, y+rad*.75)
            cx.line_to(x-rad*.95, y+rad*.75); cx.close_path()
        cx.fill()
    buf = np.ndarray(shape=(S,S,4), dtype=np.uint8, buffer=surf.get_data())
    return buf[:,:,[2,1,0]].copy()          # BGRA -> RGB

def perturb(img, pert, sev, seed):
    if sev == 0: return img.copy()
    v = LV[pert][sev]
    pseed = (int(seed)*131 + sev*17 + len(pert)) & 0xFFFFFFFF
    if pert == 'blur':
        return cv2.GaussianBlur(img, (0,0), sigmaX=v, sigmaY=v, borderType=cv2.BORDER_REPLICATE)
    if pert == 'pixelate':
        small = cv2.resize(img, (v,v), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (S,S), interpolation=cv2.INTER_NEAREST)
    if pert == 'occlusion':
        r = R(pseed, 8); out = img.copy()
        side = math.sqrt(v)*S
        x0 = r()*(S-side); y0 = r()*(S-side)
        xa,ya = int(round(x0)), int(round(y0)); xb,yb = int(round(x0+side)), int(round(y0+side))
        out[max(ya,0):min(yb,S), max(xa,0):min(xb,S)] = 0x80
        return out
    f = img.astype(np.float64)
    if pert == 'noise':
        g = gausses(pseed, S*S*3).reshape(S,S,3)
        f = f + g*v
    elif pert == 'lowlight':
        f = f * v
    elif pert == 'contrast':
        f = 128 + (f-128)*v
    return np.clip(f, 0, 255).astype(np.uint8)

def prompt_for(kind, color, shape, extra=None):
    if kind=='attr': return f"a photo of a {color} {shape}"
    if kind=='count':
        pl = shape if extra==1 else shape+'s'
        return f"a photo of {NUMW[extra]} {color} {pl}"
    return f"a photo of a {color} {shape} on the {extra} side of the image"

def candidates(sc):
    if sc['task']=='attr':
        return [(f"attr|{c}|{s}", c==sc['color'] and s==sc['shape']) for c in CKEYS for s in SHAPES]
    if sc['task']=='count':
        return [(f"count|{sc['color']}|{sc['shape']}|{n}", n==sc['n']) for n in (1,2,3,4)]
    return [(f"spatial|{sc['color']}|{sc['shape']}|{sd}", sd==sc['side']) for sd in ('left','right')]
