"""Props de campo nuevos (0.9.4): rig + animación + LODs con Blender CLI.

blender -b --factory-startup -P props_094.py -- [grupo ...] [vistas=dir]
  grupos: arbustos maizales maizdanado espantapajaros tractor carretilla nido   (sin nada = todos)

Sólo modelos CON textura (los "Props del granero" aún no tienen y se quedan fuera).
Salida por grupo en <grupo>/Animados/<Nombre>_anim.blend/.fbx (estáticos: <Nombre>_LOD.blend/.fbx). Los FBX originales
no se tocan.

Cómo se evita romper la malla: los pesos NO se pintan por pieza; salen de un campo continuo de la posición (altura
normalizada y, en el espantapájaros, regiones con bordes suaves). Dos puntos que se tocan tienen casi el mismo peso, así
que hojas, pétalos y pajas que se solapan se mueven juntos y no se separan ni se abren grietas. Los ángulos son pequeños
(viento suave) y el script mide en cada clip el estiramiento de las aristas (p99.9 y máximo) y lo imprime: si pasa de
los topes, falla. Los LODs (Decimate colapso) reciben los pesos con la misma función, así se mueven igual.

Clips (30 fps):
  arbustos         Idle_Viento (4 s, bucle)  Sacudida (0,9 s: una gallina se mete o lo roza)
  maizales         Idle_Viento (3,6 s, bucle) Sacudida (0,9 s)
  maizdanado       Idle_Viento (5 s, bucle, mustio)
  espantapajaros   Idle_Viento (5 s, bucle)  Sacudida (1,2 s: picotazo)   (también el roto, más caído)
  tractor          Motor (1 s, bucle: vibración del chasis). Ruedas = pivotes rígidos que gira el juego.
  carretilla, nido estáticos (sólo LODs).
  finales (0.9.5)  abrevadero, candado, escaleras, nidos, remolque, silo: LODs. Pozo (cubo) y Gallinero (farol): Idle 4/3 s.
  arboles (0.9.5)  Idle_Viento (6 s, bucle). Raiz fija -> Tronco (se dobla en el tronco, que es estrecho) -> Copa.
  decoracion (1.1.2) Heno 1-7, Canasta, Huerta: LODs. Materas 1-3, 5-9: maceta fija, plantas Idle_Viento (4 s) + Sacudida.
                   Matera 4 (cesta colgante): Idle (péndulo de 4 s alrededor del gancho de arriba).
  granja (1.1.2)   Casa del granjero + casa dañada (mismo centro que la buena, para cambiar una por otra sin salto),
                   árbol seco (el del nido del gavilán) y bidón: LODs. La casa dañada vino con la textura de la buena:
                   mientras el equipo no suba la suya se hornea una provisional proyectando la buena sobre su malla.
  granero (1.2)    Granero (cuerpo, LODs) + puertas (rig de 2 bisagras, centradas con la caja del granero para ir encima):
                   Idle (cerradas, tiemblan con el viento, 4 s) y Sacudida (se entreabren de golpe y vuelven, 1,4 s).
                   Cada hoja con su textura (A = Puerta_Granero-color, B = Puerta_Granero_2-color).
  madera (1.2)     Comedero, Maderos 1-5, Tocones 1-9, Troncos 1-9, Barriles 1-7: LODs.
  municion (1.3.1) Caja de munición (../Props de personaje y Gallinas/Retopo/Moniciones.fbx): LODs.
  clasico (1.3.1)  Fuente SIN agua (se quitan sus dos discos; el agua la pone el juego) con fondo en la copa: LODs.
                   Banderin del nido: Idle (tela al viento, pluma que cuelga, 4 s). Juncos: Idle_Viento (3,8 s) + Sacudida.
  puenteabeja (1.3.1)  Abeja: rig (cuerpo, abdomen, alas, antenas, patas), clips Vuelo, Avance, Posada y Enfado. Puente: LODs.
  trampagavilan (1.3.2)  Trampa armada: Idle (la pluma al viento, 4 s). Trampa saltada: Salta (1,2 s, una vez): la estaca y los
                   palitos, que en el modelo están en el aire, vuelan, caen y quedan en el suelo.
  setos (1.3.2)    Setos de "Los Setos del Molino" (carpeta Pastos): largo, corto y esquina. Idle_Viento (4,4 s) + Sacudida;
                   la bandeja de tierra y los tronquitos no se mueven.
"""
import bpy, bmesh, sys, os, math, glob
import numpy as np
from mathutils import Vector, Matrix, Euler

BASE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
SOLO = next((set(a.split("=", 1)[1].split(",")) for a in argv if a.startswith("solo=")), None)
VISTAS = next((a.split("=", 1)[1] for a in argv if a.startswith("vistas=")), None)
GRUPOS = [a for a in argv if "=" not in a and a not in ("sinparar", "diag")] or ["arbustos", "maizales", "maizdanado", "espantapajaros", "tractor", "carretilla", "nido", "arboles", "finales", "nuevos", "ambiente", "decoracion", "granja", "granero", "madera", "municion", "clasico", "puenteabeja", "trampagavilan", "setos"]
FPS = 30
TOPE_P999, TOPE_MAX = 0.06, 0.15   # estiramiento de aristas permitido (6 % casi todas, 15 % la peor)
RESUMEN = []


def P(*a):
    return os.path.join(BASE, *a)


def tris(o):
    return sum(len(p.vertices) - 2 for p in o.data.polygons)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ importar

def nueva_escena():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = FPS
    return sc


def importar(fbx, png, nombre):
    antes = set(bpy.data.objects)
    import addon_utils
    addon_utils.disable("cycles")  # si el FBX trae una luz, el importador de Blender 5.1 falla con Cycles activo
    bpy.ops.import_scene.fbx(filepath=fbx)
    nuevos = [o for o in bpy.data.objects if o not in antes]
    mallas = [o for o in nuevos if o.type == "MESH"]
    assert mallas, f"{fbx}: sin malla"
    src = mallas[0]
    if len(mallas) > 1:  # varias mallas: se juntan (comparten textura)
        bpy.ops.object.select_all(action="DESELECT")
        for m in mallas:
            m.select_set(True)
        bpy.context.view_layer.objects.active = src
        bpy.ops.object.join()
    for o in nuevos:
        if o.name in bpy.data.objects and o != src:
            bpy.data.objects.remove(o)
    assert src.data.uv_layers, f"{nombre} no tiene UV"
    src.data.transform(src.matrix_world)
    src.matrix_world = Matrix.Identity(4)
    co = np.array([v.co[:] for v in src.data.vertices])
    lo, hi = co.min(0), co.max(0)
    src.data.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))
    src.name = src.data.name = nombre
    mat = bpy.data.materials.new(nombre)
    mat.use_nodes = True
    nt = mat.node_tree
    ti = nt.nodes.new("ShaderNodeTexImage")
    ti.image = bpy.data.images.load(png, check_existing=True)
    nt.links.new(ti.outputs["Color"], next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    src.data.materials.clear()
    src.data.materials.append(mat)
    for p in src.data.polygons:
        p.material_index = 0
    return src


def coords(o):
    return np.array([v.co[:] for v in o.data.vertices])


def lod(src, nombre, objetivo):
    o = src.copy()
    o.data = src.data.copy()
    o.name = o.data.name = nombre
    bpy.context.scene.collection.objects.link(o)
    for m in list(o.modifiers):
        o.modifiers.remove(m)
    o.vertex_groups.clear()
    # Vértices duplicados (piezas cosidas con vértices repetidos) bloquean el colapso y lo dejan en astillas (arbusto 18):
    # se fusionan antes (a 0,3 mm; los UV van por esquina, no se pierden).
    # Si la fusión se come geometría (hojas de dos caras muy finas, arbusto 18), no se aplica.
    t0 = tris(o)
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0003)
    bm.faces.ensure_lookup_table()
    if sum(len(f.verts) - 2 for f in bm.faces) >= t0 * 0.97:
        bm.to_mesh(o.data)
    bm.free()
    t = tris(o)
    if objetivo < t:
        dm = o.modifiers.new("Reducir", "DECIMATE")
        dm.decimate_type = "COLLAPSE"
        dm.ratio = objetivo / t
        dm.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.modifier_apply(modifier=dm.name)
    return o


# ------------------------------------------------------------------ esqueleto y pesos

def esqueleto(nombre, huesos):
    """huesos: [(nombre, padre, cabeza, cola)] en metros de la malla."""
    arm_d = bpy.data.armatures.new(nombre + "_Rig")
    arm = bpy.data.objects.new(nombre + "_Rig", arm_d)
    bpy.context.scene.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for n, padre, cab, cola in huesos:
        b = arm_d.edit_bones.new(n)
        b.head, b.tail = Vector(cab), Vector(cola)
        if padre:
            b.parent = arm_d.edit_bones[padre]
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
    return arm


def pesar(o, arm, campos):
    """campos: {hueso: array de pesos por vértice}; se normalizan a suma 1."""
    total = sum(campos.values())
    total = np.where(total < 1e-6, 1.0, total)
    o.vertex_groups.clear()
    for n, w in campos.items():
        w = w / total
        g = o.vertex_groups.new(name=n)
        for i, x in enumerate(w):
            if x > 1e-4:
                g.add([i], float(x), "REPLACE")
    m = o.modifiers.new("Armature", "ARMATURE")
    m.object = arm
    o.parent = arm


def cadena(t, nudos):
    """Pesos en cadena por altura normalizada t: un 'sombrero' suave por nudo (suman 1)."""
    k = len(nudos)
    w = []
    for i in range(k):
        a = smooth(nudos[i - 1], nudos[i], t) if i > 0 else np.ones_like(t)
        b = 1 - smooth(nudos[i], nudos[i + 1], t) if i < k - 1 else np.ones_like(t)
        w.append(a * b)
    return w


# ------------------------------------------------------------------ clips

def clip(arm, nombre, segundos, fn, bucle=True):
    """fn(t, T) -> {hueso: (rx, ry, rz) grados}  o  {hueso: ((rx,ry,rz), (tx,ty,tz))}."""
    act = bpy.data.actions.new(nombre)
    act.use_fake_user = True
    arm.animation_data_create()
    arm.animation_data.action = act
    n = round(segundos * FPS)
    for f in range(n + 1):
        t = (0.0 if (bucle and f == n) else f / FPS)
        pose = fn(t, segundos)
        for pb in arm.pose.bones:
            v = pose.get(pb.name, (0, 0, 0))
            rot, loc = (v if isinstance(v[0], tuple) else (v, (0, 0, 0)))
            pb.rotation_euler = Euler(tuple(math.radians(x) for x in rot), "XYZ")
            pb.location = Vector(loc)
            pb.keyframe_insert("rotation_euler", frame=f + 1)
            pb.keyframe_insert("location", frame=f + 1)
    act.frame_range = (1, n + 1)
    return act


def estiramiento(o, arm, act):
    """Cambio relativo de longitud de las aristas en todos los fotogramas del clip (p99.9, máximo)."""
    arm.animation_data.action = act
    me = o.data
    ed = np.array([e.vertices[:] for e in me.edges])
    rest = coords(o)
    l0 = np.linalg.norm(rest[ed[:, 0]] - rest[ed[:, 1]], axis=1)
    ok = l0 > 1e-6
    peor = []
    f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
    dg = bpy.context.evaluated_depsgraph_get()
    for f in range(f0, f1 + 1, 2):
        bpy.context.scene.frame_set(f)
        dg.update()
        ev = o.evaluated_get(dg)
        c = np.array([v.co[:] for v in ev.data.vertices])
        l = np.linalg.norm(c[ed[:, 0]] - c[ed[:, 1]], axis=1)
        peor.append(np.abs(l[ok] - l0[ok]) / l0[ok])
    if "diag" in argv:
        allp = np.stack(peor)                     # (fotogramas, aristas ok)
        e_max = allp.max(0)
        idx = np.argsort(e_max)[-12:]
        mid = (rest[ed[ok][:, 0]] + rest[ed[ok][:, 1]]) / 2
        H = rest[:, 2].max(); W = rest[:, 0].max() - rest[:, 0].min()
        for i in idx[::-1]:
            print(f"   DIAG {act.name}: {e_max[i] * 100:.1f}% en t={mid[i, 2] / H:.2f} x={mid[i, 0] / W:+.2f} y={mid[i, 1] / W:+.2f} l0={l0[ok][i] * 1000:.2f}mm")
    peor = np.concatenate(peor)
    bpy.context.scene.frame_set(1)
    return float(np.percentile(peor, 99.9)), float(peor.max())


def revisar(nombre, o, arm, acts, topes=(TOPE_P999, TOPE_MAX)):
    for a in acts:
        p, mx = estiramiento(o, arm, a)
        estado = "OK" if (p <= topes[0] and mx <= topes[1]) else "FALLA"
        RESUMEN.append(f"{nombre}/{a.name}: estiramiento p99.9={p * 100:.2f}% max={mx * 100:.2f}% {estado}")
        print(RESUMEN[-1])
        if estado == "FALLA" and "sinparar" not in argv:
            raise SystemExit(f"{nombre}/{a.name}: la malla se estira demasiado")


# ------------------------------------------------------------------ exportar y vistas

def exportar(objs, fbx, anim=True, aplicar=False):
    blend = fbx[:-4] + ".blend"
    os.makedirs(os.path.dirname(fbx), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    if os.path.exists(blend + "1"):
        os.remove(blend + "1")
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.ops.export_scene.fbx(
        filepath=fbx, object_types={"ARMATURE", "MESH", "EMPTY"}, use_selection=True,
        apply_unit_scale=True, apply_scale_options="FBX_SCALE_ALL", axis_forward="-Z", axis_up="Y",
        add_leaf_bones=False, primary_bone_axis="Y", secondary_bone_axis="X",
        use_armature_deform_only=False, use_mesh_modifiers=False, mesh_smooth_type="FACE",
        bake_anim=anim, bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=True, bake_anim_force_startend_keying=True,
        bake_anim_step=1.0, bake_anim_simplify_factor=0.0, path_mode="RELATIVE", bake_space_transform=aplicar)
    print("EXPORTADO", fbx)


def vista(nombre, objs, arm=None, act=None, frame=None, extra=""):
    """Render con textura: los objetos en fila (LOD0, LOD1, LOD2), opcionalmente en un fotograma del clip."""
    if not VISTAS:
        return
    sc = bpy.context.scene
    if arm is not None and act is not None:
        arm.animation_data.action = act
        sc.frame_set(frame or 1)
    for o in sc.objects:
        o.hide_render = o.type == "MESH" and o not in objs
    mn = Vector((1e9,) * 3); mx = Vector((-1e9,) * 3)
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        ev = o.evaluated_get(dg)
        for v in ev.data.vertices:
            w = o.matrix_world @ v.co
            mn = Vector(map(min, mn, w)); mx = Vector(map(max, mx, w))
    size = mx - mn
    paso = max(size.x, size.y) * 1.15 + 0.05
    guard = {}
    for i, o in enumerate(objs):
        tgt = o.parent if o.parent is not None and o.parent.type == "ARMATURE" and len(objs) == 1 else o
        guard[o] = o.matrix_world.copy()
    # en fila sobre X (si cuelgan de un esqueleto se mueve una copia evaluada)
    shown = []
    for i, o in enumerate(objs):
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        c = bpy.data.objects.new(o.name + "_vista", me)
        sc.collection.objects.link(c)
        c.matrix_world = Matrix.Translation((i * paso, 0, 0)) @ o.matrix_world
        shown.append(c)
    for o in sc.objects:
        if o.type == "MESH":
            o.hide_render = o not in shown
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "TEXTURE"
    sc.render.resolution_x, sc.render.resolution_y = 520 * len(shown), 560
    cam = bpy.data.objects.new("VistaCam", bpy.data.cameras.new("VistaCam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = max(paso * len(shown), size.z * len(shown) * 0.95) * 1.02
    d = Vector((0.35, -1, 0.35)).normalized()
    tgt = Vector(((len(shown) - 1) * paso / 2 + (mn.x + mx.x) / 2, (mn.y + mx.y) / 2, (mn.z + mx.z) / 2))
    cam.location = tgt + d * 12
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    os.makedirs(VISTAS, exist_ok=True)
    sc.render.filepath = os.path.join(VISTAS, f"{nombre}{extra}.png")
    bpy.ops.render.render(write_still=True)
    for c in shown:
        bpy.data.objects.remove(c)
    bpy.data.objects.remove(cam)
    for o in sc.objects:
        o.hide_render = False


# ------------------------------------------------------------------ plantas que se mecen

def planta(nombre, fbx, png, salida, pivotes, bandas, clips, objetivos):
    """Arbustos y maíz: cadena de huesos Raiz -> Tallo_1 -> Tallo_2...; los pesos dependen sólo de la altura normalizada.
    Cadena ANIDADA con bandas anchas: s_i = smoothstep(banda_i) es la parte que mueve el Tallo_i y los que cuelgan de
    él; w_Raiz = 1 - s_1, w_Tallo_i = s_i - s_(i+1). Las bandas abarcan casi toda la altura (los arbustos son más anchos
    que altos: un cambio brusco de peso abajo cizallaba sus bordes un 20-30 %); la base (tierra) queda fija."""
    nueva_escena()
    src = importar(fbx, png, nombre)
    co = coords(src)
    H = float(co[:, 2].max())
    k = len(pivotes)
    nombres = ["Raiz"] + [f"Tallo_{i}" for i in range(1, k + 1)]
    huesos = [("Raiz", None, (0, 0, 0), (0, 0, max(pivotes[0] * H, 0.02)))]
    for i in range(k):
        z0 = pivotes[i] * H
        z1 = pivotes[i + 1] * H if i + 1 < k else H * 1.02
        huesos.append((nombres[i + 1], nombres[i], (0, 0, z0), (0, 0, max(z1, z0 + 0.02))))
    arm = esqueleto(nombre, huesos)

    def campos(o):
        t = coords(o)[:, 2] / H
        sv = [smooth(a_, b_, t) for a_, b_ in bandas] + [np.zeros_like(t)]
        w = [1 - sv[0]] + [np.clip(sv[i] - sv[i + 1], 0, 1) for i in range(k)]
        return dict(zip(nombres, w))

    lods = []
    for i, obj in enumerate(objetivos):
        o = lod(src, f"{nombre}_LOD{i}", obj)
        pesar(o, arm, campos(o))
        lods.append(o)
    src.hide_render = True
    src.hide_set(True)
    # Las plantas planas (mucho más anchas que altas) giran menos: el borde lejano se desplaza más por grado.
    Wd = float(max(co[:, 0].max() - co[:, 0].min(), co[:, 1].max() - co[:, 1].min()))
    kk = float(np.clip(1.6 * H / max(Wd, 1e-3), 0.4, 1.0))

    def escalar(fn):
        def g(t, T):
            return {b: tuple(x * kk for x in r) for b, r in fn(t, T).items()}
        return g
    acts = [clip(arm, cn, T, escalar(fn), bucle) for cn, T, fn, bucle in clips]
    revisar(nombre, lods[0], arm, acts)
    RESUMEN.append(f"{nombre}: amplitud x{kk:.2f}, alto {H:.3f} m (sin escala), tris original {tris(src)}, LODs {[tris(o) for o in lods]}")
    arm.animation_data.action = acts[0]
    exportar([arm] + lods, salida)
    vista(nombre, lods)
    pico = acts[0]
    vista(nombre, [lods[0]], arm, pico, frame=int(pico.frame_range[1] * 0.25), extra="_pose")
    return H


def ondas(amp, fases, T, t, armon=0.35):
    w = 2 * math.pi / T
    return amp * (math.sin(w * t + fases) + armon * math.sin(2 * w * t + fases * 1.7))


def viento_arbusto(t, T):
    return {"Tallo_1": (ondas(1.1, 0.0, T, t), 0, ondas(0.8, 1.1, T, t)),
            "Tallo_2": (ondas(1.6, -0.7, T, t), 0, ondas(1.1, 0.4, T, t))}


def sacudida(amp1, amp2, f=5.0, d=4.5):
    def fn(t, T):
        e = math.exp(-d * t) * math.sin(2 * math.pi * f * t) * (1 - t / T)
        e2 = math.exp(-d * t) * math.sin(2 * math.pi * f * t + 0.9) * (1 - t / T)
        return {"Tallo_1": (amp1 * e, 0, amp1 * 0.6 * e2), "Tallo_2": (amp2 * e2, 0, amp2 * 0.7 * e)}
    return fn


def viento_maiz(escala=1.0):
    def fn(t, T):
        return {"Tallo_1": (ondas(1.0 * escala, 0.0, T, t), 0, ondas(0.7 * escala, 1.3, T, t)),
                "Tallo_2": (ondas(1.8 * escala, -0.6, T, t), 0, ondas(1.2 * escala, 0.7, T, t)),
                "Tallo_3": (ondas(2.6 * escala, -1.2, T, t), 0, ondas(1.8 * escala, 0.1, T, t))}
    return fn


def sacudida_maiz(t, T):
    e = math.exp(-4.0 * t) * math.sin(2 * math.pi * 4.5 * t) * (1 - t / T)
    return {"Tallo_1": (2.0 * e, 0, 1.2 * e), "Tallo_2": (3.5 * e, 0, 2.0 * e), "Tallo_3": (5.0 * e, 0, 3.0 * e)}


# Arbusto 18: hojas de lámina fina con dos caras; por debajo de ~6k triángulos el colapso las deja en astillas.
OBJETIVO_ARBUSTO = {"18": [12000, 8000, 6000]}


def g_arbustos():
    for f in sorted(glob.glob(P("Arbustos", "Arbustos", "Arbusto *.fbx")), key=lambda s: int("".join(c for c in os.path.basename(s) if c.isdigit()))):
        n = "".join(c for c in os.path.basename(f) if c.isdigit())
        if SOLO and n not in SOLO: continue
        png = P("Arbustos", "Textura", f"Arbusto {n}.png")
        if not os.path.exists(png):
            print("SIN TEXTURA, fuera:", f); continue
        planta(f"Arbusto{n}", f, png, P("Arbustos", "Animados", f"Arbusto{n}_anim.fbx"), [0.0, 0.45], [(-0.1, 0.9), (0.3, 1.25)],
               [("Idle_Viento", 4.0, viento_arbusto, True), ("Sacudida", 0.9, sacudida(3.0, 4.5), False)],
               OBJETIVO_ARBUSTO.get(n, [4000, 2000, 1100]))


def g_maizales():
    for f in sorted(glob.glob(P("Maizales", "Finales", "Maizal *.fbx"))):
        n = "".join(c for c in os.path.basename(f) if c.isdigit())
        if SOLO and n not in SOLO: continue
        png = P("Maizales", "Texturas", f"Maizal {n}.png")
        if not os.path.exists(png):
            print("SIN TEXTURA, fuera:", f); continue
        planta(f"Maizal{n}", f, png, P("Maizales", "Animados", f"Maizal{n}_anim.fbx"), [0.05, 0.35, 0.65], [(0.04, 0.6), (0.25, 0.95), (0.5, 1.25)],
               [("Idle_Viento", 3.6, viento_maiz(), True), ("Sacudida", 0.9, sacudida_maiz, False)],
               [4000, 1800, 900])


def g_maizdanado():
    for f in sorted(glob.glob(P("Maiz dañado", "Finales", "*.fbx"))):
        n = "".join(c for c in os.path.basename(f) if c.isdigit())
        png = glob.glob(P("Maiz dañado", "Texturas", f"Maiz_{n}*.png")) or glob.glob(P("Maiz dañado", "Texturas", f"color_MaizDa*_{n}.png"))
        if not png:
            print("SIN TEXTURA, fuera:", f); continue
        planta(f"MaizRoto{n}", f, png[0], P("Maiz dañado", "Animados", f"MaizRoto{n}_anim.fbx"), [0.12, 0.4, 0.7], [(0.12, 0.7), (0.35, 1.0), (0.6, 1.3)],
               [("Idle_Viento", 5.0, viento_maiz(0.6), True)], [3000, 1200, 450])


# ------------------------------------------------------------------ espantapájaros

def marcas_espantapajaros(co):
    """Dónde cortar los huesos, por el perfil de anchura (60 franjas de altura). Cada corte es (centro, media banda) en
    altura normalizada y cae donde la malla es ESTRECHA o no hay nada: el giro relativo entre dos huesos cizalla lo que
    queda dentro de la banda en proporción a su anchura, así que en el palo o en un hueco no se nota nada.
      cintura: hueco sin vértices entre palo y cuerpo (el roto) o, si no hay, el tramo estrecho del palo.
      cuello:  justo encima de los brazos (el pañuelo), banda ancha.
      ala:     donde el sombrero se ensancha por encima de la cara."""
    H = co[:, 2].max()
    W = co[:, 0].max() - co[:, 0].min()
    t = co[:, 2] / H
    bins = 60
    ancho = np.zeros(bins)
    for b in range(bins):
        m = (t >= b / bins) & (t < (b + 1) / bins)
        if m.sum() > 5:
            ancho[b] = (np.percentile(co[m, 0], 99) - np.percentile(co[m, 0], 1)) / W
    brazos = np.where(ancho > 0.75)[0]
    b_lo, b_hi = (brazos.min(), brazos.max()) if len(brazos) else (int(bins * 0.5), int(bins * 0.6))

    def tramos(cond):
        out, ini = [], None
        for b in range(b_lo):
            if cond(b) and ini is None: ini = b
            if not cond(b) and ini is not None: out.append((ini, b)); ini = None
        if ini is not None: out.append((ini, b_lo))
        return out
    huecos = [r for r in tramos(lambda b: ancho[b] == 0.0) if r[0] > 3]
    palos = [r for r in tramos(lambda b: 0.0 < ancho[b] < 0.16) if r[0] > 3]
    if huecos:
        r = max(huecos, key=lambda r: r[1] - r[0]); tipo = "hueco"
    elif palos:
        r = max(palos, key=lambda r: r[1] - r[0]); tipo = "palo"
    else:
        r = (int(bins * 0.3), int(bins * 0.36)); tipo = "?"
    cintura = ((r[0] + r[1]) / 2 / bins, max((r[1] - r[0]) / 2 / bins, 0.012), tipo)
    cuello = ((b_hi + 1) / bins + 0.02, 0.06)
    ref = ancho[min(bins - 1, b_hi + 3): min(bins, b_hi + 6)]
    ref = ref[ref > 0].mean() if (ref > 0).any() else 0.4
    ala = 0.86
    for b in range(int((cuello[0] + 0.07) * bins), bins):
        if ancho[b] > ref * 1.12:
            ala = b / bins; break
    return dict(H=H, W=W, cintura=cintura, brazos=(b_lo / bins, (b_hi + 1) / bins), cuello=cuello, ala=(ala, 0.05), perfil=ancho)


def tumbar_roto(src, mk):
    """El modelo roto trae el cuerpo flotando encima del palo partido. Lo tumba en el suelo: boca arriba, caído hacia
    atrás (+Y) desde el tocón, un poco girado, con su punto más bajo en el suelo. El tocón y la base no se mueven."""
    H = mk["H"]
    zc = mk["cintura"][0] * H
    me = src.data
    co = coords(src)
    arriba = co[:, 2] > zc
    base = co[~arriba]
    cuerpo = co[arriba]
    zb = cuerpo[:, 2].min()
    yp = (cuerpo[:, 1].min() + cuerpo[:, 1].max()) / 2
    xp = (cuerpo[:, 0].min() + cuerpo[:, 0].max()) / 2
    # Boca arriba: (y, z) relativos al pie del cuerpo -> (z, -y): la cara (−Y) queda mirando al cielo.
    rel = cuerpo - np.array([xp, yp, zb])
    t = np.stack([rel[:, 0], rel[:, 2], -rel[:, 1]], 1)
    # Un poco girado y ladeado para que parezca caído de verdad, no colocado.
    a, r = math.radians(24), math.radians(8)
    ry = t[:, 1] * math.cos(r) - t[:, 2] * math.sin(r)   # ladeo sobre su eje largo
    rz = t[:, 1] * math.sin(r) + t[:, 2] * math.cos(r)
    t = np.stack([t[:, 0], ry, rz], 1)
    x2 = t[:, 0] * math.cos(a) - t[:, 1] * math.sin(a)
    y2 = t[:, 0] * math.sin(a) + t[:, 1] * math.cos(a)
    t = np.stack([x2, y2, t[:, 2]], 1)
    # Los pies del cuerpo justo al borde de la base del tocón (encima de la hierba un poco), apoyado en el suelo.
    borde = base[:, 1].max()
    t[:, 1] += borde - 0.06 - t[:, 1].min()
    t[:, 0] += base[:, 0].mean() - (t[:, 0].min() + t[:, 0].max()) / 2 + 0.05
    t[:, 2] += -t[:, 2].min() - 0.008
    co[arriba] = t
    me.vertices.foreach_set("co", co.reshape(-1))
    me.update()
    print(f"ROTO tumbado: {arriba.sum()} vértices del cuerpo, corte z={zc:.3f}, caja {co.min(0).round(3)} {co.max(0).round(3)}")


def espantapajaros(nombre, fbx, png, salida, roto=False):
    nueva_escena()
    src = importar(fbx, png, nombre)
    co = coords(src)
    mk = marcas_espantapajaros(co)
    H, W = mk["H"], mk["W"]
    if roto:
        tumbar_roto(src, mk)
    print("PERFIL", " ".join(f"{x:.2f}" for x in mk["perfil"]))
    txt = (f"cintura {mk['cintura'][0]:.2f}±{mk['cintura'][1]:.2f} ({mk['cintura'][2]}) brazos {mk['brazos'][0]:.2f}-"
           f"{mk['brazos'][1]:.2f} cuello {mk['cuello'][0]:.2f} ala {mk['ala'][0]:.2f}")
    print(f"MARCAS {nombre}: {txt}")
    RESUMEN.append(f"{nombre}: marcas {txt}")
    (tc, hc, _), (tn, hn), (ta, ha) = mk["cintura"], mk["cuello"], mk["ala"]
    zc, zn, za = tc * H, tn * H, ta * H
    zb = (mk["brazos"][0] + mk["brazos"][1]) / 2 * H
    xm = W * 0.36  # donde acaban las mangas y empiezan las manos de paja
    huesos = [("Raiz", None, (0, 0, 0), (0, 0, zc)),
              ("Cuerpo", "Raiz", (0, 0, zc), (0, 0, zn)),
              ("Cabeza", "Cuerpo", (0, 0, zn), (0, 0, za)),
              ("Sombrero", "Cabeza", (0, 0, za), (0, 0, H)),
              ("Mano.L", "Cuerpo", (xm, 0, zb), (W / 2, 0, zb)),
              ("Mano.R", "Cuerpo", (-xm, 0, zb), (-W / 2, 0, zb))]
    arm = esqueleto(nombre, huesos)

    def campos(o):
        c = coords(o)
        z, x = c[:, 2] / H, c[:, 0]
        cuerpo = smooth(tc - hc, tc + hc, z)
        cabeza = smooth(tn - hn, tn + hn, z)
        somb = smooth(ta - ha, ta + ha, z)
        # Manos: sólo por la distancia al centro (más allá de las mangas sólo hay manos de paja); el corte vertical va
        # lejos de las pajas (antes atravesaba las de arriba y las estiraba un 22 %).
        b0, b1 = mk["brazos"]
        en_brazos = smooth(b0 - 0.14, b0 - 0.06, z) * (1 - smooth(b1 + 0.04, b1 + 0.10, z))
        w_ml = smooth(xm - 0.07 * W, xm + 0.07 * W, x) * en_brazos
        w_mr = smooth(xm - 0.07 * W, xm + 0.07 * W, -x) * en_brazos
        resto = 1 - w_ml - w_mr
        w_s = somb * resto
        w_c = cabeza * (1 - somb) * resto
        resto2 = resto - w_s - w_c
        w_b = cuerpo * resto2
        w_r = resto2 - w_b
        if roto:  # tumbado en el suelo: quieto del todo (los huesos de pie no le sirven)
            cero = np.zeros(len(c))
            return {"Raiz": np.ones(len(c)), "Cuerpo": cero, "Cabeza": cero, "Sombrero": cero, "Mano.L": cero, "Mano.R": cero}
        return {"Raiz": w_r, "Cuerpo": w_b, "Cabeza": w_c, "Sombrero": w_s, "Mano.L": w_ml, "Mano.R": w_mr}

    lods = []
    for i, obj in enumerate([8000, 3000, 1200]):
        o = lod(src, f"{nombre}_LOD{i}", obj)
        pesar(o, arm, campos(o))
        lods.append(o)
    src.hide_set(True)
    k = 1.6 if roto else 1.0   # el roto cuelga suelto del palo partido: se balancea más (su corte cae en un hueco)

    def viento(t, T):
        return {"Cuerpo": (ondas(1.0 * k, 0.0, T, t), 0, ondas(1.6 * k, 0.9, T, t)),
                "Cabeza": (ondas(0.8, 0.6, T, t), 0, ondas(1.2, 1.5, T, t)),
                "Sombrero": (ondas(0.7, 1.2, T, t), 0, ondas(1.0, 2.2, T, t)),
                "Mano.L": (ondas(4.0, 0.3, T / 2, t, 0.2), 0, ondas(1.5, 1.0, T, t)),
                "Mano.R": (ondas(4.0, 2.1, T / 2, t, 0.2), 0, ondas(1.5, 2.6, T, t))}

    def golpe(t, T):
        e = math.exp(-3.5 * t) * math.sin(2 * math.pi * 3.2 * t) * (1 - t / T)
        e2 = math.exp(-3.5 * t) * math.sin(2 * math.pi * 3.2 * t + 1.0) * (1 - t / T)
        return {"Cuerpo": (3.0 * e, 0, 5.0 * e2), "Cabeza": (1.2 * e2, 0, 1.8 * e),
                "Sombrero": (1.0 * e, 0, 1.5 * e2), "Mano.L": (6.0 * e2, 0, 0), "Mano.R": (-6.0 * e2, 0, 0)}

    acts = [clip(arm, "Idle_Viento", 5.0, viento), clip(arm, "Sacudida", 1.2, golpe, False)]
    revisar(nombre, lods[0], arm, acts)
    RESUMEN.append(f"{nombre}: alto {H:.3f}, tris original {tris(src)}, LODs {[tris(o) for o in lods]}")
    arm.animation_data.action = acts[0]
    exportar([arm] + lods, salida)
    vista(nombre, lods)
    vista(nombre, [lods[0]], arm, acts[1], frame=6, extra="_golpe")
    if VISTAS:  # pesos: color por hueso dominante
        pinta_pesos(nombre, lods[0])


def pinta_pesos(nombre, o):
    cols = [(0.6, 0.6, 0.6), (0.9, 0.2, 0.2), (0.2, 0.8, 0.2), (0.2, 0.3, 0.95), (0.95, 0.85, 0.1), (0.9, 0.3, 0.9)]
    me = bpy.data.meshes.new_from_object(o)
    c = bpy.data.objects.new(nombre + "_pesos", me)
    bpy.context.scene.collection.objects.link(c)
    vc = me.color_attributes.new("w", "FLOAT_COLOR", "POINT")
    gi = {g.index: k for k, g in enumerate(o.vertex_groups)}
    for v in o.data.vertices:
        best = max(v.groups, key=lambda g: g.weight) if v.groups else None
        mix = [0.0, 0.0, 0.0]
        for g in v.groups:
            col = cols[gi[g.group] % len(cols)]
            for j in range(3):
                mix[j] += col[j] * g.weight
        vc.data[v.index].color = (*mix, 1)
    sc = bpy.context.scene
    sc.display.shading.color_type = "VERTEX"
    for ob in sc.objects:
        ob.hide_render = ob.type == "MESH" and ob != c
    cam = bpy.data.objects.new("VC", bpy.data.cameras.new("VC")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.type = "ORTHO"; cam.data.ortho_scale = max(o.dimensions) * 1.1
    cam.location = (0, -10, o.dimensions.z / 2); cam.rotation_euler = (math.radians(90), 0, 0)
    sc.render.resolution_x = sc.render.resolution_y = 700
    sc.render.filepath = os.path.join(VISTAS, f"{nombre}_pesos.png")
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(c); bpy.data.objects.remove(cam)
    sc.display.shading.color_type = "TEXTURE"


def g_espantapajaros():
    espantapajaros("Espantapajaros", P("Maiz dañado", "Espantapajaros_final.fbx"), P("Espanta pajaros", "Espantapajaros_color.png"),
                   P("Espanta pajaros", "Animados", "Espantapajaros_anim.fbx"))
    espantapajaros("EspantapajarosRoto", P("Espanta Pajaros dañado", "Roto_espantapajaros_final.fbx"),
                   P("Espanta Pajaros dañado", "RotoEspantapajaros_color.png"),
                   P("Espanta Pajaros dañado", "Animados", "EspantapajarosRoto_anim.fbx"), roto=True)


# ------------------------------------------------------------------ tractor (pivotes rígidos)

# Medidas sobre Tractor_final normalizado (largo 1,0 en Y, frente hacia -Y, base en z=0), vistas con rejilla:
# rueda trasera r 0,18 en y +0,25, x ±0,242; delantera r 0,115 en y -0,29, x ±0,21 (por fuera de la carrocería).
RUEDAS = [("Rueda_TI", (-0.242, 0.25, 0.18), 0.18), ("Rueda_TD", (0.242, 0.25, 0.18), 0.18),
          ("Rueda_DI", (-0.21, -0.29, 0.115), 0.115), ("Rueda_DD", (0.21, -0.29, 0.115), 0.115)]


def g_tractor():
    nueva_escena()
    body = importar(P("Tractor", "Tractor_final.fbx"), P("Tractor", "Tractor-color.png"), "Tractor")
    rueda = importar(P("Tractor", "Llanta_tractor_final.fbx"), P("Tractor", "LlantaTractor-color.png"), "Llanta")
    # La llanta: eje sobre Y en el original -> centrada en su eje, diámetro 1.
    co = coords(rueda)
    lo, hi = co.min(0), co.max(0)
    rueda.data.transform(Matrix.Translation((0, 0, -(lo[2] + hi[2]) / 2)))
    diam = float(max(hi[0] - lo[0], hi[2] - lo[2]))
    rueda.data.transform(Matrix.Scale(1.0 / diam, 4))
    rueda.data.transform(Matrix.Rotation(math.radians(90), 4, "Z"))  # eje -> X (el tractor va sobre Y)
    raiz = bpy.data.objects.new("Tractor_Raiz", None); bpy.context.scene.collection.objects.link(raiz)
    chasis = bpy.data.objects.new("Chasis", None); bpy.context.scene.collection.objects.link(chasis)
    chasis.parent = raiz
    objs = [raiz, chasis]
    for lvl, (ob_c, ob_r) in enumerate([(8000, 2500), (3000, 1000), (1200, 400)]):
        c = lod(body, f"Tractor_LOD{lvl}", ob_c)
        c.parent = chasis
        objs.append(c)
        for n, pos, r in RUEDAS:
            piv = bpy.data.objects.get(n)
            if piv is None:
                piv = bpy.data.objects.new(n, None); bpy.context.scene.collection.objects.link(piv)
                piv.parent = raiz
                piv.location = pos
                objs.append(piv)
            w = lod(rueda, f"{n}_LOD{lvl}", ob_r)
            w.data.transform(Matrix.Scale(2 * r, 4))
            if n.endswith("D"):  # las de la derecha, con la cara buena hacia fuera
                w.data.transform(Matrix.Rotation(math.radians(180), 4, "Z"))
            w.parent = piv
            objs.append(w)
    body.hide_set(True); rueda.hide_set(True)
    body.hide_render = rueda.hide_render = True
    # Motor: el chasis vibra (los pivotes de las ruedas no se animan: los gira el juego).
    act = bpy.data.actions.new("Motor"); act.use_fake_user = True
    chasis.animation_data_create(); chasis.animation_data.action = act
    n = FPS
    for f in range(n + 1):
        t = 0.0 if f == n else f / FPS
        w = 2 * math.pi
        chasis.location = (0, 0.002 * math.sin(w * 3 * t), 0.004 * abs(math.sin(w * 6 * t)))
        chasis.rotation_euler = (math.radians(0.35 * math.sin(w * 6 * t + 0.5)), math.radians(0.5 * math.sin(w * 3 * t)), 0)
        chasis.keyframe_insert("location", frame=f + 1)
        chasis.keyframe_insert("rotation_euler", frame=f + 1)
    RESUMEN.append(f"Tractor: chasis tris {tris(body)} -> {[tris(bpy.data.objects[f'Tractor_LOD{i}']) for i in range(3)]}, "
                   f"rueda {tris(rueda)} -> {[tris(bpy.data.objects[f'Rueda_TI_LOD{i}']) for i in range(3)]}")
    # Jerarquía de vacíos (sin esqueleto): con la conversión de ejes sólo en la raíz, Unity lo dejaba de pie. Se aplica
    # la transformación a los datos (bake_space_transform) para que llegue derecho.
    exportar(objs, P("Tractor", "Animados", "Tractor_anim.fbx"), aplicar=True)
    if VISTAS:
        sc = bpy.context.scene
        chasis.animation_data.action = None
        vista("Tractor", [o for o in objs if o.type == "MESH" and o.name.endswith("_LOD0")][:1])
        # montado: todas las piezas LOD0 juntas
        lod0 = [o for o in objs if o.type == "MESH" and o.name.endswith("_LOD0")]
        me = []
        dg = bpy.context.evaluated_depsgraph_get()
        tmp = []
        for o in lod0:
            m = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); m.transform(o.matrix_world)
            x = bpy.data.objects.new(o.name + "_m", m); bpy.context.scene.collection.objects.link(x)
            x.data.materials.clear(); x.data.materials.append(o.data.materials[0]); tmp.append(x)
        bpy.ops.object.select_all(action="DESELECT")
        for x in tmp: x.select_set(True)
        bpy.context.view_layer.objects.active = tmp[0]
        bpy.ops.object.join()
        junto = bpy.context.view_layer.objects.active
        vista("Tractor_montado", [junto])
        for ang, nm in ((90, "_lado"), (0, "_frente")):
            junto.rotation_euler.z = math.radians(ang)
            vista("Tractor_montado", [junto], extra=nm)
        bpy.data.objects.remove(junto)


# ------------------------------------------------------------------ árboles (0.9.5)

def perfil(co, bins=60):
    """Anchura (máximo de X e Y, percentiles 1-99) por franja de altura normalizada, relativa a la mayor."""
    H = co[:, 2].max()
    t = co[:, 2] / H
    an = np.zeros(bins)
    for b in range(bins):
        m = (t >= b / bins) & (t < (b + 1) / bins)
        if m.sum() > 5:
            an[b] = max(np.percentile(co[m, 0], 99) - np.percentile(co[m, 0], 1), np.percentile(co[m, 1], 99) - np.percentile(co[m, 1], 1))
    return an / max(an.max(), 1e-6)


def arbol(nombre, fbx, png, salida):
    """Árbol: el tronco es estrecho, así que TODO el doblez va en el tronco (franja de pesos desde el suelo hasta donde
    empieza la copa); la copa se mueve casi rígida encima (girar sólido no estira nada) y sólo un poco más arriba
    (banda ancha, ángulo pequeño). La base queda fija en el suelo."""
    nueva_escena()
    src = importar(fbx, png, nombre)
    co = coords(src)
    H = float(co[:, 2].max())
    an = perfil(co)
    bins = len(an)
    # Todos llevan una base de tierra con piedras y hierba (ancha, ~12 % de abajo): queda FIJA. El tronco empieza donde
    # la anchura cae (franja estrecha o sin vértices: el tronco es un cilindro largo) y la copa donde vuelve a abrirse.
    b0 = next((b for b in range(3, bins // 2) if an[b] < 0.35), int(bins * 0.12))
    b1 = next((b for b in range(b0 + 2, bins) if an[b] > 0.6), int(bins * 0.4))
    t0 = b0 / bins
    tc = float(np.clip(b1 / bins, t0 + 0.06, 0.7))
    print("PERFIL", nombre, " ".join(f"{x:.2f}" for x in an), f"base hasta {t0:.2f}, copa desde {tc:.2f}")
    arm = esqueleto(nombre, [("Raiz", None, (0, 0, 0), (0, 0, t0 * H)),
                             ("Tronco", "Raiz", (0, 0, t0 * H), (0, 0, tc * H)),
                             ("Copa", "Tronco", (0, 0, tc * H), (0, 0, H * 1.02))])

    def campos(o):
        t = coords(o)[:, 2] / H
        s1 = smooth(t0 - 0.01, tc + 0.04, t)
        s2 = smooth(tc - 0.05, 1.2, t)
        return {"Raiz": 1 - s1, "Tronco": np.clip(s1 - s2, 0, 1), "Copa": s2}

    lods = []
    for i, obj in enumerate([12000, 5000, 1800]):
        o = lod(src, f"{nombre}_LOD{i}", obj)
        pesar(o, arm, campos(o))
        lods.append(o)
    src.hide_render = True
    src.hide_set(True)

    def viento(t, T):
        return {"Tronco": (ondas(0.9, 0.0, T, t), 0, ondas(0.6, 1.2, T, t)),
                "Copa": (ondas(1.2, -0.8, T / 2, t, 0.25), 0, ondas(1.0, 0.5, T, t))}
    acts = [clip(arm, "Idle_Viento", 6.0, viento)]
    revisar(nombre, lods[0], arm, acts)
    RESUMEN.append(f"{nombre}: base hasta {t0:.2f}, copa desde {tc:.2f}, alto {H:.3f} (sin escala), ancho {tuple(round(float(x), 3) for x in (co.max(0) - co.min(0))[:2])}, "
                   f"tris original {tris(src)}, LODs {[tris(o) for o in lods]}")
    arm.animation_data.action = acts[0]
    exportar([arm] + lods, salida)
    vista(nombre, lods)
    vista(nombre, [lods[0]], arm, acts[0], frame=int(acts[0].frame_range[1] * 0.25), extra="_pose")
    if VISTAS:
        pinta_pesos(nombre, lods[0])


def g_arboles():
    for f in sorted(glob.glob(P("Arboles", "Árboles", "*.fbx"))):
        n = "".join(c for c in os.path.basename(f) if c.isdigit())
        if SOLO and n not in SOLO: continue
        png = P("Arboles", "Textura", f"ÁRBOL {n}.png")
        if not os.path.exists(png):
            print("SIN TEXTURA, fuera:", f); continue
        arbol(f"Arbol{n}", f, png, P("Arboles", "Animados", f"Arbol{n}_anim.fbx"))


# ------------------------------------------------------------------ estáticos

def estatico(nombre, fbx, png, salida, objetivos):
    nueva_escena()
    src = importar(fbx, png, nombre)
    lods = [lod(src, f"{nombre}_LOD{i}", obj) for i, obj in enumerate(objetivos)]
    src.hide_set(True); src.hide_render = True
    RESUMEN.append(f"{nombre}: tamaño {tuple(round(x, 3) for x in src.dimensions)}, tris {tris(src)} -> {[tris(o) for o in lods]}")
    exportar(lods, salida, anim=False)
    vista(nombre, lods)


def g_carretilla():
    estatico("Carretilla", P("Carretilla", "Carretilla_final.fbx"), P("Carretilla", "Carretilla-color.png"),
             P("Carretilla", "Animados", "Carretilla_LOD.fbx"), [4000, 1600, 600])


def g_nido():
    estatico("Nido", P("Nido", "Nido_final.fbx"), P("Nido", "Nido_color.png"), P("Nido", "Animados", "Nido_LOD.fbx"), [5000, 2000, 800])


# 0.9.5: props finales de Karol (cada uno en su carpeta <Nombre>/<Nombre>.fbx|png). Salida <Nombre>/Animados/<Nombre>_LOD.fbx
FINALES = {"Abrevadero": [6000, 2400, 900], "Candado": [3000, 1200, 500], "Escaleras_plataforma": [6000, 2400, 900],
           "Gallinero": [9000, 4000, 1900], "Nidos": [6000, 2400, 900], "Pozo": [8000, 3800, 2000],
           "Remolque": [8000, 3000, 1100], "Silo": [8000, 3200, 1700]}


# Piezas colgantes con Idle (bucle): (hueso, caja min, caja max, pivote, amplitud en grados, periodo s). La pieza son las islas
# de la malla que caben enteras en la caja (cubo + cuerda del pozo, farol del gallinero); se mueven rígidas alrededor del
# pivote (donde cuelgan), el resto queda fijo en "Raiz". Al ser islas sueltas no hay aristas que se estiren.
COLGANTES = {
    "Pozo": [("Cubo", (-0.175, -0.125, 0.18), (0.035, 0.095, 0.43), (-0.07, -0.013, 0.427), 3.0, 4.0)],
    "Gallinero": [("Farol", (0.16, -0.26, 0.31), (0.27, -0.155, 0.445), (0.212, -0.21, 0.442), 4.0, 3.0)],
}


def islas(o):
    bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table()
    lab = -np.ones(len(bm.verts), int); k = 0
    for v in bm.verts:
        if lab[v.index] >= 0:
            continue
        st = [v]
        while st:
            x = st.pop()
            if lab[x.index] >= 0:
                continue
            lab[x.index] = k
            st += [e.other_vert(x) for e in x.link_edges]
        k += 1
    bm.free()
    return lab


def colgante(nombre, fbx, png, salida, objetivos, piezas):
    nueva_escena()
    src = importar(fbx, png, nombre)
    huesos = [("Raiz", None, (0, 0, 0), (0, 0, 0.1))] + [(h, "Raiz", piv, (piv[0], piv[1], piv[2] + 0.05)) for h, _, _, piv, _, _ in piezas]
    arm = esqueleto(nombre, huesos)
    lods = []
    for i, obj in enumerate(objetivos):
        o = lod(src, f"{nombre}_LOD{i}", obj)
        co = coords(o); lab = islas(o)
        campos = {"Raiz": np.ones(len(co))}
        for h, lo, hi, _, _, _ in piezas:
            dentro = np.all((co >= np.array(lo) - 1e-4) & (co <= np.array(hi) + 1e-4), axis=1)
            w = np.zeros(len(co))
            for k in np.unique(lab[dentro]):
                if dentro[lab == k].all():
                    w[lab == k] = 1.0
            campos["Raiz"] = campos["Raiz"] - w
            campos[h] = w
            RESUMEN.append(f"{nombre}_LOD{i}/{h}: {int(w.sum())} vértices se mueven ({w.mean() * 100:.1f} %)")
            assert w.sum() > 20, f"{nombre}_LOD{i}: la pieza {h} se quedó sin vértices"
        campos["Raiz"] = np.clip(campos["Raiz"], 0, 1)
        pesar(o, arm, campos)
        lods.append(o)
    src.hide_set(True); src.hide_render = True

    def idle(t, T):
        pose = {}
        for j, (h, _, _, _, amp, per) in enumerate(piezas):
            w = 2 * math.pi / T
            # balanceo suave (adelante-atrás y un poco de lado), número entero de ciclos en el bucle
            pose[h] = (amp * math.sin(w * t + j), 0.0, amp * 0.45 * math.sin(2 * w * t + 0.7 + j))
        return pose
    T = piezas[0][5]
    act = clip(arm, "Idle", T, idle)
    revisar(nombre, lods[0], arm, [act])
    RESUMEN.append(f"{nombre}: tamaño {tuple(round(x, 3) for x in src.dimensions)}, tris {tris(src)} -> {[tris(o) for o in lods]}, Idle {T} s")
    exportar([arm] + lods, salida)
    vista(nombre, lods)
    vista(nombre, lods[:1], arm, act, frame=round(T * FPS / 4) + 1, extra="_idle")


def g_finales():
    for n, obj in FINALES.items():
        if SOLO and n not in SOLO:
            continue
        if n in COLGANTES:
            colgante(n, P(n, n + ".fbx"), P(n, n + ".png"), P(n, "Animados", n + "_anim.fbx"), obj, COLGANTES[n])
            vieja = P(n, "Animados", n + "_LOD.fbx")
            for f in (vieja, vieja[:-4] + ".blend"):
                if os.path.exists(f):
                    os.remove(f)
        else:
            estatico(n, P(n, n + ".fbx"), P(n, n + ".png"), P(n, "Animados", n + "_LOD.fbx"), obj)


# ------------------------------------------------------------------ 0.9.7: modelos nuevos del equipo

def estatico_centrado(nombre, fbx, png, salida, objetivos):
    """Como estatico() pero con el origen en el CENTRO de la caja (piezas que giran: aspas del molino)."""
    nueva_escena()
    src = importar(fbx, png, nombre)
    co = coords(src)
    src.data.transform(Matrix.Translation((0, 0, -(co[:, 2].min() + co[:, 2].max()) / 2)))
    lods = [lod(src, f"{nombre}_LOD{i}", obj) for i, obj in enumerate(objetivos)]
    src.hide_set(True); src.hide_render = True
    RESUMEN.append(f"{nombre} (centrado): tamaño {tuple(round(x, 3) for x in src.dimensions)}, tris {tris(src)} -> {[tris(o) for o in lods]}")
    exportar(lods, salida, anim=False)
    vista(nombre, lods)


def separar_pieza(nombre, pieza, fbx, png, caja_min, caja_max, pivote, salida_fija, salida_pieza, obj_fija, obj_pieza):
    """Separa las islas que caben enteras en la caja (coordenadas del FBX original) en una pieza aparte con el origen en
    el pivote (para que el juego la balancee); el resto queda como modelo fijo. Ambas en el mismo marco que importar()."""
    nueva_escena()
    co0 = None
    bpy.ops.import_scene.fbx(filepath=fbx)
    tmp = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
    tmp.data.transform(tmp.matrix_world)
    co0 = np.array([v.co[:] for v in tmp.data.vertices])
    lo0, hi0 = co0.min(0), co0.max(0)
    shift = np.array([-(lo0[0] + hi0[0]) / 2, -(lo0[1] + hi0[1]) / 2, -lo0[2]])
    for o in list(bpy.context.scene.objects):
        bpy.data.objects.remove(o)
    src = importar(fbx, png, nombre)
    bmn = np.array(caja_min) + shift; bmx = np.array(caja_max) + shift; piv = np.array(pivote) + shift
    co = coords(src)
    en = set()
    lab = islas(src)
    for k in range(int(lab.max()) + 1):
        ids = np.where(lab == k)[0]
        c = co[ids]
        if (c.min(0) >= bmn).all() and (c.max(0) <= bmx).all():
            en.update(int(i) for i in ids)
    print(f"SEPARAR {nombre}: {len(en)} vértices en la pieza")

    def copia(nm, quitar_en):
        o = src.copy(); o.data = src.data.copy(); o.name = o.data.name = nm
        bpy.context.scene.collection.objects.link(o)
        bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table()
        fuera = [v for v in bm.verts if (v.index in en) == quitar_en]
        bmesh.ops.delete(bm, geom=fuera, context="VERTS")
        bm.to_mesh(o.data); bm.free()
        return o
    fija = copia(nombre + "_src", True)
    pz = copia(pieza + "_src", False)
    pz.data.transform(Matrix.Translation((-piv[0], -piv[1], -piv[2])))
    src.hide_set(True); src.hide_render = True
    for o, nm, objs, out in ((fija, nombre, obj_fija, salida_fija), (pz, pieza, obj_pieza, salida_pieza)):
        lods = [lod(o, f"{nm}_LOD{i}", ob) for i, ob in enumerate(objs)]
        o.hide_set(True); o.hide_render = True
        RESUMEN.append(f"{nm}: tamaño {tuple(round(x, 3) for x in o.dimensions)}, tris {tris(o)} -> {[tris(x) for x in lods]}")
        exportar(lods, out, anim=False)
        for x in lods: x.hide_set(True); x.hide_render = True
    RESUMEN.append(f"{pieza}: pivote en el marco del juego {tuple(round(float(v), 4) for v in piv)}")


CARTELES = {  # clave: (fbx, png)
    "CartelAbeja": ("CARTEL ABEJA.fbx", "color_cartel_abeja.png"),
    "CartelCasa": ("CARTEL CASA.fbx", "color_cartel_Casa.png"),
    "CartelHongo": ("CARTEL HONGO.fbx", "Color_cartel_hongo.png"),
    "CartelPaloma": ("CARTEL PALOMA flag pole 3d model.fbx", "Color_cartel_paloma.png"),
    "CartelCuerda": ("cartel_cuerda.fbx", "color_cartel_cuerda.png"),
    "CartelFlechas": ("cartel_flechas.fbx", "color_cartel_flechas.png"),
    "CartelHoja": ("cartel_Hoja.fbx", "Color_cartel_Hoja.png"),
    "CartelPapeles": ("cartel_Papeles.fbx", "Color_cartel_papeles.png"),
    "CartelTablon": ("cartel_tablon.fbx", "color_cartel_madera.png"),
}


def g_nuevos():
    def quiere(n): return not SOLO or n in SOLO
    if quiere("Molino"):
        estatico("Molino", P("Molino", "Final Molino.fbx"), P("Molino", "color_molino_color.png"), P("Molino", "Animados", "Molino_LOD.fbx"), [9000, 3500, 1400])
    if quiere("MolinoAspas"):
        estatico_centrado("MolinoAspas", P("Molino", "Final astas molino.fbx"), P("Molino", "color_aspas.png"), P("Molino", "Animados", "MolinoAspas_LOD.fbx"), [3000, 1400, 600])
    if quiere("Campana"):
        # La campanita (cuerpo, badajo y gancho) cuelga del brazo: x > -0.16, z > 0.38 en el FBX original; cuelga del gancho.
        separar_pieza("Campana", "CampanaBadajo", P("Campana", "Final campana.fbx"), P("Campana", "color_Campana_color.png"),
                      (-0.16, -1.2, 0.38), (0.0, -1.0, 0.66), (-0.105, -1.1, 0.647),
                      P("Campana", "Animados", "Campana_LOD.fbx"), P("Campana", "Animados", "CampanaBadajo_LOD.fbx"), [5000, 2000, 800], [1500, 700, 300])
    if quiere("ColmenaAzul"):
        estatico("ColmenaAzul", P("Colmena", "Colmenas", "Final Colmena azul.fbx"), P("Colmena", "Colmenas", "color_2 colmena.png"), P("Colmena", "Animados", "ColmenaAzul_LOD.fbx"), [4000, 1800, 700])
    if quiere("ColmenaRoja"):
        estatico("ColmenaRoja", P("Colmena", "Colmenas", "FinalColmenaRoja.fbx"), P("Colmena", "Colmenas", "color_colmenaRoja.png"), P("Colmena", "Animados", "ColmenaRoja_LOD.fbx"), [4000, 1800, 700])
    for n in range(1, 7):
        if quiere(f"MaizSuelo{n}"):
            estatico(f"MaizSuelo{n}", P("Maiz de gallinas", "Maiz Gallinas", f"{n}_Maiz.fbx"), P("Maiz de gallinas", "Maiz Gallinas", f"color_{n}_Maiz Gallinas.png"),
                     P("Maiz de gallinas", "Animados", f"MaizSuelo{n}_LOD.fbx"), [1500, 700, 300])
    for k, (f, png) in CARTELES.items():
        if quiere(k):
            estatico(k, P("Carteles", "Carteles", f), P("Carteles", "Carteles", png), P("Carteles", "Animados", f"{k}_LOD.fbx"), [5000, 2000, 800])


# ------------------------------------------------------------------ 0.9.8: hierbas altas y setas (decoración)

def viento_hongo(t, T):
    """Las setas casi no se mueven: un vaivén blando del sombrero (cartoon), como si respiraran."""
    return {"Tallo_1": (ondas(0.35, 0.0, T, t), 0, ondas(0.25, 1.2, T, t)),
            "Tallo_2": (ondas(0.9, -0.6, T, t), 0, ondas(0.7, 0.5, T, t))}


def g_ambiente():
    for n in range(1, 10):
        f = P("Hierba alta", "Hierba alta", f"Planta {n}.fbx")
        png = P("Hierba alta", "Textura", f"planta {n}.png")
        if not os.path.exists(f) or (SOLO and f"HierbaAlta{n}" not in SOLO): continue
        if not os.path.exists(png):
            print("SIN TEXTURA, fuera:", f); continue
        planta(f"HierbaAlta{n}", f, png, P("Hierba alta", "Animados", f"HierbaAlta{n}_anim.fbx"), [0.05, 0.35, 0.65],
               [(0.03, 0.55), (0.22, 0.95), (0.45, 1.25)],
               [("Idle_Viento", 3.4, viento_maiz(1.5), True), ("Sacudida", 0.9, sacudida_maiz, False)], [4000, 1800, 900])
    for n in range(1, 10):
        f = P("Hongos", "Hongos", f"Hongo {n}.fbx")
        png = P("Hongos", "Textura", f"Hongo {n}.png")
        if not os.path.exists(f) or (SOLO and f"Hongo{n}" not in SOLO): continue
        if not os.path.exists(png):
            print("SIN TEXTURA, fuera:", f); continue
        planta(f"Hongo{n}", f, png, P("Hongos", "Animados", f"Hongo{n}_anim.fbx"), [0.0, 0.4],
               [(-0.05, 0.6), (0.3, 1.1)],
               [("Idle_Viento", 4.5, viento_hongo, True), ("Sacudida", 0.8, sacudida(2.0, 3.5), False)], [4000, 1800, 800])


# ------------------------------------------------------------------ 1.1.2: decoración del equipo (heno, canasta, huerta, materas)

# Altura (fracción del alto) del borde de cada maceta: por debajo queda fijo, por encima se mece.
BORDE_MATERA = {1: 0.50, 2: 0.50, 3: 0.45, 5: 0.55, 6: 0.45, 7: 0.55, 8: 0.50, 9: 0.55}
AMP_MATERA = {2: 0.75}  # la jardinera ancha: menos giro (el borde lejano se desplaza más por grado)


def escala_pose(fn, k):
    if k == 1.0:
        return fn
    def g(t, T):
        return {b: tuple(x * k for x in r) for b, r in fn(t, T).items()}
    return g


def g_decoracion():
    def quiere(n): return not SOLO or n in SOLO
    for n in range(1, 8):
        if quiere(f"Heno{n}"):
            estatico(f"Heno{n}", P("Heno", "Heno", f"Heno {n}.fbx"), P("Heno", "Textura", f"Heno {n}.png"),
                     P("Heno", "Animados", f"Heno{n}_LOD.fbx"), [5000, 2000, 800])
    if quiere("Canasta"):
        estatico("Canasta", P("Canasta", "Canasta.fbx"), P("Canasta", "Canasta Textura.png"), P("Canasta", "Animados", "Canasta_LOD.fbx"), [5000, 2000, 800])
    if quiere("Huerta"):
        estatico("Huerta", P("Huerta", "Huerta", "Huerta.fbx"), P("Huerta", "Textura", "Huerta Textura.png"), P("Huerta", "Animados", "Huerta_LOD.fbx"), [6000, 2400, 1000])
    for n, r in BORDE_MATERA.items():
        if not quiere(f"Matera{n}"):
            continue
        p2 = r + 0.3 * (1 - r)
        planta(f"Matera{n}", P("Materas", "Materas", f"Matera {n}.fbx"), P("Materas", "Textura", f"Matera {n}.png"),
               P("Materas", "Animados", f"Matera{n}_anim.fbx"), [r, p2], [(r - 0.03, p2), (p2 - 0.05, 1.08)],
               [("Idle_Viento", 4.0, escala_pose(viento_arbusto, AMP_MATERA.get(n, 1.0)), True),
                ("Sacudida", 0.9, escala_pose(sacudida(2.5, 4.0), AMP_MATERA.get(n, 1.0)), False)], [5000, 2000, 800])
    if quiere("Matera4"):
        # Cesta colgante: toda la pieza se balancea, rígida, alrededor del gancho (arriba en el centro).
        f = P("Materas", "Materas", "Matera 4.fbx")
        nueva_escena(); H = float(coords(importar(f, P("Materas", "Textura", "Matera 4.png"), "tmp"))[:, 2].max())
        colgante("Matera4", f, P("Materas", "Textura", "Matera 4.png"), P("Materas", "Animados", "Matera4_anim.fbx"), [5000, 2000, 800],
                 [("Cesta", (-5, -5, -1), (5, 5, H + 1), (0.0, 0.0, H * 0.97), 3.0, 4.0)])


# ------------------------------------------------------------------ 1.1.2: casa, árbol seco y bidones

def caja(fbx):
    """Caja (min, max) de la malla del FBX en coordenadas del mundo, sin recentrar."""
    antes = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=fbx)
    nuevos = [o for o in bpy.data.objects if o not in antes]
    co = np.concatenate([np.array([(o.matrix_world @ v.co)[:] for v in o.data.vertices]) for o in nuevos if o.type == "MESH"])
    for o in nuevos:
        bpy.data.objects.remove(o)
    return co.min(0), co.max(0)


def estatico_como(nombre, fbx, png, salida, objetivos, ref):
    """Como estatico() pero centrado con la caja de otro FBX (ref): dos estados del mismo edificio quedan superpuestos."""
    nueva_escena()
    lo_r, hi_r = caja(ref)
    lo_s, hi_s = caja(fbx)
    src = importar(fbx, png, nombre)
    d = Vector((((lo_s[0] + hi_s[0]) - (lo_r[0] + hi_r[0])) / 2, ((lo_s[1] + hi_s[1]) - (lo_r[1] + hi_r[1])) / 2, lo_s[2] - lo_r[2]))
    src.data.transform(Matrix.Translation(d))
    print(f"ALINEADO {nombre} con {os.path.basename(ref)}: desplazado {tuple(round(x, 4) for x in d)}")
    lods = [lod(src, f"{nombre}_LOD{i}", obj) for i, obj in enumerate(objetivos)]
    src.hide_set(True); src.hide_render = True
    RESUMEN.append(f"{nombre}: tamaño {tuple(round(x, 3) for x in src.dimensions)}, tris {tris(src)} -> {[tris(o) for o in lods]}")
    exportar(lods, salida, anim=False)
    vista(nombre, lods)


def hornear_desde(dst_fbx, src_fbx, src_png, out_png, lado=2048):
    """Textura para dst (con sus UV) proyectando el color de src (misma forma, otra malla) en Cycles."""
    nueva_escena()
    def cargar(fbx):
        antes = set(bpy.data.objects)
        bpy.ops.import_scene.fbx(filepath=fbx)
        ms = [o for o in bpy.data.objects if o not in antes and o.type == "MESH"]
        for o in [o for o in bpy.data.objects if o not in antes and o.type != "MESH"]:
            bpy.data.objects.remove(o)
        o = ms[0]
        o.data.transform(o.matrix_world); o.matrix_world = Matrix.Identity(4)
        return o
    dst, src = cargar(dst_fbx), cargar(src_fbx)
    ms = bpy.data.materials.new("src"); ms.use_nodes = True
    ti = ms.node_tree.nodes.new("ShaderNodeTexImage"); ti.image = bpy.data.images.load(src_png)
    ms.node_tree.links.new(ti.outputs["Color"], next(n for n in ms.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    src.data.materials.clear(); src.data.materials.append(ms)
    img = bpy.data.images.new("horneado", lado, lado)
    img.generated_color = (0.42, 0.27, 0.15, 1.0)     # madera: lo que no encuentre en la buena (astillas, huecos)
    md = bpy.data.materials.new("dst"); md.use_nodes = True
    nd = md.node_tree.nodes.new("ShaderNodeTexImage"); nd.image = img
    md.node_tree.nodes.active = nd
    dst.data.materials.clear(); dst.data.materials.append(md)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.samples = 4; sc.cycles.device = "CPU"
    bk = sc.render.bake
    bk.use_selected_to_active = True; bk.cage_extrusion = 0.01; bk.max_ray_distance = 0.06; bk.margin = 16
    bpy.ops.object.select_all(action="DESELECT")
    src.select_set(True); dst.select_set(True)
    bpy.context.view_layer.objects.active = dst
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"})
    img.filepath_raw = out_png; img.file_format = "PNG"; img.save()
    print("HORNEADO", out_png)


def g_granja():
    def quiere(n): return not SOLO or n in SOLO
    casa = P("Casa_del_granjero", "Casa_granjero.fbx")
    casa_png = P("Casa_del_granjero", "Color_casa_Granjero.png")          # (Casa_granjero.png no encaja con ninguna)
    rota = P("Casa_del_granjero", "Casa_granjero_dañada.fbx")
    rota_png = P("Casa_del_granjero", "Casa_granjero_dañada_provisional.png")
    if quiere("Casa"):
        estatico("Casa", casa, casa_png, P("Casa_del_granjero", "Animados", "Casa_LOD.fbx"), [9000, 4000, 1900])
    if quiere("CasaDanada"):
        if not os.path.exists(rota_png):
            hornear_desde(rota, casa, casa_png, rota_png)
        estatico_como("CasaDanada", rota, rota_png, P("Casa_del_granjero", "Animados", "CasaDanada_LOD.fbx"), [10000, 4500, 2000], casa)
    if quiere("ArbolSeco"):
        estatico("ArbolSeco", P("Arbol seco", "Arbol seco.fbx"), P("Arbol seco", "mesh-color.png"),
                 P("Arbol seco", "Animados", "ArbolSeco_LOD.fbx"), [8000, 3500, 1500])
    if quiere("Bidon"):
        # Un modelo y tres colores (part_006-color, (1), (2)): el juego pone la textura que toque a cada uno.
        estatico("Bidon", P("Bidones", "bidones.fbx"), P("Bidones", "part_006-color.png"), P("Bidones", "Animados", "Bidon_LOD.fbx"), [3000, 1200, 500])


# ------------------------------------------------------------------ 1.2: granero (puertas con bisagras) y madera

def puertas_granero(fbx, png_a, png_b, ref, salida):
    """Las dos hojas de la puerta del granero, con el centro de la caja del granero (ref) para ir encima de él en el juego.
    Hueso por hoja en su bisagra (borde exterior, abajo); se giran alrededor del eje vertical hacia fuera (-y)."""
    nueva_escena()
    lo_r, hi_r = caja(ref)
    antes = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=fbx)
    ms = sorted([o for o in bpy.data.objects if o not in antes and o.type == "MESH"], key=lambda o: o.name)
    for o in [o for o in bpy.data.objects if o not in antes and o.type != "MESH"]:
        bpy.data.objects.remove(o)
    t = Matrix.Translation((-(lo_r[0] + hi_r[0]) / 2, -(lo_r[1] + hi_r[1]) / 2, -lo_r[2]))
    hojas = []
    for o, png, letra in zip(ms, (png_a, png_b), "AB"):
        o.data.transform(t @ o.matrix_world); o.matrix_world = Matrix.Identity(4)
        o.name = o.data.name = f"Puerta{letra}"
        mat = bpy.data.materials.new(f"Puerta{letra}"); mat.use_nodes = True
        ti = mat.node_tree.nodes.new("ShaderNodeTexImage"); ti.image = bpy.data.images.load(png)
        mat.node_tree.links.new(ti.outputs["Color"], next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
        o.data.materials.clear(); o.data.materials.append(mat)
        hojas.append(o)
    # Cada hoja conserva su textura (A = Puerta_Granero_1, B = Puerta_Granero_2); la bisagra va en su borde exterior.
    pivs, signos = [], []
    for o in hojas:
        c = coords(o)
        izq = c[:, 0].mean() < 0
        pivs.append((float(c[:, 0].min() if izq else c[:, 0].max()), float(c[:, 1].mean()), float(c[:, 2].min())))
        signos.append(-1.0 if izq else 1.0)
    piv_a, piv_b = pivs
    print(f"BISAGRAS A {tuple(round(x, 3) for x in piv_a)} ({'izq' if signos[0] < 0 else 'der'})  B {tuple(round(x, 3) for x in piv_b)}")
    arm = esqueleto("GraneroPuertas", [("Raiz", None, (0, 0, 0), (0, 0, 0.1)),
                                       ("HojaA", "Raiz", piv_a, (piv_a[0], piv_a[1], piv_a[2] + 0.3)),
                                       ("HojaB", "Raiz", piv_b, (piv_b[0], piv_b[1], piv_b[2] + 0.3))])
    lods = []
    for o, h in zip(hojas, ("HojaA", "HojaB")):
        for i, obj in enumerate([1000, 500, 250]):
            l = lod(o, f"{o.name}_LOD{i}", obj)
            pesar(l, arm, {h: np.ones(len(l.data.vertices))})
            lods.append(l)
        o.hide_set(True); o.hide_render = True

    # hacia fuera: la hoja izquierda gira en -y del hueso, la derecha en +y (eje del hueso = vertical)
    sa, sb = signos
    def idle(t, T):
        w = 2 * math.pi / T
        a = 0.5 + 0.5 * math.sin(w * t)
        b = 0.5 + 0.5 * math.sin(w * t + 2.1)
        return {"HojaA": (0, 0.9 * a * sa, 0), "HojaB": (0, 0.9 * b * sb, 0)}

    def sacudida(t, T):
        k = math.exp(-3.0 * t) * abs(math.sin(math.pi * t / 0.55))
        k2 = math.exp(-3.0 * max(0.0, t - 0.06)) * abs(math.sin(math.pi * max(0.0, t - 0.06) / 0.55))
        return {"HojaA": (0, 38.0 * k * sa, 0), "HojaB": (0, 34.0 * k2 * sb, 0)}
    acts = [clip(arm, "Idle", 4.0, idle), clip(arm, "Sacudida", 1.4, sacudida, bucle=False)]
    revisar("GraneroPuertas", lods[0], arm, acts)
    RESUMEN.append(f"GraneroPuertas: bisagras A {tuple(round(x, 3) for x in piv_a)} B {tuple(round(x, 3) for x in piv_b)}, "
                   f"LODs {[tris(o) for o in lods]}, clips Idle 4 s, Sacudida 1,4 s")
    arm.animation_data.action = acts[0]
    exportar([arm] + lods, salida)
    vista("GraneroPuertas", lods[0::3], arm, acts[1], frame=8, extra="_abiertas")


def g_granero():
    def quiere(n): return not SOLO or n in SOLO
    cuerpo = P("Granero", "Granero_SP.fbx")
    if quiere("Granero"):
        estatico("Granero", cuerpo, P("Granero", "Granero-color.png"), P("Granero", "Animados", "Granero_LOD.fbx"), [9000, 4000, 1900])
    if quiere("GraneroPuertas"):
        puertas_granero(P("Granero", "Granero_Puertas.fbx"), P("Granero", "Puerta_Granero-color.png"),
                        P("Granero", "Puerta_Granero_2-color.png"), cuerpo, P("Granero", "Animados", "GraneroPuertas_anim.fbx"))


def g_madera():
    def quiere(n): return not SOLO or n in SOLO
    if quiere("Comedero"):
        estatico("Comedero", P("Comedero", "Comedero.fbx"), P("Comedero", "Textura comedero.png"), P("Comedero", "Animados", "Comedero_LOD.fbx"), [6000, 2400, 1000])
    for n in range(1, 6):
        if quiere(f"Madero{n}"):
            estatico(f"Madero{n}", P("Maderos", "Maderos", f"Madero {n}.fbx"), P("Maderos", "Textura", f"Madera {n}.png"),
                     P("Maderos", "Animados", f"Madero{n}_LOD.fbx"), [3000, 1200, 500] if n == 5 else [5000, 2000, 800])
    for n in range(1, 10):
        if quiere(f"Tocon{n}"):
            estatico(f"Tocon{n}", P("Tocones", f"{n}_tocon.fbx"), P("Tocones", f"Color-{n}_tocon.png"), P("Tocones", "Animados", f"Tocon{n}_LOD.fbx"), [1500, 700, 300])
        if quiere(f"Tronco{n}"):
            png = P("Troncos", f"Color-{n}_tronco.png")
            if not os.path.exists(png): png = P("Troncos", f"Color- {n}_tronco.png")
            estatico(f"Tronco{n}", P("Troncos", f"{n}_tronco.fbx"), png, P("Troncos", "Animados", f"Tronco{n}_LOD.fbx"), [2500, 1000, 400])
    for n in range(1, 8):
        if quiere(f"Barril{n}"):
            estatico(f"Barril{n}", P("barril", f"{n}_barril.fbx"), P("barril", f"Color-{n}_barril.png"), P("barril", "Animados", f"Barril{n}_LOD.fbx"), [3000, 1200, 500])


def g_municion():
    d = os.path.join(os.path.dirname(BASE), "Props de personaje y Gallinas")
    estatico("Municion", os.path.join(d, "Retopo", "Moniciones.fbx"), os.path.join(d, "Retopo", "Municion-color.png"),
             os.path.join(d, "Animados", "Municion_LOD.fbx"), [6000, 2400, 1000])


# ------------------------------------------------------------------ 1.3.1: fuente, banderín del nido y juncos (modo Clásico)

# Medidas de la fuente en metros de la malla (recentrada por importar()).
F_CENTRO = (0.0045, -0.0055)
F_AGUA = (0.196, 0.487)     # altura de los discos de agua del pilón y de la copa


def fuente_sin_agua(o):
    """Borra los dos discos de agua pintada. Tapaban dos huecos: la base de la columna acaba en astillas (se cambia por un
    pedestal) y la copa no tiene fondo (se le pone uno). Las piezas nuevas usan el color de piedra del suelo del pilón."""
    bm = bmesh.new(); bm.from_mesh(o.data)
    uvl = bm.loops.layers.uv.active
    agua = [f for f in bm.faces if abs(f.normal.z) > 0.95 and any(all(abs(v.co.z - z) < 0.002 for v in f.verts) for z in F_AGUA)]
    assert 40 <= len(agua) <= 60, f"fuente: {len(agua)} caras de agua (se esperaban 49)"
    suelo = max((f for f in bm.faces if all(abs(v.co.z - 0.01) < 0.002 for v in f.verts)), key=lambda f: f.calc_area())
    uv = sum((l[uvl].uv for l in suelo.loops), Vector((0, 0))) / len(suelo.loops)
    def eje(v): return math.hypot(v.co.x - F_CENTRO[0], v.co.y - F_CENTRO[1])
    # astillas: lo que hay bajo la base de la columna, entre el suelo y la línea del agua
    ast = [f for f in bm.faces if all(eje(v) < 0.14 and v.co.z < 0.189 for v in f.verts) and not all(v.co.z < 0.013 for v in f.verts)]
    bmesh.ops.delete(bm, geom=list(set(agua + ast)), context="FACES")
    viejas = set(bm.faces)
    for r1, r2, z0, z1 in ((0.112, 0.100, 0.006, 0.192), (0.160, 0.178, 0.378, 0.432)):
        bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=r1, radius2=r2, depth=z1 - z0,
                              matrix=Matrix.Translation((F_CENTRO[0], F_CENTRO[1], (z0 + z1) / 2)))
    for f in bm.faces:
        if f not in viejas:
            f.smooth = abs(f.normal.z) < 0.5
            for l in f.loops:
                l[uvl].uv = uv
    bm.to_mesh(o.data); bm.free()
    RESUMEN.append(f"Fuente: quitadas {len(agua)} caras de agua y {len(ast)} astillas")


def g_fuente():
    nueva_escena()
    src = importar(P("Fuente", "Fuente.fbx"), P("Fuente", "Fuente-color.png"), "Fuente")
    fuente_sin_agua(src)
    exportar([src], P("Fuente", "Fuente_sin_agua.fbx"), anim=False)
    lods = [lod(src, f"Fuente_LOD{i}", obj) for i, obj in enumerate([8000, 3200, 1300])]
    src.hide_set(True); src.hide_render = True
    RESUMEN.append(f"Fuente: tamaño {tuple(round(x, 3) for x in src.dimensions)}, tris {tris(src)} -> {[tris(o) for o in lods]}")
    exportar(lods, P("Fuente", "Animados", "Fuente_LOD.fbx"), anim=False)
    vista("Fuente", lods)


def banderin(objetivos):
    """Palo, travesaño, cuerdas y piedras fijos. La tela va atada arriba (travesaño) y a la izquierda (palo): los pesos crecen
    con la distancia a esos dos lados, así la esquina libre es la que más ondea. La pluma cuelga de su cuerda."""
    nueva_escena()
    src = importar(P("Banderin", "Banderin.fbx"), P("Banderin", "Banderin-color.png"), "Banderin")
    arm = esqueleto("Banderin", [
        ("Raiz", None, (-0.17, 0, 0), (-0.17, 0, 0.3)),
        ("Tela_1", "Raiz", (0.02, -0.035, 0.83), (0.02, -0.035, 0.88)),
        ("Tela_2", "Tela_1", (0.08, -0.035, 0.72), (0.08, -0.035, 0.77)),
        ("Tela_3", "Tela_2", (0.20, -0.035, 0.64), (0.20, -0.035, 0.69)),
        ("Pluma", "Raiz", (-0.262, -0.02, 0.775), (-0.262, -0.02, 0.825))])
    lods = []
    for i, obj in enumerate(objetivos):
        o = lod(src, f"Banderin_LOD{i}", obj)
        co = coords(o); lab = islas(o)
        x, z = co[:, 0], co[:, 2]
        tela = lab == lab[int(np.argmax(np.where((z > 0.45) & (z < 0.65), x, -9)))]
        assert 0.05 < tela.mean() < 0.5, f"tela: {tela.mean():.2f} de los vértices"
        dv = 0.815 + 0.28 * x - z                  # distancia al travesaño (inclinado)
        dh = x + 0.165                             # distancia al palo
        s1 = smooth(0.0, 0.30, dv) * smooth(0.0, 0.34, dh) * tela
        q = 0.75 * dv + 0.65 * dh                  # hacia la esquina libre
        s2 = s1 * smooth(0.10, 0.45, q)
        s3 = s2 * smooth(0.28, 0.62, q)
        borde = np.interp(z, [0.40, 0.43, 0.49, 0.55, 0.61, 0.70, 0.73, 0.78], [-0.295, -0.29, -0.258, -0.246, -0.25, -0.259, -0.254, -0.25])
        pl = (1 - smooth(0.715, 0.772, z)) * ((x < borde) & (z > 0.42) & ~tela)
        pesar(o, arm, {"Raiz": 1 - s1 - pl, "Tela_1": s1 - s2, "Tela_2": s2 - s3, "Tela_3": s3, "Pluma": pl})
        RESUMEN.append(f"Banderin_LOD{i}: tela {int(tela.sum())} vértices, pluma {int((pl > 0.5).sum())}")
        assert (pl > 0.5).sum() > 15
        lods.append(o)
    src.hide_set(True); src.hide_render = True

    def idle(t, T):
        # onda que viaja del palo a la punta (cada hueso con retraso); el viento empuja siempre un poco hacia el mismo lado
        # (huesos verticales: rx = adelante/atrás alrededor del travesaño, ry = giro sobre la vertical, como una bandera)
        return {"Tela_1": (3.0 + ondas(5.0, 0.0, T / 2, t), ondas(2.5, 0.5, T / 2, t), 0),
                "Tela_2": (2.0 + ondas(5.5, -1.1, T / 2, t), ondas(6.0, -0.9, T / 2, t), 0),
                "Tela_3": (ondas(6.0, -2.2, T / 2, t), ondas(10.0, -2.0, T / 2, t), 0),
                "Pluma": (2.0 + ondas(5.0, -0.6, T / 2, t), 0, 0)}
    act = clip(arm, "Idle", 4.0, idle)
    revisar("Banderin", lods[0], arm, [act], topes=(0.10, 0.16))   # es tela: cede más que una planta o una tabla
    RESUMEN.append(f"Banderin: tamaño {tuple(round(x, 3) for x in src.dimensions)}, tris {tris(src)} -> {[tris(o) for o in lods]}, Idle 4 s")
    exportar([arm] + lods, P("Banderin", "Animados", "Banderin_anim.fbx"))
    vista("Banderin", lods)
    for f in (1, 11, 21, 31, 41, 51):
        vista("Banderin", lods[:1], arm, act, frame=f, extra=f"_f{f:02d}")


def g_clasico():
    def quiere(n): return not SOLO or n in SOLO
    if quiere("Fuente"):
        g_fuente()
    if quiere("Banderin"):
        banderin([5000, 2000, 800])
    for n in range(1, 5):  # el 2 llegó con la malla del 3 repetida: entra solo en cuanto esté "Junco 2.fbx"
        f, png = P("Juncos", f"Junco {n}.fbx"), P("Juncos", "Texturas", f"Junco {n}.png")
        if not quiere(f"Junco{n}") or not (os.path.exists(f) and os.path.exists(png)):
            continue
        planta(f"Junco{n}", f, png, P("Juncos", "Animados", f"Junco{n}_anim.fbx"), [0.08, 0.38, 0.68],
               [(0.05, 0.6), (0.25, 0.98), (0.48, 1.25)],
               [("Idle_Viento", 3.8, viento_maiz(1.3 if n == 1 else 1.5), True), ("Sacudida", 0.9, sacudida_maiz, False)], [4500, 2000, 900])


# ------------------------------------------------------------------ 1.3.1: abeja (rig y vuelo) y puente del río

def abeja(objetivos):
    """La cara queda mirando a -Y (adelante en Unity). Alas, antenas y bolitas son piezas sueltas: cada una sigue a un hueso sin
    deformarse. El cuerpo y las patas son una sola malla: el abdomen se dobla con pesos suaves y cada pata tiene su hueso.
    Huesos verticales: rx = cabeceo (+ = morro abajo), ry = giro, rz = balanceo hacia los lados."""
    nueva_escena()
    src = importar(P("Puente_Abeja", "Abeja.fbx"), P("Puente_Abeja", "Abeja-color.png"), "Abeja")
    bpy.context.scene.render.fps = FPS; bpy.context.scene.render.fps_base = 1.0   # el importador de FBX pone 24
    src.data.transform(Matrix.Rotation(math.radians(90), 4, "Z"))
    co = coords(src)
    pie = co[co[:, 2] < 0.04]
    pies = {}
    for n, sx, sy in (("DI", 1, -1), ("DD", -1, -1), ("TI", 1, 1), ("TD", -1, 1)):   # Delantera/Trasera, Izquierda/Derecha de la abeja
        corte = float((pie[:, 1].min() + pie[:, 1].max()) / 2)
        q = pie[(np.sign(pie[:, 0]) == sx) & (np.sign(pie[:, 1] - corte) == sy)]
        assert len(q) > 10, f"pata {n}: {len(q)} vértices"
        pies[n] = (float(q[:, 0].mean()), float(q[:, 1].mean()))
    li = islas(src)
    def caja(sel): c = co[sel]; return c.min(0), c.max(0)
    piezas = []
    for k in set(li.tolist()):
        sel = li == k
        lo, hi = caja(sel); piezas.append((k, int(sel.sum()), lo, hi))
    ala = {s_: next(x for x in piezas if x[3][2] > 0.93 and np.sign(x[2][0] + x[3][0]) == s_) for s_ in (1, -1)}
    def bisagra(x):   # centro del borde de abajo del ala
        c = co[li == x[0]]; b = c[c[:, 2] < c[:, 2].min() + 0.05]; return b.mean(0)
    huesos = [("Raiz", None, (0, 0, 0), (0, 0, 0.1)), ("Cuerpo", "Raiz", (0, -0.02, 0.33), (0, -0.02, 0.43)),
              ("Abdomen", "Cuerpo", (0, 0.12, 0.33), (0, 0.12, 0.43))]
    for s_, n in ((1, "I"), (-1, "D")):
        b = bisagra(ala[s_]); huesos.append((f"Ala_{n}", "Cuerpo", tuple(b), (b[0], b[1], b[2] + 0.1)))
        tallo = next(x for x in piezas if 0.58 < x[2][2] < 0.62 and x[3][2] < 0.83 and np.sign(x[2][0] + x[3][0]) == s_)
        c = co[li == tallo[0]]; b = c[c[:, 2] < c[:, 2].min() + 0.04].mean(0)
        huesos.append((f"Antena_{n}", "Cuerpo", tuple(b), (b[0], b[1], b[2] + 0.1)))
    for n, (x, y) in pies.items():
        huesos.append((f"Pata_{n}", "Cuerpo", (x * 0.92, y, 0.12), (x * 0.92, y, 0.22)))
    arm = esqueleto("Abeja", huesos)

    def campos(o):
        c = coords(o); l = islas(o); n = len(c)
        W = {h[0]: np.zeros(n) for h in huesos}
        for k in set(l.tolist()):
            sel = l == k; lo, hi = c[sel].min(0), c[sel].max(0); lado = "I" if lo[0] + hi[0] > 0 else "D"
            if lo[2] > 0.45 and hi[2] > 0.92: W[f"Ala_{lado}"][sel] = 1
            elif lo[2] > 0.55: W[f"Antena_{lado}"][sel] = 1
            elif lo[2] > 0.25: W["Cuerpo"][sel] = 1                         # ojos y mofletes
            else:
                q = c[sel]; ab = smooth(-0.04, 0.46, q[:, 1])
                resto = np.ones(len(q))
                for m, (x, y) in pies.items():
                    d = np.hypot(q[:, 0] - x, q[:, 1] - y)
                    w = (1 - smooth(0.06, 0.20, d)) * (1 - smooth(0.03, 0.24, q[:, 2]))
                    W[f"Pata_{m}"][sel] = w; resto -= w
                resto = np.clip(resto, 0, 1)
                W["Abdomen"][sel] = ab * resto; W["Cuerpo"][sel] = (1 - ab) * resto
        return W
    lods = []
    for i, obj in enumerate(objetivos):
        o = lod(src, f"Abeja_LOD{i}", obj); pesar(o, arm, campos(o)); lods.append(o)
    src.hide_set(True); src.hide_render = True

    def alas(t, hz, cerrado, abierto, desfase=0.0):
        k = 0.5 - 0.5 * math.cos(2 * math.pi * (hz * t) + desfase)
        a = cerrado + (abierto - cerrado) * k
        giro = 10 * math.sin(2 * math.pi * hz * t + desfase)                 # el ala se tuerce al bajar, como un remo
        return {"Ala_I": (giro, 0, -a), "Ala_D": (giro, 0, a)}

    def patas(t, T, base, amp):
        w = 2 * math.pi / T
        return {f"Pata_{n}": (base + amp * math.sin(w * t + f), 0, 0) for n, f in (("DI", 0.0), ("DD", 0.7), ("TI", -0.9), ("TD", -0.2))}

    def vuelo(t, T):          # en el sitio: sube y baja, mece el abdomen
        w = 2 * math.pi / T
        r = alas(t, 7.5, 2, 62)
        r.update(patas(t, T, 3, 4))
        r["Cuerpo"] = ((3 + 3 * math.sin(w * t + 0.5), 0, 2.5 * math.sin(w * t)), (0, 0.035 * math.sin(2 * w * t), 0))
        r["Abdomen"] = (-4 + 5 * math.sin(2 * w * t - 0.9), 3 * math.sin(w * t - 0.6), 0)
        for n, f in (("I", 0.0), ("D", 0.5)): r[f"Antena_{n}"] = (6 * math.sin(2 * w * t - 1.2 + f), 0, 3 * math.sin(w * t + f))
        return r

    def avance(t, T):         # inclinada hacia delante, patas y antenas hacia atrás
        w = 2 * math.pi / T
        r = alas(t, 7.5, 5, 66)
        r.update(patas(t, T, -8, 2.5))
        r["Cuerpo"] = ((15 + 1.5 * math.sin(2 * w * t), 0, 2 * math.sin(w * t)), (0, 0.012 * math.sin(2 * w * t), 0))
        r["Abdomen"] = (-5 + 3 * math.sin(2 * w * t - 0.8), 0, 0)
        for n, f in (("I", 0.0), ("D", 0.4)): r[f"Antena_{n}"] = (-14 + 3 * math.sin(2 * w * t + f), 0, 0)
        return r

    def posada(t, T):         # bebe de la flor: baja el morro dos veces; las alas descansan y dan una sacudida corta
        w = 2 * math.pi / T
        bebe = smooth(0.1, 0.22, t / T) * (1 - smooth(0.42, 0.52, t / T)); bebe = float(bebe)
        e = float(smooth(0.66, 0.70, t / T) * (1 - smooth(0.80, 0.86, t / T)))
        a = 5 + 3 * math.sin(w * t) + e * (22 - 22 * math.cos(2 * math.pi * 7.5 * t))
        r = {"Ala_I": (0, 0, -a), "Ala_D": (0, 0, a)}
        r["Cuerpo"] = ((8 * bebe + 2 * bebe * math.sin(6 * w * t), 0, 0), (0, 0, 0))
        r["Abdomen"] = (-5 * bebe + 3.5 * math.sin(4 * w * t), 4 * math.sin(w * t), 0)
        for n, f in (("I", 0.0), ("D", 0.9)): r[f"Antena_{n}"] = (12 * bebe + 5 * math.sin(3 * w * t + f), 0, 3 * math.sin(2 * w * t + f))
        for n in ("DI", "DD", "TI", "TD"): r[f"Pata_{n}"] = (-6 * bebe, 0, 0)  # los pies siguen en la flor
        return r

    def enfado(t, T):         # zumba de lado a lado con el aguijón hacia delante
        w = 2 * math.pi / T
        r = alas(t, 7.5, 0, 70)
        r.update(patas(t, T / 2, 2, 4))
        r["Cuerpo"] = ((-12 + 4 * math.sin(2 * w * t), 9 * math.sin(2 * w * t), 8 * math.sin(2 * w * t + 0.6)), (0.03 * math.sin(2 * w * t), 0.02 * math.sin(4 * w * t), 0))
        r["Abdomen"] = (-5 + 2 * math.sin(4 * w * t), -2 * math.sin(2 * w * t), 0)
        for n, f in (("I", 0.0), ("D", 0.3)): r[f"Antena_{n}"] = (16 + 4 * math.sin(4 * w * t + f), 0, 0)
        return r
    acts = [clip(arm, "Vuelo", 2.0, vuelo), clip(arm, "Avance", 0.8, avance), clip(arm, "Posada", 4.0, posada), clip(arm, "Enfado", 1.2, enfado)]
    revisar("Abeja", lods[0], arm, acts, topes=(0.14, 0.24))   # cuerpo blando de plastilina: el abdomen cede en el pliegue
    RESUMEN.append(f"Abeja: tris {tris(src)} -> {[tris(o) for o in lods]}, patas {pies}")
    arm.animation_data.action = acts[0]
    exportar([arm] + lods, P("Puente_Abeja", "Animados", "Abeja_anim.fbx"))
    vista("Abeja", lods, arm, acts[0], frame=1)
    for a_ in acts:
        for f in (1, 3, 5, 12, 20):
            vista("Abeja", lods[:1], arm, a_, frame=min(f, int(a_.frame_range[1])), extra=f"_{a_.name}_{f:02d}")


def g_puenteabeja():
    def quiere(n): return not SOLO or n in SOLO
    if quiere("Abeja"):
        abeja([3200, 1500, 800])
    if quiere("Puente"):
        estatico("Puente", P("Puente_Abeja", "Puente.fbx"), P("Puente_Abeja", "Puente-color.png"), P("Puente_Abeja", "Animados", "Puente_LOD.fbx"), [9000, 4400, 2600])


# ------------------------------------------------------------------ trampa del gavilán (armada y saltada)

def _trampa(n, centro, giro=0.0):
    """Importa la trampa n con el centro del aro en el origen (y girada, para que la estaca de las dos caiga en el mismo sitio)."""
    nueva_escena()
    bpy.context.scene.render.fps = FPS; bpy.context.scene.render.fps_base = 1.0
    src = importar(P("Trampa_Gavilan", f"Trampa_{n}.fbx"), P("Trampa_Gavilan", f"Trampa_{n}-color.png"), f"Trampa{n}")
    bpy.context.scene.render.fps = FPS; bpy.context.scene.render.fps_base = 1.0   # el importador de FBX pone 24
    co = coords(src); lab = islas(src)
    aro = co[lab == np.bincount(lab).argmax()]
    c = (aro.min(0) + aro.max(0)) / 2
    src.data.transform(Matrix.Rotation(giro, 4, "Z") @ Matrix.Translation((-c[0], -c[1], 0)))
    return src


def _mundo(arm, hueso, R, t):
    """Giro y traslación en ejes del mundo (alrededor de la cabeza del hueso) -> los del hueso."""
    B = arm.data.bones[hueso].matrix_local.to_3x3()
    e = (B.transposed() @ R @ B).to_euler("XYZ"); l = B.transposed() @ Vector(t)
    return (tuple(math.degrees(x) for x in e), tuple(l))


def trampa_armada(objetivos):
    src = _trampa(1, None)
    co = coords(src); z = co[:, 2]
    lab = islas(src); est = lab == lab[int(z.argmax())]           # estaca + pluma son una sola malla
    q = co[est]
    # dónde acaba la madera: la estaca es ancha y el cañón de la pluma muy fino
    anchos = [(a, np.ptp(q[(q[:, 2] >= a) & (q[:, 2] < a + 0.015)][:, 0]) if ((q[:, 2] >= a) & (q[:, 2] < a + 0.015)).any() else 9) for a in np.arange(0.2, 0.42, 0.005)]
    z0 = float(min(anchos, key=lambda t: t[1])[0]); top = float(z.max()); eje = q[(q[:, 2] > z0 - 0.01) & (q[:, 2] < z0 + 0.02)].mean(0)
    arm = esqueleto("TrampaArmada", [("Raiz", None, (0, 0, 0), (0, 0, 0.1)),
                                     ("Pluma_1", "Raiz", (eje[0], eje[1], z0), (eje[0], eje[1], z0 + 0.06)),
                                     ("Pluma_2", "Pluma_1", (eje[0], eje[1], z0 + 0.5 * (top - z0)), (eje[0], eje[1], z0 + 0.5 * (top - z0) + 0.06))])
    lods = []
    for i, obj in enumerate(objetivos):
        o = lod(src, f"TrampaArmada_LOD{i}", obj); c = coords(o); l = islas(o)
        e = np.hypot(c[:, 0] - eje[0], c[:, 1] - eje[1]) < 0.14
        a = smooth(z0 - 0.005, z0 + 0.10, c[:, 2]) * e
        b = a * smooth(z0 + 0.12, top - 0.02, c[:, 2])
        pesar(o, arm, {"Raiz": 1 - a, "Pluma_1": a - b, "Pluma_2": b}); lods.append(o)
    src.hide_set(True); src.hide_render = True

    def idle(t, T):
        return {"Pluma_1": (2 + ondas(4.0, 0.0, T / 2, t), ondas(3.0, 0.6, T, t), ondas(5.0, 0.4, T / 2, t)),
                "Pluma_2": (ondas(5.0, -0.9, T / 2, t), ondas(5.0, -0.4, T, t), ondas(6.0, -0.6, T / 2, t))}
    act = clip(arm, "Idle", 4.0, idle)
    revisar("TrampaArmada", lods[0], arm, [act], topes=(0.12, 0.2))
    RESUMEN.append(f"TrampaArmada: pluma desde z={z0:.3f}, estaca en {eje.round(3)}, tris {tris(src)} -> {[tris(o) for o in lods]}, Idle 4 s")
    exportar([arm] + lods, P("Trampa_Gavilan", "Animados", "TrampaArmada_anim.fbx"))
    vista("TrampaArmada", lods)
    for f in (1, 16, 31, 46):
        vista("TrampaArmada", lods[:1], arm, act, frame=f, extra=f"_f{f:02d}")
    return math.atan2(eje[1], eje[0])


def trampa_saltada(objetivos, rumbo):
    """El modelo viene congelado en el aire (estaca y tres palitos volando). Clip "Salta": la estaca sale de su tocón de un
    tirón, los palitos vuelan por donde los puso el modelo, caen, y al final todo queda apoyado en el suelo."""
    def piezas(o):
        c = coords(o); l = islas(o); G = {}
        for k in set(l.tolist()):
            m = l == k; lo, hi = c[m].min(0), c[m].max(0); G[k] = (m, lo, hi)
        return c, G
    src = _trampa(2, None)
    c, G = piezas(src)
    tocon = next(v for v in G.values() if np.ptp(c[v[0]][:, 0]) < 0.1 and v[1][1] > 0.2 and v[2][2] < 0.2)
    s = c[tocon[0]].mean(0)
    giro = rumbo - math.atan2(s[1], s[0])
    src = _trampa(2, None, giro)
    c, G = piezas(src)
    def en(v): return Vector(v)
    tocon = min(G.values(), key=lambda v: np.linalg.norm(((v[1] + v[2]) / 2)[:2] - np.array([math.cos(rumbo), math.sin(rumbo)]) * 0.35) + (9 if v[2][2] > 0.2 or np.ptp(c[v[0]][:, 0]) > 0.2 else 0))
    S = c[tocon[0]].mean(0); S[2] = tocon[2][2] - 0.012                                    # encima del tocón
    sueltos = [v for v in G.values() if v[1][2] > 0.025 and np.hypot(*((v[1] + v[2]) / 2)[:2]) > 0.42]
    assert len(sueltos) == 3, f"palitos: {len(sueltos)}"
    R_aro = 0.36
    maderas = [v for v in G.values() if v[1][2] > 0.2 and v[2][2] < 0.6 and np.ptp(c[v[0]][:, 2]) > 0.25]
    assert len(maderas) == 1, f"estaca: {len(maderas)}"
    E = c[maderas[0][0]]
    L = E[E[:, 2] < E[:, 2].min() + 0.03].mean(0); H = E[E[:, 2] > E[:, 2].max() - 0.03].mean(0); ejeE = Vector(H - L).normalized()
    zp = max(v[2][2] for v in G.values())
    pluma = next(v for v in G.values() if v[2][2] == zp); pb = c[pluma[0]]; pb = pb[pb[:, 2] < pb[:, 2].min() + 0.03].mean(0)
    soga = next(v for v in G.values() if v[1][2] < 0.01 and v[2][2] > 0.4); sg = c[soga[0]]; nudo = sg[(sg[:, 2] > 0.12) & (sg[:, 2] < 0.2)].mean(0)
    cent = [c[v[0]].mean(0) for v in sueltos]
    up = np.array([0, 0, 0.05])
    arm = esqueleto("TrampaSaltada", [("Raiz", None, (0, 0, 0), (0, 0, 0.1)), ("Estaca", "Raiz", L, L + up), ("Pluma", "Estaca", pb, pb + up), ("Soga", "Raiz", nudo, nudo + up)]
                    + [(f"Palo_{i + 1}", "Raiz", q, q + up) for i, q in enumerate(cent)])
    lods = []
    for i, obj in enumerate(objetivos):
        o = lod(src, f"TrampaSaltada_LOD{i}", obj); k, g = piezas(o); W = {n: np.zeros(len(k)) for n in ("Raiz", "Estaca", "Pluma", "Soga", "Palo_1", "Palo_2", "Palo_3")}
        for m, lo, hi in g.values():
            q = (lo + hi) / 2; d = [np.linalg.norm(q - x) for x in cent]
            if min(d) < 0.09 and lo[2] > 0.02: W[f"Palo_{int(np.argmin(d)) + 1}"][m] = 1
            elif hi[2] > 0.4 and lo[2] < 0.05:                                             # la soga: abajo va suelta, arriba atada
                a = smooth(0.17, 0.40, k[m][:, 2]); W["Estaca"][m] = a; W["Soga"][m] = 1 - a
            elif hi[2] > zp - 0.05: W["Pluma"][m] = smooth(pb[2], pb[2] + 0.06, k[m][:, 2]); W["Estaca"][m] = 1 - W["Pluma"][m]
            elif lo[2] > 0.2: W["Estaca"][m] = 1
            else: W["Raiz"][m] = 1
        pesar(o, arm, W); lods.append(o)
    src.hide_set(True); src.hide_render = True

    I3 = Matrix.Identity(3)
    recta = ejeE.rotation_difference(Vector((0, 0, 1))).to_matrix()                        # estaca de pie, como en la armada
    reposo = []                                                                             # cada palito, tumbado y tocando el suelo
    for i, v in enumerate(sueltos):
        q = c[v[0]] - cent[i]; a = Vector(np.linalg.svd(q, full_matrices=False)[2][0]); h = Vector((a.x, a.y, 0)).normalized()
        R = a.rotation_difference(h).to_matrix(); bajo = min((R @ Vector(x)).z for x in q)
        fuera = Vector((cent[i][0], cent[i][1], 0)).normalized()
        reposo.append((R, Vector((fuera.x * 0.05, fuera.y * 0.05, -bajo - cent[i][2] + 0.002)), fuera))

    def mezcla(A, B, k):
        return A.to_quaternion().slerp(B.to_quaternion(), k).to_matrix()

    def salta(t, T):
        r = {}
        pie = Vector(S - L)                                                                 # de donde la puso el modelo al tocón
        if t < 0.1:
            k = float(smooth(0, 0.1, t)); R, d = mezcla(recta, I3, k), pie * (1 - k)
        else:
            k = float(np.clip((t - 0.13) / 0.2, 0, 1)) ** 2                                 # cae (acelerando)
            R, d = I3, pie * k
            if t > 0.33:
                w = 9 * math.exp(-6 * (t - 0.33)) * math.cos(22 * (t - 0.33)) - 9 * math.exp(-40 * (t - 0.33))
                lado = Vector((0, 0, 1)).cross(Vector((S[0], S[1], 0)).normalized())
                R = Matrix.Rotation(math.radians(w), 3, lado)
        r["Estaca"] = _mundo(arm, "Estaca", R, d)
        lat = 22 * math.exp(-4 * t) * math.sin(17 * t)                                      # la pluma azota
        r["Pluma"] = (lat, lat * 0.5, 0)
        tiron = math.sin(min(t / 0.3, 1) * math.pi) * 0.07                                  # el lazo pega un tirón y vuelve al suelo
        k = float(smooth(0.1, 0.35, t))
        r["Soga"] = _mundo(arm, "Soga", Matrix.Rotation(math.radians(10 * math.exp(-5 * t) * math.sin(20 * t)), 3, "Z"), (pie.x * 0.45 * k, pie.y * 0.45 * k, tiron))
        for i, (Rf, df, fuera) in enumerate(reposo):
            t0, t1 = 0.0, 0.46 + 0.05 * i                                                   # sale del aro, pasa por donde está el modelo y cae
            ini = fuera * R_aro - Vector((cent[i][0], cent[i][1], 0)); z0 = 0.06 - cent[i][2]
            if t < t1:
                u = t / t1; h = ini.lerp(Vector((df.x, df.y, 0)), u)
                zz = z0 + (df.z - z0) * u + 4 * (0.30 + 0.04 * i) * u * (1 - u)
                ax = Vector((-fuera.y, fuera.x, 0.4 * (i - 1))).normalized()
                R = Matrix.Rotation(math.radians(360 * (1 - u)), 3, ax) @ Rf
            else:
                v = t - t1; h = Vector((df.x, df.y, 0)) + fuera * 0.03 * min(v / 0.15, 1)
                zz = df.z + (4 * 0.035 * (v / 0.15) * (1 - v / 0.15) if v < 0.15 else 0)    # un botecito
                R = Rf
            r[f"Palo_{i + 1}"] = _mundo(arm, f"Palo_{i + 1}", R, (h.x, h.y, zz))
        return r
    act = clip(arm, "Salta", 1.2, salta, bucle=False)
    revisar("TrampaSaltada", lods[0], arm, [act], topes=(0.6, 1.2))                         # la soga cede en el tirón (es una cuerda)
    RESUMEN.append(f"TrampaSaltada: giro {math.degrees(giro):.1f}, tocón {S.round(3)}, pie de la estaca {L.round(3)}, tris {tris(src)} -> {[tris(o) for o in lods]}, Salta 1,2 s")
    exportar([arm] + lods, P("Trampa_Gavilan", "Animados", "TrampaSaltada_anim.fbx"))
    vista("TrampaSaltada", lods, arm, act, frame=37)
    for f in (1, 3, 5, 8, 11, 15, 20, 37):
        vista("TrampaSaltada", lods[:1], arm, act, frame=f, extra=f"_f{f:02d}")


def g_trampagavilan():
    rumbo = trampa_armada([5000, 2200, 800])
    trampa_saltada([5200, 2400, 900], rumbo)


# ------------------------------------------------------------------ 1.3.2: setos del laberinto (carpeta Pastos)

def viento_seto(t, T):
    """Seto recortado, macizo: sólo respira por arriba."""
    return {"Tallo_1": (ondas(0.5, 0.0, T, t), 0, ondas(0.35, 1.1, T, t)),
            "Tallo_2": (ondas(1.0, -0.7, T, t), 0, ondas(0.6, 0.4, T, t))}


def g_setos():
    for n, clave, png in ((1, "SetoLargo", "Pasto 1.png"), (2, "SetoCorto", "Pasto2.png"), (3, "SetoEsquina", "Pasto 3.png")):
        if SOLO and clave not in SOLO: continue
        planta(clave, P("Pastos", f"Pasto {n}.fbx"), P("Pastos", png), P("Pastos", "Animados", f"{clave}_anim.fbx"), [0.16, 0.5],
               [(0.16, 0.95), (0.4, 1.25)],
               [("Idle_Viento", 4.4, viento_seto, True), ("Sacudida", 0.9, sacudida(1.6, 2.6), False)], [5000, 2400, 1200])
# fin setos


for g in GRUPOS:
    globals()["g_" + g]()
print("RESUMEN")
for r in RESUMEN:
    print("  ", r)
print("PROPS_OK")
