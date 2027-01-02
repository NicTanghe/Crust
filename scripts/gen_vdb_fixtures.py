"""Generate and round-trip the OpenVDB fixtures with Houdini's hython."""

import argparse
from pathlib import Path

import MaterialX as mx
import hou
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdVol, UsdLux

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def fixtures(size, sparse_only=False):
    # Analytic plume with empty space, off-axis wisps and a denser core.
    # No simulation cache or frame history needed.
    axis = (np.arange(size, dtype=np.float32) + 0.5) * (4 / size) - 2
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij", sparse=True)
    if sparse_only:
        # Eight small, separated puffs span most of the box. Exercise long
        # empty ray segments without padding or changing the active bounds.
        r2 = sum((np.abs(a) - 1.5)**2 for a in (x, y, z))
        density = np.maximum(1 - r2 / 0.3**2, 0)**2
        density[density < 1e-4] = 0
        yield "sparse", {"density": density}
        return
    h = (y + 2) / 4
    dx = x - 0.42 * np.sin(7 * h) - 0.12 * np.cos(9 * z + 4 * y)
    dz = z - 0.27 * np.cos(11 * h) - 0.1 * np.sin(8 * x - 3 * y)
    r2 = (dx * dx + dz * dz) / (0.32 + 0.88 * h) ** 2
    core = np.maximum(1 - r2, 0)
    density = core**2 * (1 - h**4) * (0.8 + 0.2 * np.cos(12 * x + 7 * y + 4 * z))
    density[density < 1e-4] = 0
    yield "smoke", {"density": density}
    del dx, dz, r2, core, density
    # A static fireball with billowing lobes and a cooler, sooty rim.
    noise = sum(np.sin(f*x + 0.7) * np.sin(f*y + 2.1) * np.cos(f*z) / f
                for f in (3, 6, 12, 24))
    radius = np.sqrt(x*x + (y + 0.05)**2 + z*z)
    depth = 1.18 + 1.35 * noise - radius
    density = np.clip(depth * 3, 0, 1) * (0.25 + 0.75 * np.clip(radius, 0, 1))
    density[density < 1e-4] = 0
    flame = np.clip((depth - 0.12 + 0.22 * np.sin(7*x + 4*y)) * 1.8, 0, 1)
    flame[density == 0] = 0
    flame[flame < 1e-4] = 0
    temperature = np.where(density > 0, 800 + 2200 * flame, 0)
    yield "explosion", {"density": density, "temperature": temperature, "flame": flame}


def write_vdb(path, fields, stash, convert):
    geo = hou.Geometry()
    geo.addAttrib(hou.attribType.Prim, "name", "")
    for name, data in fields.items():
        n = data.shape[0]
        volume = geo.createVolume(n, n, n, hou.BoundingBox(-2, -2, -2, 2, 2, 2))
        volume.setAttribValue("name", name)
        volume.setAllVoxelsFromString(data.astype(np.float32, copy=False).tobytes())
    stash.parm("stash").set(geo)
    convert.geometry().saveToFile(str(path))

    check = hou.Geometry()
    check.loadFromFile(str(path))
    grids = {p.attribValue("name"): p for p in check.prims()}
    assert grids.keys() == fields.keys()
    for name, grid in grids.items():
        data = fields[name]
        n = data.shape[0]
        assert grid.intrinsicValue("vdb_class") == "fog volume"
        assert grid.intrinsicValue("vdb_value_type") == "float"
        assert grid.activeVoxelCount() == np.count_nonzero(data)
        np.testing.assert_allclose(grid.indexToPos((0, 0, 0)), [-2 + 2 / n] * 3)
        np.testing.assert_allclose(grid.voxelSize(), [4 / n] * 3)
        # Avoid materializing hundreds of millions of Python floats at once.
        for z in range(0, n, 4):
            end = min(n, z + 4)
            values = grid.voxelRangeAsFloat(hou.BoundingBox(0, 0, z, n, n, end))
            np.testing.assert_array_equal(values, data[z:end].astype(np.float32, copy=False).ravel())
        print(path.name, name, grid.activeVoxelCount(), "active voxels")


def bind_shader(stage, volume, fire):
    material = UsdShade.Material.Define(stage, "/World/Materials/Pyro")
    types = dict(float=Sdf.ValueTypeNames.Float, vector3=Sdf.ValueTypeNames.Float3,
                 color3=Sdf.ValueTypeNames.Color3f, string=Sdf.ValueTypeNames.String,
                 VDF=Sdf.ValueTypeNames.Token, EDF=Sdf.ValueTypeNames.Token,
                 volumeshader=Sdf.ValueTypeNames.Token)

    def node(name, identifier, **values):
        definition = library.getNodeDef("ND_" + identifier)
        shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild(name))
        shader.CreateIdAttr(definition.getName())
        for key, value in values.items():
            port = shader.CreateInput(key, types[definition.getInput(key).getType()])
            if isinstance(value, UsdShade.Output):
                assert port.GetTypeName() == value.GetTypeName()
                port.ConnectToSource(value)
            else:
                port.Set(value)
        return shader.CreateOutput("out", types[definition.getType()])

    density = node("Density", "geompropvalue_float", geomprop="density")
    scatter = node("Scatter", "multiply_vector3FA", in1=(0.8, 0.85, 0.9), in2=density)
    absorb = node("Absorb", "multiply_vector3FA",
                  in1=(2.8, 3.2, 3.6) if fire else (0.4, 0.35, 0.3), in2=density)
    inputs = dict(vdf=node("Smoke", "anisotropic_vdf", scattering=scatter,
                           absorption=absorb, anisotropy=0.25))
    if fire:
        temp = node("Kelvin", "geompropvalue_float", geomprop="temperature")
        flame = node("Flame", "geompropvalue_float", geomprop="flame")
        color = node("Blackbody", "blackbody", temperature=temp)
        gain = node("Intensity", "multiply_float", in1=flame, in2=12.0)
        glow = node("Glow", "multiply_color3FA", in1=color, in2=gain)
        inputs["edf"] = node("Emission", "uniform_edf", color=glow)
    material.CreateVolumeOutput("mtlx").ConnectToSource(node("Volume", "volume", **inputs))
    UsdShade.MaterialBindingAPI.Apply(volume.GetPrim()).Bind(material)


def write_scene(stem, fields):
    stage = Usd.Stage.CreateInMemory()
    base = Sdf.Layer.FindOrOpen(str(SAMPLES / "cornellbox_guided.usda"))
    stage.GetRootLayer().TransferContent(base)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().documentation = f"Cornell box with OpenVDB {stem}"
    fire = stem == "explosion"
    for path in ("Box/front_wall", "Box/light_shroud", "CeilingLight"):
        stage.RemovePrim("/World/" + path)
    stage.GetPrimAtPath("/World/Cam").GetAttribute("xformOp:translate").Set((0, 2, 4.8))
    stage.GetPrimAtPath("/World/Cam").GetAttribute("focusDistance").Set(4.8)
    settings = stage.GetPrimAtPath("/Render/settings")
    settings.CreateRelationship("camera", custom=False).SetTargets(["/World/Cam"])
    for key in ("pathGuiding", "guidingTrainIterations", "guidingProb"):
        settings.RemoveProperty("crust:" + key)
    # Keep the Cornell colours and make the room portable to USD viewers.
    for name in ("red", "green", "white"):
        surface = UsdShade.Shader.Get(stage, f"/World/Materials/{name}/Surface")
        surface.GetIdAttr().Set("UsdPreviewSurface")
        rgb = surface.GetInput("baseColor").Get()
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        for key in ("baseColor", "specularWeight"):
            surface.GetPrim().RemoveProperty("inputs:" + key)
    light = UsdLux.RectLight.Define(stage, "/World/CeilingLight")
    light.AddTranslateOp().Set((0, 3.98, 0))
    light.AddRotateXOp().Set(-90)
    light.CreateWidthAttr(1.6)
    light.CreateHeightAttr(1.6)
    light.CreateIntensityAttr(1.0 if fire else 15.0)
    volume = UsdVol.Volume.Define(stage, "/World/Pyro")
    volume.AddTranslateOp().Set((0, 2, 0))
    bind_shader(stage, volume, fire)
    volume.CreateExtentAttr([(-2, -2, -2), (2, 2, 2)])
    for name in fields:
        field = UsdVol.OpenVDBAsset.Define(stage, "/World/Pyro/" + name)
        field.CreateFilePathAttr(Sdf.AssetPath("./" + stem + ".vdb"))
        field.CreateFieldNameAttr(name)
        field.CreateFieldDataTypeAttr("float")
        volume.CreateFieldRelationship(name, field.GetPath())
    path = OUT / ("cornellbox_" + stem + ".usda")
    path.write_text(stage.GetRootLayer().ExportToString().rstrip() + "\n", encoding="utf-8")
    check = Usd.Stage.Open(str(path))
    bound, _ = UsdShade.MaterialBindingAPI(check.GetPrimAtPath("/World/Pyro")).ComputeBoundMaterial()
    assert bound.ComputeVolumeSource("mtlx")[0].GetIdAttr().Get() == "ND_volume"
    links = UsdVol.Volume.Get(check, "/World/Pyro").GetFieldPaths()
    assert links.keys() == fields.keys()
    for name, target in links.items():
        field = UsdVol.OpenVDBAsset.Get(check, target)
        assert field.GetFieldNameAttr().Get() == name
        assert Path(field.GetFilePathAttr().Get().resolvedPath) == OUT / (stem + ".vdb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sparse-only", action="store_true")
    args = parser.parse_args()
    if args.size <= 0 or ((args.size != 64 or args.sparse_only) and args.out is None):
        parser.error("Use a positive size and supply --out for alternate resolutions")
    OUT = (args.out or SAMPLES / "vdb").resolve()
    library = mx.createDocument()
    mx.loadLibraries(mx.getDefaultDataLibraryFolders(), mx.getDefaultDataSearchPath(), library)
    OUT.mkdir(parents=True, exist_ok=True)
    obj = hou.node("/obj").createNode("geo")
    stash = obj.createNode("stash")
    convert = stash.createOutputNode("convertvdb")
    convert.setParms({"conversion": "vdb", "vdbclass": "fog", "tolerance": 0})
    for stem, fields in fixtures(args.size, args.sparse_only):
        write_vdb(OUT / (stem + ".vdb"), fields, stash, convert)
        write_scene(stem, fields)
