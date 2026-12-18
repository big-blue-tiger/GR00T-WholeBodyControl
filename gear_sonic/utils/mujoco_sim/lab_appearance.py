"""Episode-local Lab100 light and material edits. Import only after Kit starts."""

from pxr import Gf, Sdf, Usd, UsdShade


def _lights(stage, params):
    for lamp in stage.GetPrimAtPath("/World/Lights").GetChildren():
        name = lamp.GetName()
        intensity = lamp.GetAttribute("inputs:intensity")
        if name == "RoomEnvironment":
            intensity.Set(params["dome"])
        elif any(key in name for key in ("Passage", "Task_light", "Lamp_spill")):
            number = int(name[1:3])
            gain, rgb = params["lights"][number - 1 if number <= 2 else (number + 1) // 2]
            intensity.Set(intensity.Get() * gain)
            color = lamp.GetAttribute("inputs:color")
            color.Set(Gf.CompMult(color.Get(), Gf.Vec3f(*rgb)))


def _surface(stage, path, factor, offset, tint):
    color = Gf.Vec3f(*tint) * factor
    for mesh in stage.GetPrimAtPath(path).GetChildren():
        binding = UsdShade.MaterialBindingAPI(mesh)
        source, _ = binding.ComputeBoundMaterial()
        # An internal reference remaps the entire connected shader graph and
        # preserves asset resolution inside the USDZ, including indexed UVs.
        local = UsdShade.Material.Define(stage, "/LabOverrides/" + mesh.GetName())
        local.GetPrim().GetReferences().AddInternalReference(source.GetPath())
        binding.Bind(local)
        shader = local.ComputeSurfaceSource()[0]
        for key in ("diffuseColor", "roughness"):
            value = shader.GetInput(key)
            connection = value.GetConnectedSource()
            if connection:
                texture = connection[0]
                if key == "diffuseColor":
                    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*color, 1))
                else:
                    texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(offset, 0, 0, 0))
            elif key == "diffuseColor":
                value.Set(Gf.CompMult(value.Get(), color))
            else:
                value.Set(max(0., min(1., value.Get() + offset)))


def apply_appearance(stage, params, previous=None):
    session = stage.GetSessionLayer()
    if previous:
        session.subLayerPaths.remove(previous.identifier)
    if not params and not previous:
        return None

    # The robot's local PreviewSurface shaders are authored in the session
    # itself. In metallic workflow, dielectric reflectance F0 is set via IOR.
    roughness, metallic, gain = params["robot"] if params else (.45, 0., 1.)
    root_f0 = (.04 * gain) ** .5
    for material in stage.GetPrimAtPath("/LocalLooks").GetChildren():
        shader = UsdShade.Shader(material.GetChild("Shader"))
        shader.GetInput("roughness").Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set((1 + root_f0) / (1 - root_f0))
    if not params:
        return None

    layer = Sdf.Layer.CreateAnonymous("lab-randomization.usda")
    session.subLayerPaths.insert(0, layer.identifier)
    with Usd.EditContext(stage, layer):
        _lights(stage, params)
        tints = params.get("tints", {})
        for key, path in (("floor", "/World/Architecture/Floor/Visual"),
                          ("tabletop", "/World/Furniture/Tables/WoodenTable_01/Visual/Tabletop")):
            _surface(stage, path, *params[key], tints.get(key, (1, 1, 1)))
        factor, offset = params["object"]
        for prim in Usd.PrimRange(stage.GetPrimAtPath("/Task/grail_object")):
            if not prim.IsA(UsdShade.Shader) or not prim.HasAttribute("inputs:diffuse_color_constant"):
                continue
            # OmniPBR(_Opacity) uses brightness even when a texture replaces the constant.
            shader = UsdShade.Shader(prim)
            if tints:
                tint = shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f)
                tint.Set(Gf.CompMult(tint.Get() or Gf.Vec3f(1), Gf.Vec3f(*tints["object"])))
            brightness = shader.CreateInput("albedo_brightness", Sdf.ValueTypeNames.Float)
            rough = shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float)
            brightness.Set((1. if brightness.Get() is None else brightness.Get()) * factor)
            rough.Set(max(0., min(1., (.5 if rough.Get() is None else rough.Get()) + offset)))
    return layer
