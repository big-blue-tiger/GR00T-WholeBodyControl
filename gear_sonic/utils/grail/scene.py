"""Build the G1 model with the task scene and a free RoboCasa body."""

import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml

from .assets import load_assets
from .lab_scene import BOX_FILE, placement_geometry
from .randomization import enabled


def numbers(values):
    return " ".join(str(float(x)) for x in values)


def load_scene_config(path):
    """Load scene parameters independently of the selected object asset."""
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg["version"] != 1:
        raise ValueError("Scene config version must be 1")
    table = cfg["table"]
    if (len(table["size"]) != 3 or min(table["size"]) <= 0
            or len(table["position"]) != 3 or cfg["object"]["mass"] != 0.1
            or not cfg["isaac_scene"]["lab100"]):
        raise ValueError("Expected Lab100 tabletop and a 0.1 kg object")
    if (
        len(cfg["robot"]["observation_joint_names"]) != 43
        or len(set(cfg["robot"]["observation_joint_names"])) != 43
    ):
        raise ValueError("Expected 43 unique named robot DOFs")
    for quaternion in (cfg["table"]["quaternion_wxyz"], cfg["object"]["quaternion_wxyz"]):
        if not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-3):
            raise ValueError("Expected unit wxyz quaternion")
    if "ego_camera" in cfg:
        fov = float(cfg["ego_camera"]["vertical_fov_deg"])
        if not np.isfinite(fov) or not 0 < fov < 180:
            raise ValueError("ego_camera.vertical_fov_deg must be finite and between 0 and 180")
    return cfg


def add_grasp_contacts(root, parameters):
    """Override only hand/object pairs, keeping other material contacts intact."""
    if not parameters or not parameters.get("enabled", True):
        return
    dimensions = int(parameters["condim"])
    if dimensions not in (3, 4, 6):
        raise ValueError("grasp_contact.condim must be 3, 4 or 6")
    friction = np.asarray(parameters["friction"], dtype=float)
    if friction.shape != (5,) or not np.isfinite(friction).all() or np.any(friction < 0):
        raise ValueError("grasp_contact.friction requires five finite nonnegative values")
    attributes = dict(condim=str(dimensions), friction=numbers(friction),
                      solref=numbers(parameters["solref"]),
                      solimp=numbers(parameters["solimp"]))
    obj = root.find(".//body[@name='grail_object']")
    objects = [geom.get("name") for geom in obj.findall("geom")
               if geom.get("name", "").endswith("_collision")]
    hands = []
    for body in root.iter("body"):
        if not re.fullmatch(r"(left|right)_hand_(palm|thumb_[012]|index_[01]|middle_[01])_link",
                            body.get("name", "")):
            continue
        for index, geom in enumerate(body.findall("geom")):
            if int(geom.get("contype", "1")) == 0 and int(geom.get("conaffinity", "1")) == 0:
                continue
            if not geom.get("name"):
                geom.set("name", f"grail_grasp_{body.get('name')}_{index}")
            hands.append(geom.get("name"))
    if not hands or not objects:
        raise ValueError("grasp_contact requires hand and object collision geometry")
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    for index, (hand, obj) in enumerate((h, o) for h in hands for o in objects):
        ET.SubElement(contact, "pair", name=f"grail_grasp_pair_{index}",
                      geom1=hand, geom2=obj, **attributes)


def build_scene(robot_scene, scene_config, dataset_dir, object_key, cache_dir):
    cfg = load_scene_config(scene_config)
    manifest_path, manifest = load_assets(dataset_dir, object_key, cache_dir)
    manifest["placement"] = placement_geometry(cfg, manifest["vertices"])
    root = ET.parse(robot_scene).getroot()
    # Expand this repository's single robot include, resolving mesh paths at
    # their source. Never modify the existing robot MJCF on disk.
    for include in list(root.findall("include")):
        source = Path(robot_scene).parent / include.attrib["file"]
        robot = ET.parse(source).getroot()
        compiler = robot.find("compiler")
        meshdir = source.parent / compiler.get("meshdir", "")
        compiler.attrib.pop("meshdir", None)
        for mesh in robot.findall("asset/mesh"):
            mesh.set("file", str((meshdir / mesh.get("file")).resolve()))
        index = list(root).index(include)
        root.remove(include)
        for element in list(robot):
            root.insert(index, element)
            index += 1
    # The stock model merges palms into wrist yaw. Split only those fixed
    # visuals/colliders into named massless children for contact filtering.
    for side in ("left", "right"):
        wrist = root.find(f".//body[@name='{side}_wrist_yaw_link']")
        palm = ET.SubElement(
            wrist,
            "body",
            name=f"{side}_hand_palm_link",
            pos=f"0.0415 {0.003 if side == 'left' else -0.003} 0",
        )
        for geom in list(wrist.findall("geom")):
            if geom.get("mesh") == f"{side}_hand_palm_link":
                wrist.remove(geom)
                geom.set("pos", "0 0 0")
                geom.set("density", "0")
                palm.append(geom)
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    table = ET.SubElement(world, "body", name="grail_table", mocap="true")
    table_config = cfg["table"]
    ET.SubElement(
        table, "geom", name="grail_table_geom", type="box",
        size=numbers(np.asarray(table_config["size"]) / 2),
        rgba=".5 .35 .2 1", friction="1 .005 .0001",
    )
    ET.SubElement(
        world,
        "camera",
        name="grail_overview",
        mode="targetbody",
        target="grail_table",
        pos="3 4 2.5",
        fovy="55",
    )
    # Local USD collision Cubes, converted to MuJoCo half-sizes and wxyz.
    # Per-data mocap poses keep parallel environments independent.
    for index, (target, boxes) in enumerate(json.loads(BOX_FILE.read_text()).items()):
        body = ET.SubElement(world, "body", name=f"grail_{target}", mocap="true",
                             pos=f"{100 + index * 3} 100 5")
        for part, box in boxes.items():
            ET.SubElement(body, "geom", name=f"{target}_{part.replace('/', '_')}_collision",
                          type="box", **{k: numbers(v) for k, v in box.items()},
                          friction="1 .005 .0001", rgba=".55 .55 .55 1")
    obj = ET.SubElement(world, "body", name="grail_object", pos="0 0 1")
    ET.SubElement(obj, "freejoint", name="grail_object_joint")
    ET.SubElement(
        obj,
        "inertial",
        mass="0.1",
        pos=numbers(manifest["center_of_mass"]),
        fullinertia=numbers(manifest["fullinertia"]),
    )
    for record in manifest["meshes"]:
        name = record["name"]
        ET.SubElement(assets, "mesh", name=name, file=str(manifest_path.parent / record["file"]))
        if record["texture"]:
            ET.SubElement(
                assets,
                "texture",
                name=name,
                type="2d",
                file=str(manifest_path.parent / record["texture"]),
            )
            ET.SubElement(
                assets, "material", name=name, texture=name, texuniform="false", rgba="1 1 1 1"
            )
        visual = ET.SubElement(
            obj,
            "geom",
            name=name + "_visual",
            type="mesh",
            mesh=name,
            contype="0",
            conaffinity="0",
            group="1",
            density="0",
        )
        if record["texture"]:
            visual.set("material", name)
        else:
            visual.set("rgba", numbers(record["rgba"]))
        if record["collision"]:
            ET.SubElement(
                obj,
                "geom",
                name=name + "_collision",
                type="mesh",
                mesh=name,
                group="3",
                rgba="0 0 0 0",
                friction=numbers(cfg["object"]["friction"]),
                condim="4",
                density="0",
                solref=".005 1",
            )
    for name, color in (("carry", ".1 .4 1 .7"), ("release", ".2 1 .2 .7")):
        marker = ET.SubElement(world, "body", name="grail_" + name, mocap="true")
        ET.SubElement(
            marker,
            "geom",
            name="grail_" + name + "_marker",
            type="sphere",
            size=".035",
            rgba=color,
            contype="0",
            conaffinity="0",
            group="2",
        )
    add_grasp_contacts(root, cfg.get("grasp_contact"))
    if enabled():
        # A centered inertial frame can cease to coincide with the body after COM jitter.
        obj.set("simple", "false")
        # Match the compiled box/mesh contact except for sliding friction. A
        # geom override alone would be clamped by max(table, object).
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        for i, geom in enumerate(obj.findall("geom")):
            if geom.get("name").endswith("_collision"):
                ET.SubElement(contact, "pair", name=f"grail_table_pair_{i}", condim="4",
                              geom1="grail_table_geom", geom2=geom.get("name"),
                              friction="1 1 .005 .0001 .0001", solref=".0125 1")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    manifest["nominal_inertia"] = model.body("grail_object").inertia.tolist()
    if "ego_camera" in cfg:
        # Custom scene configs can still select a symmetric perspective camera.
        camera_id = model.camera("head_camera").id
        model.cam_sensorsize[camera_id] = 0
        model.cam_fovy[camera_id] = float(cfg["ego_camera"]["vertical_fov_deg"])
    model.opt.timestep = 0.005
    # G1_43DOF_CFG sets armature explicitly and has no passive dry friction.
    # The legacy MJCF's .01 armature/.05 damping/.1-.2 friction otherwise
    # changes the plant before any C++ gains are applied.
    for name in cfg["robot"]["observation_joint_names"]:
        joint = model.joint(name).id
        parameters = [
            value
            for pattern, value in cfg["robot"]["dynamics"].items()
            if re.fullmatch(pattern, name)
        ]
        if len(parameters) != 1:
            raise ValueError(f"Expected one dynamics entry for {name}")
        parameters = parameters[0]
        dof = model.jnt_dofadr[joint]
        model.dof_armature[dof] = parameters["armature"]
        model.dof_damping[dof] = 0
        model.dof_frictionloss[dof] = 0
        effort = parameters["effort"]
        model.jnt_actfrcrange[joint] = [-effort, effort]
        model.jnt_actfrclimited[joint] = 1
        for actuator in np.flatnonzero(model.actuator_trnid[:, 0] == joint):
            model.actuator_ctrlrange[actuator] = [-effort, effort]
    return model, cfg, manifest
