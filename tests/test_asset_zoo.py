import mujoco
import numpy as np
import pytest

from mjlab.asset_zoo.robots import (
  HUNTER130_25DOF_ACTION_SCALE,
  HUNTER130_ACTION_SCALE,
  HUNTER130S_ACTION_SCALE,
  get_g1_robot_cfg,
  get_go1_robot_cfg,
  get_hunter130_25dof_robot_cfg,
  get_hunter130_robot_cfg,
  get_hunter130s_robot_cfg,
)
from mjlab.entity import Entity


@pytest.mark.parametrize("robot_cfg_fn", [get_g1_robot_cfg, get_go1_robot_cfg])
def test_unitree_model_compiles(robot_cfg_fn) -> None:
  assert isinstance(Entity(robot_cfg_fn()).compile(), mujoco.MjModel)


@pytest.mark.parametrize(
  "robot_name,robot_cfg_fn,scale,joint_count",
  [
    ("Hunter130s", get_hunter130s_robot_cfg, HUNTER130S_ACTION_SCALE, 29),
    ("Hunter130", get_hunter130_robot_cfg, HUNTER130_ACTION_SCALE, 29),
    (
      "Hunter130 25DoF",
      get_hunter130_25dof_robot_cfg,
      HUNTER130_25DOF_ACTION_SCALE,
      25,
    ),
  ],
)
def test_hunter_model_and_actuator_joint_order(
  robot_name, robot_cfg_fn, scale, joint_count
) -> None:
  robot = Entity(robot_cfg_fn())
  model = robot.compile()

  assert (model.nq, model.nv, model.nu) == (
    joint_count + 7,
    joint_count + 6,
    joint_count,
  )
  assert set(robot.joint_names) == scale.keys()
  assert [model.joint(i).name for i in model.actuator_trnid[:, 0]] == list(
    robot.joint_names
  )
  foot_geoms = (
    [f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)]
    if robot_name == "Hunter130s"
    else [f"{side}_foot_collision" for side in ("left", "right")]
  )
  for name in foot_geoms:
    assert model.geom(name).condim[0] == 3


@pytest.mark.parametrize(
  "robot_cfg_fn",
  [get_hunter130_robot_cfg, get_hunter130s_robot_cfg, get_hunter130_25dof_robot_cfg],
)
def test_hunter_default_joint_positions_match_g1(robot_cfg_fn) -> None:
  robot = Entity(robot_cfg_fn())
  model = robot.compile()
  g1 = Entity(get_g1_robot_cfg()).compile()
  qpos = model.key("init_state").qpos
  g1_qpos = g1.key("init_state").qpos

  for name in robot.joint_names:
    assert qpos[model.joint(name).qposadr[0]] == pytest.approx(
      g1_qpos[g1.joint(name).qposadr[0]]
    ), name


def test_hunter130_29dof_mounts_s130_forearms_at_hunter130_elbows() -> None:
  base = Entity(get_hunter130_25dof_robot_cfg())
  extended = Entity(get_hunter130_robot_cfg())
  base_model, extended_model = base.compile(), extended.compile()
  added = {
    f"{side}_wrist_{axis}_joint"
    for side in ("left", "right")
    for axis in ("pitch", "yaw")
  }
  assert set(extended.joint_names) - set(base.joint_names) == added
  assert [name for name in extended.joint_names if name not in added] == list(
    base.joint_names
  )
  for name in (name for name in base.joint_names if "_wrist_" not in name):
    base_joint = base_model.joint(name)
    extended_joint = extended_model.joint(name)
    base_body = base_model.body(int(base_joint.bodyid[0]))
    extended_body = extended_model.body(int(extended_joint.bodyid[0]))
    for attr in ("range", "axis"):
      np.testing.assert_allclose(
        getattr(base_joint, attr), getattr(extended_joint, attr)
      )
    for attr in ("pos", "quat"):
      np.testing.assert_allclose(getattr(base_body, attr), getattr(extended_body, attr))
    np.testing.assert_allclose(
      base_model.jnt_actfrcrange[base_joint.id],
      extended_model.jnt_actfrcrange[extended_joint.id],
    )
  s130_model = Entity(get_hunter130s_robot_cfg()).compile()
  for side in ("left", "right"):
    for part in ("elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"):
      name = f"{side}_{part}_link"
      np.testing.assert_allclose(
        extended_model.body(name).mass, s130_model.body(name).mass
      )
      np.testing.assert_allclose(
        extended_model.body(name).inertia, s130_model.body(name).inertia
      )
    elbow = extended_model.body(f"{side}_elbow_link")
    roll = extended_model.body(f"{side}_wrist_roll_link")
    pitch = extended_model.body(f"{side}_wrist_pitch_link")
    yaw = extended_model.body(f"{side}_wrist_yaw_link")
    assert roll.parentid[0] == elbow.id
    assert pitch.parentid[0] == roll.id
    assert yaw.parentid[0] == pitch.id
    assert roll.pos[0] == pytest.approx(0.1099)
    np.testing.assert_allclose(
      roll.pos + pitch.pos,
      s130_model.body(roll.name).pos + s130_model.body(pitch.name).pos,
    )
    for axis in ("roll", "pitch", "yaw"):
      name = f"{side}_wrist_{axis}_joint"
      joint = extended_model.joint(name)
      s130_joint = s130_model.joint(name)
      np.testing.assert_allclose(joint.range, s130_joint.range)
      np.testing.assert_allclose(
        extended_model.jnt_actfrcrange[joint.id],
        s130_model.jnt_actfrcrange[s130_joint.id],
      )

  data = mujoco.MjData(extended_model)
  mujoco.mj_resetDataKeyframe(extended_model, data, extended_model.key("init_state").id)
  mujoco.mj_forward(extended_model, data)
  assert data.ncon == 0
