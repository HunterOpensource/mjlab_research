import mujoco
import pytest

from mjlab.asset_zoo.robots import (
  HUNTER130_ACTION_SCALE,
  HUNTER130S_ACTION_SCALE,
  get_g1_robot_cfg,
  get_go1_robot_cfg,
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
    ("Hunter130", get_hunter130_robot_cfg, HUNTER130_ACTION_SCALE, 25),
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
  for side in ("left", "right"):
    foot = model.geom(f"{side}_foot_collision")
    assert foot.type[0] == mujoco.mjtGeom.mjGEOM_MESH, robot_name
    assert foot.condim[0] == 3
    assert foot.priority[0] == 1


@pytest.mark.parametrize(
  "robot_cfg_fn",
  [get_hunter130_robot_cfg, get_hunter130s_robot_cfg],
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


def test_hunter130_has_only_wrist_roll() -> None:
  robot = Entity(get_hunter130_robot_cfg())
  assert {name for name in robot.joint_names if "_wrist_" in name} == {
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
  }
  model = robot.compile()
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
  mujoco.mj_forward(model, data)
  assert data.ncon == 0
