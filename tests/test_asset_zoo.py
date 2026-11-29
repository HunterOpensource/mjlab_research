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
  "robot_name,robot_cfg_fn,scale",
  [
    ("Hunter130s", get_hunter130s_robot_cfg, HUNTER130S_ACTION_SCALE),
    ("Hunter130", get_hunter130_robot_cfg, HUNTER130_ACTION_SCALE),
  ],
)
def test_hunter_model_and_actuator_joint_order(robot_name, robot_cfg_fn, scale) -> None:
  robot = Entity(robot_cfg_fn())
  model = robot.compile()

  assert (model.nq, model.nv, model.nu) == (36, 35, 29)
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
  "robot_cfg_fn", [get_hunter130_robot_cfg, get_hunter130s_robot_cfg]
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
