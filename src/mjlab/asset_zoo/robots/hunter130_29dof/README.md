# Hunter130 29DoF

This model uses the [Hunter130 25DoF body and upper arms](../hunter130_25dof/README.md).
The Hunter130S forearms mount at the Hunter130 elbow joints. The Hunter130 elbow axes,
limits and effort caps are shared by both Hunter130 variants. On the 29-DoF
variant the links from the elbow output through the hand use Hunter130S
geometry and inertias. All three wrist joints use the Hunter130S limits.

The two Hunter130S roll origins differ by 2 mm along their rotation axes.
Both origins are expressed at 109.9 mm along the forearm's local X axis.
The roll meshes, centers of mass and pitch mounts are re-expressed in those
frames, preserving the Hunter130S geometry through the full wrist motion.
The 29-DoF model is a derived assembly based on these source models.

The STL files come from the Hunter130 and Hunter130S source mesh directories
and use the repository's existing filenames. The MJCF loads binary MuJoCo mesh
copies of the five Hunter130 STL files that exceed MuJoCo's triangle limit. Their
vertex coordinates and faces are preserved. The MJCF also uses the Hunter130 torso
mesh for collision, which keeps the torso collision shape clear of the
Hunter130S forearms in the default stance.

The Hunter130 source is available under [CERN-OHL-S-2.0](../hunter130_25dof/LICENSE).
The Hunter130S source and its license are in the [Hunter130S directory](../hunter130s).
