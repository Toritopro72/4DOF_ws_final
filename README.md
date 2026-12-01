# Proyecto Final - Brazo 4 GDL en ROS 2

Proyecto final de Programación de Robots (UDG). Es una celda de trabajo en Gazebo donde un brazo de 4 GDL detecta 3 cajas (roja, verde y azul) con una cámara fija arriba de la mesa, las clasifica y las acomoda en su color correspondiente sin intervención manual.

Para la geometría básica del brazo nos inspiramos en el modelo *open-source* Iris, pero todo el archivo Xacro, los límites articulares, el control con `ros2_control`, la cámara, el nodo de visión (HSV + MLP), la cinemática inversa analítica y la máquina de estados se armaron para correr en ROS 2 Jazzy y Gazebo.

## Qué hay en cada carpeta
- `urdf/`: modelo del robot en Xacro con la cámara cenital, `gz_ros2_control` y `DetachableJoint`.
- `worlds/`: mundo de Gazebo (`workcell.sdf`) con la mesa, las 3 cajas y los cuadros de color.
- `config/`: archivo de controladores (`controllers.yaml`) y tópicos del `ros_gz_bridge` (`bridge.yaml`).
- `scripts/`: `vision_node.py` (percepción + TF2) y `fsm_node.py` (IK + máquina de estados).
- `launch/`: `bringup.launch.py` para levantar todo con un solo comando.
- `rviz/`: configuración guardada de RViz 2 para ver el robot, TF, cámara y marcadores.
- `evidencias/`: rosbag de una corrida completa (`corrida_final`) y métricas.

## Cómo correrlo
```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/Toritopro72/4DOF_ws_final.git iris_arm_ros2
cd ~/ros2_ws
colcon build --packages-select iris_arm_ros2
source install/setup.bash
export GZ_SIM_SYSTEM_PLUGIN_PATH=/opt/ros/$ROS_DISTRO/lib:$GZ_SIM_SYSTEM_PLUGIN_PATH
ros2 launch iris_arm_ros2 bringup.launch.py
```
