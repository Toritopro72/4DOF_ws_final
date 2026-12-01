# iris_arm_ros2 — Clasificador Autónomo de 4 GDL (ROS 2 + Gazebo + RViz 2)

Migración completa del brazo `iris_arm` (4 GDL + pinza) a **ROS 2 + Gazebo + ros2_control + RViz 2** cumpliendo todos los requisitos del Proyecto Final (Programación de Robots, UDG):
- **Simulación (RF1):** Brazo de 4 GDL sobre mesa de trabajo con 3 cajas (roja, verde, azul) y 3 zonas de destino del mismo color, controlado con `ros2_control` (`joint_trajectory_controller` + `joint_state_broadcaster`) y agarre determinista vía `DetachableJoint`.
- **Sensor virtual (RF2):** Cámara RGB cenital (`eye-to-hand`) conectada a ROS 2 con `ros_gz_bridge` (`/camera/image_raw` y `/camera/camera_info`).
- **Percepción + TF2 + IA (RF3 y RF6):** `vision_node.py` compara segmentación clásica HSV contra una red neuronal MLP ligera entrenada con datos sintéticos, proyecta las poses 3D a `base_link` mediante `TF2` y publica marcadores en RViz 2.
- **IK Analítica + FSM (RF4 y RF5):** `fsm_node.py` implementa cinemática inversa analítica vertical (4 GDL) y la máquina de estados completa (`HOME`, `DETECTAR`, `APROXIMAR`, `TOMAR`, `TRANSPORTAR`, `SOLTAR`, `VERIFICAR`, `RECUPERACION`, `FIN`).

## Instalación de dependencias (Ubuntu 24.04 / ROS 2 Jazzy)
```bash
sudo apt update
sudo apt install -y \
  ros-$ROS_DISTRO-ros-gz \
  ros-$ROS_DISTRO-gz-ros2-control \
  ros-$ROS_DISTRO-ros2-control \
  ros-$ROS_DISTRO-ros2-controllers \
  ros-$ROS_DISTRO-xacro \
  ros-$ROS_DISTRO-tf2-geometry-msgs \
  python3-opencv python3-numpy
```

## Compilación y ejecución (un solo comando)
```bash
mkdir -p ~/iris_ws/src
# Descomprime iris_arm_ros2 dentro de ~/iris_ws/src/
cd ~/iris_ws
colcon build --packages-select iris_arm_ros2
source install/setup.bash
ros2 launch iris_arm_ros2 bringup.launch.py
```

## Evidencias para el reporte
- **Grafo de nodos:** `rqt_graph`
- **Grabar rosbag de la corrida:**
  ```bash
  ros2 bag record -o corrida_iris /joint_states /tf /tf_static /fsm_state /detected_objects /camera/camera_info
  ```
