# Proyecto Final - Manipulador Autónomo de 4 GDL (ROS 2 + Gazebo + RViz 2)

Sistema autónomo en simulación para detección, clasificación por color (rojo, verde y azul) y reubicación de objetos con un manipulador de 4 GDL.

El diseño cinemático del brazo se inspiró en la arquitectura antropomórfica *open-source* tipo **Iris**, desarrollándose e implementándose en formato Xacro para **ROS 2 + Gazebo + `ros2_control`**, junto con la celda de trabajo, cámara cenital (*eye-to-hand*), nodo de percepción (HSV clásico + red neuronal MLP), cinemática inversa analítica y máquina de estados finitos (FSM).

## Compilación y ejecución
```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/Toritopro72/4DOF_ws_final.git iris_arm_ros2
cd ~/ros2_ws && colcon build --packages-select iris_arm_ros2
source install/setup.bash
export GZ_SIM_SYSTEM_PLUGIN_PATH=/opt/ros/$ROS_DISTRO/lib:$GZ_SIM_SYSTEM_PLUGIN_PATH
ros2 launch iris_arm_ros2 bringup.launch.py
```
