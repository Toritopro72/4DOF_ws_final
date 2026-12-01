cmake_minimum_required(VERSION 3.8)
project(iris_arm_ros2)

find_package(ament_cmake REQUIRED)

install(DIRECTORY
  urdf
  worlds
  config
  launch
  rviz
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/vision_node.py
  scripts/fsm_node.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
