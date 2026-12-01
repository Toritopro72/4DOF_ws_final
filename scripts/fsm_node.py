#!/usr/bin/env python3
import json
import math
import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from std_msgs.msg import String, Empty
from trajectory_msgs.msg import JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory
from visualization_msgs.msg import Marker
from builtin_interfaces.msg import Duration


def ik_vertical(x: float, y: float, z: float, gripper_tip_z: float = 0.08):
    """Exact analytical IK for the 4-DOF iris_arm keeping gripper vertical (-Z)."""
    q1 = math.atan2(y, x)
    r_w = math.hypot(x, y)
    z_w = (z + gripper_tip_z) - 0.50
    L1 = 0.35
    L2 = 0.425

    d2 = r_w * r_w + z_w * z_w
    cos_q3 = (d2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    if abs(cos_q3) > 1.0:
        return None
    q3 = math.acos(cos_q3)
    k1 = L1 + L2 * math.cos(q3)
    k2 = L2 * math.sin(q3)
    q2 = math.atan2(-z_w, r_w) - math.atan2(k2, k1)
    q4 = (math.pi / 2.0) - q2 - q3
    return [q1, q2, q3, q4]


class PickPlaceFSM(Node):
    ARM_JOINTS = ['hip', 'shoulder', 'elbow', 'wrist']
    GRIP_JOINTS = ['l_g_base', 'r_g_base']

    HOME_Q = [3.1416, -0.6, 1.2, 0.4]
    GRIP_OPEN = [0.0, 0.0]
    GRIP_CLOSE = [0.42, -0.42]

    DROP_ZONES = {
        'red': (-0.48, -0.18),
        'green': (-0.48, 0.00),
        'blue': (-0.48, 0.18),
    }

    def __init__(self):
        super().__init__('fsm_node')
        self.arm_client = ActionClient(self, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')
        self.grip_client = ActionClient(self, FollowJointTrajectory, '/gripper_controller/follow_joint_trajectory')

        self.latest_detections = []
        self.create_subscription(String, '/detected_objects', self.det_cb, 10)

        self.pub_state = self.create_publisher(String, '/fsm_state', 10)
        self.pub_marker = self.create_publisher(Marker, '/fsm_marker', 10)

        self.pub_attach = {
            c: self.create_publisher(Empty, f'/attach_box_{c}', 10) for c in ('red', 'green', 'blue')
        }
        self.pub_detach = {
            c: self.create_publisher(Empty, f'/detach_box_{c}', 10) for c in ('red', 'green', 'blue')
        }

        self.state = 'HOME'
        self.target = None
        self.sorted_colors = []
        self.retries = 0
        self.max_retries = 3
        self.start_time = None
        self.obj_start_time = None
        self.cycle_times = []

    def det_cb(self, msg: String):
        try:
            self.latest_detections = json.loads(msg.data)
        except Exception:
            pass

    def publish_state(self, state_name: str):
        self.state = state_name
        msg = String()
        msg.data = state_name
        self.pub_state.publish(msg)

        m = Marker()
        m.header.frame_id = 'base_link'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'fsm_status'
        m.id = 0
        m.type = Marker.TEXT_VIEW_FACING
        m.action = Marker.ADD
        m.pose.position.x = 0.0
        m.pose.position.y = 0.0
        m.pose.position.z = 0.85
        m.scale.z = 0.09
        m.color.r, m.color.g, m.color.b, m.color.a = (
            (1.0, 0.2, 0.2, 1.0) if state_name == 'RECUPERACION' else (0.1, 0.95, 0.3, 1.0)
        )
        m.text = f'FSM: {state_name} ({len(self.sorted_colors)}/3)'
        self.pub_marker.publish(m)
        self.get_logger().info(f'=== ESTADO FSM: {state_name} ===')

    def move_joints(self, client, joint_names, positions, duration_s: float = 1.8) -> bool:
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = joint_names
        pt = JointTrajectoryPoint()
        pt.positions = [float(p) for p in positions]
        pt.time_from_start = Duration(sec=int(duration_s), nanosec=int((duration_s % 1.0) * 1e9))
        goal.trajectory.points = [pt]

        send_future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=5.0)
        goal_handle = send_future.result()
        if not goal_handle or not goal_handle.accepted:
            return False

        res_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, res_future, timeout_sec=duration_s + 5.0)
        return res_future.done()

    def sleep_spin(self, seconds: float):
        end = time.time() + seconds
        while time.time() < end and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)

    def run(self):
        self.get_logger().info('Esperando controladores ros2_control...')
        self.arm_client.wait_for_server()
        self.grip_client.wait_for_server()
        self.get_logger().info('Controladores listos. Soltando DetachableJoints iniciales...')

        # Gazebo ya creó los joints fijos; soltarlos ANTES de mover el brazo a HOME
        for _ in range(12):
            for c in ('red', 'green', 'blue'):
                self.pub_detach[c].publish(Empty())
            self.sleep_spin(0.12)
        self.get_logger().info('Cajas liberadas. Iniciando FSM autónoma.')
        self.start_time = time.time()

        while rclpy.ok():
            if self.state == 'HOME':
                self.publish_state('HOME')
                self.move_joints(self.grip_client, self.GRIP_JOINTS, self.GRIP_OPEN, 0.6)
                ok = self.move_joints(self.arm_client, self.ARM_JOINTS, self.HOME_Q, 2.0)
                if not ok:
                    self.state = 'RECUPERACION'
                    continue
                self.sleep_spin(1.0)
                self.state = 'DETECTAR'

            elif self.state == 'DETECTAR':
                self.publish_state('DETECTAR')
                self.sleep_spin(0.8)
                candidates = [
                    d for d in self.latest_detections
                    if d['color'] in self.DROP_ZONES and d['color'] not in self.sorted_colors
                ]
                if not candidates:
                    if len(self.sorted_colors) >= 3:
                        self.state = 'FIN'
                    else:
                        self.get_logger().warn('No se detectaron cajas nuevas; pasando a RECUPERACION.')
                        self.state = 'RECUPERACION'
                    continue
                self.target = candidates[0]
                self.obj_start_time = time.time()
                self.get_logger().info(
                    f"Objeto seleccionado: {self.target['color'].upper()} en "
                    f"({self.target['x']:.3f}, {self.target['y']:.3f}, {self.target['z']:.3f})"
                )
                self.state = 'APROXIMAR'

            elif self.state == 'APROXIMAR':
                self.publish_state('APROXIMAR')
                q_pre = ik_vertical(self.target['x'], self.target['y'], 0.22)
                if q_pre is None:
                    self.get_logger().error('IK fallida en APROXIMAR.')
                    self.state = 'RECUPERACION'
                    continue
                ok = self.move_joints(self.arm_client, self.ARM_JOINTS, q_pre, 2.2)
                self.state = 'TOMAR' if ok else 'RECUPERACION'

            elif self.state == 'TOMAR':
                self.publish_state('TOMAR')
                q_grasp = ik_vertical(self.target['x'], self.target['y'], 0.055)
                if q_grasp is None:
                    self.state = 'RECUPERACION'
                    continue
                if not self.move_joints(self.arm_client, self.ARM_JOINTS, q_grasp, 1.5):
                    self.state = 'RECUPERACION'
                    continue
                self.move_joints(self.grip_client, self.GRIP_JOINTS, self.GRIP_CLOSE, 0.7)
                # Attach box via Gazebo DetachableJoint
                for _ in range(3): self.pub_attach[self.target['color']].publish(Empty()); self.sleep_spin(0.05)
                self.sleep_spin(0.4)
                # Lift straight up
                q_lift = ik_vertical(self.target['x'], self.target['y'], 0.24)
                self.move_joints(self.arm_client, self.ARM_JOINTS, q_lift, 1.4)
                self.state = 'TRANSPORTAR'

            elif self.state == 'TRANSPORTAR':
                self.publish_state('TRANSPORTAR')
                dx, dy = self.DROP_ZONES[self.target['color']]
                q_drop_above = ik_vertical(dx, dy, 0.24)
                if q_drop_above is None:
                    self.state = 'RECUPERACION'
                    continue
                ok = self.move_joints(self.arm_client, self.ARM_JOINTS, q_drop_above, 2.5)
                self.state = 'SOLTAR' if ok else 'RECUPERACION'

            elif self.state == 'SOLTAR':
                self.publish_state('SOLTAR')
                dx, dy = self.DROP_ZONES[self.target['color']]
                q_drop = ik_vertical(dx, dy, 0.085)
                self.move_joints(self.arm_client, self.ARM_JOINTS, q_drop, 1.5)
                for _ in range(3): self.pub_detach[self.target['color']].publish(Empty()); self.sleep_spin(0.05)
                self.move_joints(self.grip_client, self.GRIP_JOINTS, self.GRIP_OPEN, 0.6)
                self.sleep_spin(0.4)
                q_retreat = ik_vertical(dx, dy, 0.24)
                self.move_joints(self.arm_client, self.ARM_JOINTS, q_retreat, 1.2)
                self.state = 'VERIFICAR'

            elif self.state == 'VERIFICAR':
                self.publish_state('VERIFICAR')
                self.sorted_colors.append(self.target['color'])
                elapsed = time.time() - self.obj_start_time
                self.cycle_times.append(elapsed)
                self.retries = 0
                self.get_logger().info(
                    f"Caja {self.target['color'].upper()} colocada en {elapsed:.2f}s "
                    f"({len(self.sorted_colors)}/3)."
                )
                # Return to HOME to clear camera FOV before next detection
                self.move_joints(self.arm_client, self.ARM_JOINTS, self.HOME_Q, 1.8)
                self.sleep_spin(0.8)
                if len(self.sorted_colors) >= 3:
                    self.state = 'FIN'
                else:
                    self.state = 'DETECTAR'

            elif self.state == 'RECUPERACION':
                self.publish_state('RECUPERACION')
                self.retries += 1
                for c in ('red', 'green', 'blue'):
                    self.pub_detach[c].publish(Empty())
                self.move_joints(self.grip_client, self.GRIP_JOINTS, self.GRIP_OPEN, 0.6)
                if self.retries <= self.max_retries:
                    self.get_logger().warn(f'Reintento {self.retries}/{self.max_retries}...')
                    self.state = 'HOME'
                else:
                    self.get_logger().error('Máximo de reintentos alcanzado. Finalizando.')
                    self.state = 'FIN'

            elif self.state == 'FIN':
                self.publish_state('FIN')
                total_t = time.time() - self.start_time
                avg_t = sum(self.cycle_times) / len(self.cycle_times) if self.cycle_times else 0.0
                self.get_logger().info('=============================================')
                self.get_logger().info(f'TAREA COMPLETADA: {len(self.sorted_colors)}/3 cajas clasificadas')
                self.get_logger().info(f'Orden: {self.sorted_colors}')
                self.get_logger().info(f'Tiempo promedio por objeto: {avg_t:.2f} s')
                self.get_logger().info(f'Tiempo total de corrida: {total_t:.2f} s')
                self.get_logger().info('=============================================')
                break


def main(args=None):
    rclpy.init(args=args)
    node = PickPlaceFSM()
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
