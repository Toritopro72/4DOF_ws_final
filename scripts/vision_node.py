#!/usr/bin/env python3
import json
import time
import numpy as np
import cv2

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from geometry_msgs.msg import PointStamped, TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener, TransformBroadcaster
import tf2_geometry_msgs


class SyntheticMLPClassifier:
    """Lightweight 2-layer Neural Network (MLP) trained on synthetic Gazebo color/lighting data."""

    CLASSES = ['red', 'green', 'blue']

    def __init__(self):
        rng = np.random.default_rng(42)
        # Generate synthetic RGB+HSV normalized features under varied Gazebo lighting
        X_list, y_list = [], []
        base_rgbs = [
            np.array([0.90, 0.10, 0.10]),  # red
            np.array([0.10, 0.85, 0.14]),  # green
            np.array([0.10, 0.20, 0.90]),  # blue
        ]
        for cls_idx, base in enumerate(base_rgbs):
            for _ in range(120):
                scale = rng.uniform(0.45, 1.15)
                noise = rng.normal(0.0, 0.05, size=3)
                rgb = np.clip(base * scale + noise, 0.0, 1.0)
                X_list.append(rgb)
                y_list.append(cls_idx)
        X = np.array(X_list, dtype=np.float64)
        y = np.array(y_list, dtype=np.int64)

        # 3 -> 12 -> 3 MLP trained via gradient descent
        self.W1 = rng.normal(0, 0.5, size=(3, 12))
        self.b1 = np.zeros(12)
        self.W2 = rng.normal(0, 0.5, size=(12, 3))
        self.b2 = np.zeros(3)

        Y_oh = np.eye(3)[y]
        lr = 0.25
        for _ in range(300):
            h = np.maximum(0.0, X @ self.W1 + self.b1)
            logits = h @ self.W2 + self.b2
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            dlogits = (probs - Y_oh) / len(X)
            dW2 = h.T @ dlogits
            db2 = dlogits.sum(axis=0)
            dh = dlogits @ self.W2.T
            dh[h <= 0] = 0.0
            dW1 = X.T @ dh
            db1 = dh.sum(axis=0)
            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1

    def predict(self, rgb_mean_01: np.ndarray):
        h = np.maximum(0.0, rgb_mean_01 @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        logits -= np.max(logits)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        idx = int(np.argmax(probs))
        return self.CLASSES[idx], float(probs[idx])


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')
        self.camera_height = 0.95
        self.box_center_z = 0.03
        self.fx = self.fy = self.cx = self.cy = None
        self.ai_clf = SyntheticMLPClassifier()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = TransformBroadcaster(self)

        self.create_subscription(CameraInfo, '/camera/camera_info', self.info_cb, 10)
        self.create_subscription(Image, '/camera/image_raw', self.image_cb, 10)

        self.pub_objects = self.create_publisher(String, '/detected_objects', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/vision_markers', 10)
        self.pub_debug = self.create_publisher(Image, '/camera/debug_image', 10)

        self.frame_count = 0
        self.classic_times = []
        self.ai_times = []
        self.agreements = 0
        self.total_preds = 0
        self.get_logger().info('VisionNode initialized (Classic HSV + MLP AI Classifier + TF2).')

    def info_cb(self, msg: CameraInfo):
        if self.fx is None:
            self.fx = msg.k[0]
            self.fy = msg.k[4]
            self.cx = msg.k[2]
            self.cy = msg.k[5]
            self.get_logger().info(
                f'Camera intrinsics loaded: fx={self.fx:.1f}, fy={self.fy:.1f}, cx={self.cx:.1f}, cy={self.cy:.1f}'
            )

    def image_cb(self, msg: Image):
        if self.fx is None:
            return
        if msg.encoding not in ('rgb8', 'bgr8'):
            return

        img = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3)).copy()
        rgb = img if msg.encoding == 'rgb8' else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        t0 = time.perf_counter()
        masks = {
            'red': cv2.bitwise_or(
                cv2.inRange(hsv, np.array([0, 100, 70]), np.array([10, 255, 255])),
                cv2.inRange(hsv, np.array([170, 100, 70]), np.array([180, 255, 255])),
            ),
            'green': cv2.inRange(hsv, np.array([40, 80, 60]), np.array([85, 255, 255])),
            'blue': cv2.inRange(hsv, np.array([100, 90, 60]), np.array([135, 255, 255])),
        }

        detections = []
        color_bgr = {'red': (0, 0, 255), 'green': (0, 220, 0), 'blue': (255, 80, 0)}
        color_rgba = {
            'red': (0.95, 0.1, 0.1, 0.9),
            'green': (0.1, 0.9, 0.15, 0.9),
            'blue': (0.1, 0.25, 0.95, 0.9),
        }

        ai_elapsed_ms = 0.0
        for classic_label, mask in masks.items():
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            if area < 150:
                continue

            x_px, y_px, w_px, h_px = cv2.boundingRect(cnt)
            M = cv2.moments(cnt)
            if M['m00'] == 0:
                continue
            u = M['m10'] / M['m00']
            v = M['m01'] / M['m00']

            # AI classification on ROI mean RGB
            t_ai0 = time.perf_counter()
            roi_rgb = rgb[y_px:y_px + h_px, x_px:x_px + w_px]
            mean_rgb = roi_rgb.reshape(-1, 3).mean(axis=0) / 255.0
            ai_label, ai_conf = self.ai_clf.predict(mean_rgb)
            ai_elapsed_ms += (time.perf_counter() - t_ai0) * 1000.0

            self.total_preds += 1
            if ai_label == classic_label:
                self.agreements += 1

            # Project pixel (u, v) to 3D in camera_optical_frame
            depth = self.camera_height - self.box_center_z
            pt_cam = PointStamped()
            pt_cam.header.frame_id = 'camera_optical_frame'
            pt_cam.header.stamp = rclpy.time.Time().to_msg()
            pt_cam.point.x = float((u - self.cx) * depth / self.fx)
            pt_cam.point.y = float((v - self.cy) * depth / self.fy)
            pt_cam.point.z = float(depth)

            try:
                tf = self.tf_buffer.lookup_transform('base_link', 'camera_optical_frame', rclpy.time.Time())
                pt_base = tf2_geometry_msgs.do_transform_point(pt_cam, tf)
                bx, by, bz = pt_base.point.x, pt_base.point.y, self.box_center_z
            except Exception:
                continue

            # Broadcast TF frame for detected object
            t_msg = TransformStamped()
            t_msg.header.stamp = self.get_clock().now().to_msg()
            t_msg.header.frame_id = 'base_link'
            t_msg.child_frame_id = f'detected_{ai_label}'
            t_msg.transform.translation.x = float(bx)
            t_msg.transform.translation.y = float(by)
            t_msg.transform.translation.z = float(bz)
            t_msg.transform.rotation.w = 1.0
            self.tf_broadcaster.sendTransform(t_msg)

            detections.append({
                'color': ai_label,
                'classic_color': classic_label,
                'ai_conf': round(ai_conf, 3),
                'x': round(float(bx), 4),
                'y': round(float(by), 4),
                'z': round(float(bz), 4),
            })

            cv2.rectangle(bgr, (x_px, y_px), (x_px + w_px, y_px + h_px), color_bgr[ai_label], 2)
            cv2.putText(
                bgr,
                f'{ai_label.upper()} ({ai_conf*100:.0f}%)',
                (x_px, max(15, y_px - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color_bgr[ai_label],
                2,
            )

        classic_ms = (time.perf_counter() - t0) * 1000.0 - ai_elapsed_ms
        self.classic_times.append(max(classic_ms, 0.01))
        self.ai_times.append(max(ai_elapsed_ms, 0.01))
        self.frame_count += 1

        if self.frame_count % 75 == 0 and self.total_preds > 0:
            avg_c = float(np.mean(self.classic_times[-75:]))
            avg_a = float(np.mean(self.ai_times[-75:]))
            acc = 100.0 * self.agreements / self.total_preds
            self.get_logger().info(
                f'[CV vs IA] Classic HSV: {avg_c:.2f} ms | MLP AI: {avg_a:.3f} ms | Agreement: {acc:.1f}% | Active boxes: {len(detections)}'
            )

        # Publish JSON detections
        out_msg = String()
        out_msg.data = json.dumps(detections)
        self.pub_objects.publish(out_msg)

        # Publish RViz MarkerArray
        ma = MarkerArray()
        clear_m = Marker()
        clear_m.action = Marker.DELETEALL
        ma.markers.append(clear_m)
        now = self.get_clock().now().to_msg()
        for idx, d in enumerate(detections):
            m = Marker()
            m.header.frame_id = 'base_link'
            m.header.stamp = now
            m.ns = 'detected_boxes'
            m.id = idx + 1
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = d['x']
            m.pose.position.y = d['y']
            m.pose.position.z = d['z']
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = m.scale.z = 0.065
            r, g, b, a = color_rgba[d['color']]
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, a
            ma.markers.append(m)
        self.pub_markers.publish(ma)

        # Publish debug image
        dbg = Image()
        dbg.header = msg.header
        dbg.height, dbg.width = bgr.shape[:2]
        dbg.encoding = 'bgr8'
        dbg.step = dbg.width * 3
        dbg.data = bgr.tobytes()
        self.pub_debug.publish(dbg)


def main(args=None):
    rclpy.init(args=args)
    node = VisionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
