import threading
import signal
import time
from math import sin, cos

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.exceptions import ROSInterruptException

from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError
from nav2_msgs.action import NavigateToPose


class Robot(Node):
    def __init__(self):
        super().__init__('robot')

        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        self.rate = self.create_rate(10)

        self.bridge = CvBridge()
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.callback,
            10
        )
        self.subscription

        self.action_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        self.sensitivity = 10
        self.min_area = 300

        self.red_seen = False
        self.green_seen = False
        self.blue_seen = False

        self.blue_found = False
        self.blue_area = 0
        self.blue_cx = None
        self.image_width = 320

        self.state = 'EXPLORE'
        self.reached_blue = False

        self.target_area = 375000
        self.required_close_frames = 4
        self.close_frame_count = 0
        self.center_tolerance = 60
        self.blue_lost_count = 0
        self.max_blue_lost_frames = 8

        self.navigating = False
        self.current_goal_handle = None
        self.current_waypoint_index = 0
        self.next_goal_time = 0.0
        self.goal_retry_delay = 1.0
        self.nav_warning_counter = 0

        self.search_waypoints = [
            (-9.68, 2.64, -1.48461),
            (-8.32, -13.1, 0.07067),
            (7.22, -12.0, 2.72942),
            (0.976, -9.27, 1.95991),
        ]

        cv2.namedWindow('camera_Feed', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('camera_Feed', 320, 240)

        cv2.namedWindow('filtered_Feed', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('filtered_Feed', 320, 240)

    def callback(self, data):
        try:
            image = self.bridge.imgmsg_to_cv2(data, 'bgr8')
        except CvBridgeError as e:
            print(e)
            return

        self.image_width = image.shape[1]

        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        hsv_green_lower = np.array([60 - self.sensitivity, 100, 100])
        hsv_green_upper = np.array([60 + self.sensitivity, 255, 255])

        hsv_blue_lower = np.array([120 - self.sensitivity, 100, 100])
        hsv_blue_upper = np.array([120 + self.sensitivity, 255, 255])

        hsv_red_lower_1 = np.array([0, 100, 100])
        hsv_red_upper_1 = np.array([self.sensitivity, 255, 255])

        hsv_red_lower_2 = np.array([180 - self.sensitivity, 100, 100])
        hsv_red_upper_2 = np.array([180, 255, 255])

        green_mask = cv2.inRange(hsv_image, hsv_green_lower, hsv_green_upper)
        blue_mask = cv2.inRange(hsv_image, hsv_blue_lower, hsv_blue_upper)

        red_mask_1 = cv2.inRange(hsv_image, hsv_red_lower_1, hsv_red_upper_1)
        red_mask_2 = cv2.inRange(hsv_image, hsv_red_lower_2, hsv_red_upper_2)
        red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

        rg_mask = cv2.bitwise_or(red_mask, green_mask)
        rgb_mask = cv2.bitwise_or(rg_mask, blue_mask)
        filtered_image = cv2.bitwise_and(image, image, mask=rgb_mask)

        self.blue_found = False
        self.blue_area = 0
        self.blue_cx = None

        red_found_now = False
        green_found_now = False
        blue_found_now = False

        red_contours, _ = cv2.findContours(
            red_mask,
            mode=cv2.RETR_TREE,
            method=cv2.CHAIN_APPROX_SIMPLE
        )

        if len(red_contours) > 0:
            c = max(red_contours, key=cv2.contourArea)

            if cv2.contourArea(c) > self.min_area:
                (x, y), radius = cv2.minEnclosingCircle(c)
                center = (int(x), int(y))
                radius = int(radius)

                cv2.circle(image, center, radius, (0, 0, 255), 2)
                cv2.putText(
                    image,
                    'RED',
                    (center[0] - 20, center[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )
                red_found_now = True

        green_contours, _ = cv2.findContours(
            green_mask,
            mode=cv2.RETR_TREE,
            method=cv2.CHAIN_APPROX_SIMPLE
        )

        if len(green_contours) > 0:
            c = max(green_contours, key=cv2.contourArea)

            if cv2.contourArea(c) > self.min_area:
                (x, y), radius = cv2.minEnclosingCircle(c)
                center = (int(x), int(y))
                radius = int(radius)

                cv2.circle(image, center, radius, (0, 255, 0), 2)
                cv2.putText(
                    image,
                    'GREEN',
                    (center[0] - 30, center[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )
                green_found_now = True

        blue_contours, _ = cv2.findContours(
            blue_mask,
            mode=cv2.RETR_TREE,
            method=cv2.CHAIN_APPROX_SIMPLE
        )

        if len(blue_contours) > 0:
            c = max(blue_contours, key=cv2.contourArea)
            area = cv2.contourArea(c)

            if area > self.min_area:
                M = cv2.moments(c)

                if M['m00'] != 0:
                    self.blue_cx = int(M['m10'] / M['m00'])

                (x, y), radius = cv2.minEnclosingCircle(c)
                center = (int(x), int(y))
                radius = int(radius)

                cv2.circle(image, center, radius, (255, 0, 0), 2)
                cv2.putText(
                    image,
                    'BLUE',
                    (center[0] - 25, center[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2
                )

                self.blue_found = True
                self.blue_area = area
                blue_found_now = True

        if red_found_now and not self.red_seen:
            self.red_seen = True

        if green_found_now and not self.green_seen:
            self.green_seen = True

        if blue_found_now and not self.blue_seen:
            self.blue_seen = True

        cv2.putText(image, f'R:{self.red_seen} G:{self.green_seen} B:{self.blue_seen}', (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(image, f'{self.state}', (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(image, f'Blue:{int(self.blue_area)}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('camera_Feed', image)
        cv2.imshow('filtered_Feed', filtered_image)
        cv2.waitKey(3)

    def walk_forward(self):
        desired_velocity = Twist()
        desired_velocity.linear.x = 0.25

        for _ in range(3):
            self.publisher.publish(desired_velocity)
            self.rate.sleep()

    def walk_backward(self):
        desired_velocity = Twist()
        desired_velocity.linear.x = -0.18

        for _ in range(2):
            self.publisher.publish(desired_velocity)
            self.rate.sleep()

    def turn_left(self):
        desired_velocity = Twist()
        desired_velocity.angular.z = 0.35

        for _ in range(2):
            self.publisher.publish(desired_velocity)
            self.rate.sleep()

    def turn_right(self):
        desired_velocity = Twist()
        desired_velocity.angular.z = -0.35

        for _ in range(2):
            self.publisher.publish(desired_velocity)
            self.rate.sleep()

    def forward_left(self):
        desired_velocity = Twist()
        desired_velocity.linear.x = 0.14
        desired_velocity.angular.z = 0.08

        for _ in range(2):
            self.publisher.publish(desired_velocity)
            self.rate.sleep()

    def forward_right(self):
        desired_velocity = Twist()
        desired_velocity.linear.x = 0.14
        desired_velocity.angular.z = -0.08

        for _ in range(2):
            self.publisher.publish(desired_velocity)
            self.rate.sleep()

    def stop(self):
        desired_velocity = Twist()
        self.publisher.publish(desired_velocity)

    def nav2_ready(self):
        ready = self.action_client.wait_for_server(timeout_sec=0.2)

        if not ready:
            self.nav_warning_counter += 1
        else:
            self.nav_warning_counter = 0

        return ready

    def send_goal(self, x, y, yaw):
        if not self.nav2_ready():
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()

        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y
        goal_msg.pose.pose.orientation.z = sin(yaw / 2.0)
        goal_msg.pose.pose.orientation.w = cos(yaw / 2.0)

        self.navigating = True

        self.send_goal_future = self.action_client.send_goal_async(
            goal_msg,
            feedback_callback=self.feedback_callback
        )
        self.send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        goal_handle = future.result()

        if not goal_handle.accepted:
            self.navigating = False
            self.current_goal_handle = None
            self.current_waypoint_index = (self.current_waypoint_index + 1) % len(self.search_waypoints)
            self.next_goal_time = time.time() + self.goal_retry_delay
            return

        self.current_goal_handle = goal_handle
        self.get_result_future = goal_handle.get_result_async()
        self.get_result_future.add_done_callback(self.get_result_callback)

    def get_result_callback(self, future):
        self.navigating = False
        self.current_goal_handle = None

        if self.state == 'EXPLORE':
            self.current_waypoint_index = (self.current_waypoint_index + 1) % len(self.search_waypoints)
            self.next_goal_time = time.time()

    def feedback_callback(self, feedback_msg):
        pass

    def cancel_navigation(self):
        if self.current_goal_handle is not None:
            self.current_goal_handle.cancel_goal_async()

        self.navigating = False
        self.current_goal_handle = None

    def control_step(self):
        if self.state == 'DONE':
            self.stop()
            return

        if self.state == 'EXPLORE':
            if self.red_seen and self.green_seen and self.blue_seen and self.blue_found:
                self.cancel_navigation()
                self.stop()
                self.state = 'APPROACH_BLUE'
                self.blue_lost_count = 0
                self.close_frame_count = 0
                return

            if self.navigating:
                return

            if time.time() < self.next_goal_time:
                return

            if len(self.search_waypoints) > 0:
                x, y, yaw = self.search_waypoints[self.current_waypoint_index]
                self.send_goal(x, y, yaw)
                return

        if self.state == 'APPROACH_BLUE':
            if not self.blue_found:
                self.blue_lost_count += 1

                if self.blue_lost_count > self.max_blue_lost_frames:
                    self.stop()
                    self.state = 'EXPLORE'
                    self.close_frame_count = 0
                    self.next_goal_time = time.time()
                return

            self.blue_lost_count = 0

            if self.blue_area > self.target_area * 1.12:
                self.close_frame_count = 0
                self.walk_backward()
                return

            if self.blue_area >= self.target_area:
                self.close_frame_count += 1
                self.stop()

                if self.close_frame_count >= self.required_close_frames:
                    self.reached_blue = True
                    self.state = 'DONE'
                return

            self.close_frame_count = 0

            if self.blue_cx is None:
                return

            image_center_x = self.image_width // 2
            error_x = self.blue_cx - image_center_x

            if abs(error_x) > 140:
                if error_x < 0:
                    self.turn_left()
                else:
                    self.turn_right()
                return

            if error_x < -self.center_tolerance:
                self.forward_left()
            elif error_x > self.center_tolerance:
                self.forward_right()
            else:
                self.walk_forward()

    def cleanup(self):
        self.cancel_navigation()
        self.stop()
        cv2.destroyAllWindows()


def main():
    def signal_handler(sig, frame):
        robot.cleanup()
        rclpy.shutdown()

    rclpy.init(args=None)
    robot = Robot()

    signal.signal(signal.SIGINT, signal_handler)
    thread = threading.Thread(target=rclpy.spin, args=(robot,), daemon=True)
    thread.start()

    try:
        while rclpy.ok():
            robot.control_step()
            robot.rate.sleep()
    except ROSInterruptException:
        pass

    robot.cleanup()
    robot.destroy_node()

    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()