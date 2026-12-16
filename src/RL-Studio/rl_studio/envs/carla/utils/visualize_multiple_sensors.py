import glob
import os
import sys

try:
    sys.path.append(
        glob.glob(
            "../carla/dist/carla-*%d.%d-%s.egg"
            % (
                sys.version_info.major,
                sys.version_info.minor,
                "win-amd64" if os.name == "nt" else "linux-x86_64",
            )
        )[0]
    )
except IndexError:
    pass

import carla
import argparse
import random
import time
import numpy as np
import cv2

#from carla_birdeye_view import BirdViewProducer, BirdViewCropType, PixelDimensions

try:
    import pygame
    from pygame.locals import K_ESCAPE
    from pygame.locals import K_q
except ImportError:
    raise RuntimeError("cannot import pygame, make sure pygame package is installed")


class CustomTimer:
    def __init__(self):
        try:
            self.timer = time.perf_counter
        except AttributeError:
            self.timer = time.time

    def time(self):
        return self.timer()


class DisplayManager:
    def __init__(self, grid_size, window_size, headless=False):
        self.grid_size = grid_size
        self.window_size = window_size
        self.sensor_list = []
        self.headless = headless
        self.display = None
        self.font = None
        
        self.reinit()

    def reinit(self):
        if self.headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
        else:
            # Restore default driver if it was dummy
            if os.environ.get("SDL_VIDEODRIVER") == "dummy":
                os.environ.pop("SDL_VIDEODRIVER", None)

        pygame.init()
        pygame.font.init()

        try:
            self.display = pygame.display.set_mode(
                self.window_size, pygame.HWSURFACE | pygame.DOUBLEBUF
            )
        except pygame.error:
            # Fallback if display cannot be initialized (e.g. no X server)
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            pygame.display.init()
            self.display = pygame.display.set_mode(
                self.window_size, pygame.HWSURFACE | pygame.DOUBLEBUF
            )

        self.font = pygame.font.Font(None, 36)

    def set_headless(self, headless):
        if self.headless != headless:
            self.headless = headless
            self.reinit()

    def get_window_size(self):
        return [int(self.window_size[0]), int(self.window_size[1])]

    def get_display_size(self):
        return [
            int(self.window_size[0] / self.grid_size[1]),
            int(self.window_size[1] / self.grid_size[0]),
        ]

    def get_display_offset(self, gridPos):
        dis_size = self.get_display_size()
        return [int(gridPos[1] * dis_size[0]), int(gridPos[0] * dis_size[1])]

    def add_sensor(self, sensor):
        self.sensor_list.append(sensor)

    def get_sensor_list(self):
        return self.sensor_list

    def render(self, vehicle=None):
        if not self.render_enabled():
            return

        # Poll Pygame events to notify the OS window manager (X11/GNOME) that the window is active and responsive.
        # This prevents the window from being flagged as "not responding" and freezing or disappearing
        # when focus is lost (e.g. when working on another monitor).
        pygame.event.pump()

        for s in self.sensor_list:
            s.render()

        if vehicle is not None:
            self.render_vehicle_info(vehicle)

        pygame.display.flip()

    def stop_sensors(self):
        for s in self.sensor_list:
            try:
                s.stop()
            except Exception:
                pass

    def destroy(self):
        # print(f"entro en destroy()")
        for s in self.sensor_list:
            s.destroy()
        self.sensor_list = []

    def render_enabled(self):
        return self.display != None

    def render_vehicle_info(self, vehicle):
        if vehicle is None:
            return
        try:
            if hasattr(vehicle, "is_alive") and not vehicle.is_alive:
                return
        except Exception:
            return
        # Get the vehicle speed, steering angle, and acceleration
        speed_vector = vehicle.get_velocity()
        v_goal = vehicle.v_goal
        steering = vehicle.get_control().steer
        throttle = vehicle.get_control().throttle
        brake = vehicle.get_control().brake
        acceleration = vehicle.get_acceleration()
        reward = vehicle.reward
        deviation = vehicle.error

        # Calculate speed in km/h (optional)
        speed = (speed_vector.x ** 2 + speed_vector.y ** 2 + speed_vector.z ** 2)  ** 0.5
        speed_kmh = speed * 3.6  # converting m/s to km/h
        v_goal_kmh = v_goal * 3.6

        # Draw a solid black background box for the HUD text area to prevent text accumulation/bleeding
        pygame.draw.rect(self.display, (0, 0, 0), pygame.Rect(0, 0, 500, 500))

        # Prepare text surface
        if v_goal > 0.0:
            speed_text = self.font.render(f'Speed: {speed_kmh:.2f} | Goal {v_goal_kmh:.2f}', True, (255, 255, 255))
        else:
            speed_text = self.font.render(f'Speed: {speed_kmh:.2f} | Goal N/A', True, (255, 255, 255))
        steering_text = self.font.render(f'Steering: {steering:.2f}', True, (255, 255, 255))
        throttle_text = self.font.render(f'throttle: {throttle:.2f}', True, (255, 255, 255))
        brake_text = self.font.render(f'brake: {brake:.5f}', True, (255, 255, 255))
        acceleration_text = self.font.render(
            f'Acceleration: {acceleration.x:.2f}, {acceleration.y:.2f}, {acceleration.z:.2f}', True, (255, 255, 255))
        reward_text = self.font.render(
            f'Reward: {reward:.2f}', True, (255, 255, 255))
        deviation = self.font.render(
            f'Deviation: {deviation:.2f}', True, (255, 255, 255))

        # Blit the text onto the display
        self.display.blit(speed_text, (10, 10))  # position of the speed text
        self.display.blit(steering_text, (10, 50))  # position of the steering text
        self.display.blit(acceleration_text, (10, 90))  # position of the acceleration text
        self.display.blit(brake_text, (10, 130))  # position of the acceleration text
        self.display.blit(throttle_text, (10, 170))  # position of the acceleration text
        self.display.blit(reward_text, (10, 210))  # position of the acceleration text
        self.display.blit(deviation, (10, 250))  # position of the acceleration text
        # ------
        d_reward = vehicle.d_reward
        d_reward_text = self.font.render(
            f'd_reward: {d_reward:.2f}', True, (255, 255, 255))
        self.display.blit(d_reward_text, (10, 290))  # position of the acceleration text
        if v_goal > 0.0:
            v_reward = vehicle.v_component
            v_reward_text = self.font.render(
                f'v_reward: {v_reward:.2f} | {abs(v_goal_kmh - speed_kmh):.2f}', True, (255, 255, 255))
            self.display.blit(v_reward_text, (10, 330))
            v_punish = vehicle.v_punish
            v_punish_text = self.font.render(
                f'v_punish: {v_punish:.2f}', True, (255, 255, 255))
            self.display.blit(v_punish_text, (10, 370))
            zig_zag_punish = vehicle.zig_zag_punish
            zig_zag_punish_text = self.font.render(
                f'zig_zag_punish: {zig_zag_punish:.2f}', True, (255, 255, 255))
            self.display.blit(zig_zag_punish_text, (10, 410))
            lidar_dist = getattr(vehicle, 'lidar_distance', None)
            lidar_str = f'{lidar_dist:.2f} m' if lidar_dist is not None else 'N/A'
            lidar_text = self.font.render(f'LiDAR Dist: {lidar_str}', True, (255, 255, 255))
            self.display.blit(lidar_text, (10, 450))
            acc_penalty = getattr(vehicle, 'acc_penalty', None)
            acc_penalty_str = f'{acc_penalty:.2f} m' if acc_penalty is not None else 'N/A'
            acc_penalty_rendered = self.font.render(f'acc_penalty: {acc_penalty_str}', True, (255, 255, 255))
            self.display.blit(acc_penalty_rendered, (10, 490))

        else:
            # ACC mode: hide irrelevant v_reward / v_punish and show ACC headway & zig-zag
            zig_zag_punish = vehicle.zig_zag_punish
            zig_zag_punish_text = self.font.render(
                f'zig_zag_punish: {zig_zag_punish:.2f}', True, (255, 255, 255))
            self.display.blit(zig_zag_punish_text, (10, 330))
            lidar_dist = getattr(vehicle, 'lidar_distance', None)
            lidar_str = f'{lidar_dist:.2f} m' if lidar_dist is not None else 'N/A'
            lidar_text = self.font.render(f'LiDAR Dist: {lidar_str}', True, (255, 255, 255))
            self.display.blit(lidar_text, (10, 370))
            acc_penalty = getattr(vehicle, 'acc_penalty', None)
            acc_penalty_str = f'{acc_penalty:.2f} m' if acc_penalty is not None else 'N/A'
            acc_penalty_rendered = self.font.render(f'acc_penalty: {acc_penalty_str}', True, (255, 255, 255))
            self.display.blit(acc_penalty_rendered, (10, 490))
        # ------



class SensorManager:
    def __init__(
        self,
        world,
        display_man,
        sensor_type,
        transform,
        attached,
        sensor_options,
        display_pos,
        save_on_disk=False,
        client=None,
    ):
        self.step=0
        self.surface = None
        self.world = world
        self.client = client  # added for BEV
        self.display_man = display_man
        self.display_pos = display_pos
        self.save_images = save_on_disk
        self.sensor_type = sensor_type
        self.sensor = self.init_sensor(sensor_type, transform, attached, sensor_options)
        self.sensor_options = sensor_options
        self.timer = CustomTimer()
        self.time_processing = 0.0
        self.tics_processing = 0
        self.display_man.add_sensor(self)

        self.raw_data = None
        self.birdview = None
        self.front_camera = None
        self.front_camera_red_mask = None
        self.front_camera_bev = None


    def init_sensor(self, sensor_type, transform, attached, sensor_options):
        if sensor_type == "RGBCamera":
            camera_bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
            disp_size = self.display_man.get_display_size()
            # camera_bp.set_attribute("image_size_x", str(disp_size[0]))
            # camera_bp.set_attribute("image_size_y", str(disp_size[1]))
            camera_bp.set_attribute("image_size_x", "1280")
            camera_bp.set_attribute("image_size_y", "720")
            camera_bp.set_attribute("fov", "80")
            camera_bp.set_attribute("enable_postprocess_effects", "True")

            for key in sensor_options:
                camera_bp.set_attribute(key, sensor_options[key])

            camera = self.world.spawn_actor(camera_bp, transform, attach_to=attached)
            camera.listen(self.save_rgb_image)

        if sensor_type == "BIRD_VIEW":
            camera_bird = self.world.get_blueprint_library().find("sensor.camera.rgb")
            disp_size = self.display_man.get_display_size()
            camera_bird.set_attribute("image_size_x", str(disp_size[0]))
            camera_bird.set_attribute("image_size_y", str(disp_size[1]))

            for key in sensor_options:
                camera_bird.set_attribute(key, sensor_options[key])

            camera = self.world.spawn_actor(camera_bird, transform, attach_to=attached)
            camera.listen(self.save_birdview)

        elif sensor_type == "SemanticCamera":
            camera_bp = self.world.get_blueprint_library().find(
                "sensor.camera.semantic_segmentation"
            )
            # Default to 640x512 if not provided in sensor_options
            camera_bp.set_attribute("image_size_x", str(sensor_options.get("image_size_x", 640)))
            camera_bp.set_attribute("image_size_y", str(sensor_options.get("image_size_y", 512)))

            for key in sensor_options:
                camera_bp.set_attribute(key, str(sensor_options[key]))

            camera = self.world.spawn_actor(camera_bp, transform, attach_to=attached)
            camera.listen(self.save_semantic_image)

        elif sensor_type == "RedMask":
            camera_bp = self.world.get_blueprint_library().find(
                "sensor.camera.semantic_segmentation"
            )
            disp_size = self.display_man.get_display_size()
            camera_bp.set_attribute("image_size_x", str(disp_size[0]))
            camera_bp.set_attribute("image_size_y", str(disp_size[1]))

            for key in sensor_options:
                camera_bp.set_attribute(key, sensor_options[key])

            camera = self.world.spawn_actor(camera_bp, transform, attach_to=attached)
            # TODO: cambiar
            camera.listen(self.save_red_mask_semantic_image)
        return camera

    def get_sensor(self):
        return self.sensor

    def save_rgb_image(self, image):
        t_start = self.timer.time()
        self.step+=1

        self.width = image.width
        self.height = image.height
        self.fov = image.fov

        image.convert(carla.ColorConverter.Raw)
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = np.ascontiguousarray(array[:, :, :3][:, :, ::-1]).copy()

        if self.display_man.render_enabled():
            self.surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))

        t_end = self.timer.time()
        self.time_processing += t_end - t_start
        self.tics_processing += 1

        self.front_camera = array

        if self.save_images:
            cv2.imwrite(f"/home/ruben/Desktop/execution_images/{self.step}_{self.sensor_type}.png", array)

    def save_birdview(self, image):
        t_start = self.timer.time()

        image.convert(carla.ColorConverter.Raw)
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = np.ascontiguousarray(array[:, :, :3][:, :, ::-1]).copy()

        if self.display_man.render_enabled():
            self.surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))

        t_end = self.timer.time()
        self.time_processing += t_end - t_start
        self.tics_processing += 1

        self.birdview = array


    def save_semantic_image(self, image):
        t_start = self.timer.time()
        self.step+=1
        raw_copy = bytes(image.raw_data)  # Safe copy of original buffer

        self.width = image.width
        self.height = image.height
        self.fov = image.fov

        self.raw_data = {
            'frame': image.frame,
            'timestamp': image.timestamp,
            'width': image.width,
            'height': image.height,
            'fov': image.fov,
            'transform': image.transform,
            'raw_data': raw_copy
        }
        image.convert(carla.ColorConverter.CityScapesPalette)
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = np.ascontiguousarray(array[:, :, :3][:, :, ::-1]).copy()

        if self.display_man.render_enabled():
            self.surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))

        t_end = self.timer.time()
        self.time_processing += t_end - t_start
        self.tics_processing += 1
        self.front_camera = array

        if self.save_images:
            cv2.imwrite(f"/home/ruben/Desktop/execution_images/{self.step}_{self.sensor_type}.png", array)

    def save_red_mask_semantic_image(self, image):
        t_start = self.timer.time()

        image.convert(carla.ColorConverter.CityScapesPalette)
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        array = np.ascontiguousarray(array[:, :, :3][:, :, ::-1]).copy()

        hsv_nemo = cv2.cvtColor(array, cv2.COLOR_RGB2HSV)
        light_sidewalk = (151, 217, 243)
        dark_sidewalk = (153, 219, 245)

        light_pavement = (149, 127, 127)
        dark_pavement = (151, 129, 129)

        mask_sidewalk = cv2.inRange(hsv_nemo, light_sidewalk, dark_sidewalk)
        result_sidewalk = cv2.bitwise_and(array, array, mask=mask_sidewalk)

        mask_pavement = cv2.inRange(hsv_nemo, light_pavement, dark_pavement)
        result_pavement = cv2.bitwise_and(array, array, mask=mask_pavement)

        # Adjust according to your adjacency requirement.
        kernel = np.ones((3, 3), dtype=np.uint8)

        # Dilating masks to expand boundary.
        color1_mask = cv2.dilate(mask_sidewalk, kernel, iterations=1)
        color2_mask = cv2.dilate(mask_pavement, kernel, iterations=1)

        # Required points now will have both color's mask val as 255.
        common = cv2.bitwise_and(color1_mask, color2_mask)
        SOME_THRESHOLD = 10

        # Common is binary np.uint8 image, min = 0, max = 255.
        # SOME_THRESHOLD can be anything within the above range. (not needed though)
        # Extract/Use it in whatever way you want it.
        intersection_points = np.where(common > SOME_THRESHOLD)

        # Say you want these points in a list form, then you can do this.
        pts_list = [[r, c] for r, c in zip(*intersection_points)]
        # print(pts_list)

        # for x, y in pts_list:
        #    image_2[x][y] = (255, 0, 0)

        # red_line_mask = np.zeros((400, 500, 3), dtype=np.uint8)
        red_line_mask = np.zeros((image.height, image.width, 3), dtype=np.uint8)

        for x, y in pts_list:
            red_line_mask[x][y] = (255, 0, 0)

        if self.display_man.render_enabled():
            # self.surface = pygame.surfarray.make_surface(array.swapaxes(0, 1))
            self.surface = pygame.surfarray.make_surface(red_line_mask.swapaxes(0, 1))

        t_end = self.timer.time()
        self.time_processing += t_end - t_start
        self.tics_processing += 1

        self.front_camera_red_mask = red_line_mask

    def save_bev_image(self, image):
        t_start = self.timer.time()
        if self.display_man.render_enabled():
            car_bp = self.world.get_actors().filter("vehicle.*")[0]
            birdview = self.birdview_producer.produce(
                agent_vehicle=car_bp  # carla.Actor (spawned vehicle)
            )
            image = BirdViewProducer.as_rgb(birdview)
            image = np.rot90(image)

            if image.shape[0] != image.shape[1]:
                if image.shape[0] > image.shape[1]:
                    difference = image.shape[0] - image.shape[1]
                    extra_left, extra_right = int(difference / 2), int(difference / 2)
                    extra_top, extra_bottom = 0, 0
                else:
                    difference = image.shape[1] - image.shape[0]
                    extra_left, extra_right = 0, 0
                    extra_top, extra_bottom = int(difference / 2), int(difference / 2)
                image = np.pad(
                    image,
                    ((extra_top, extra_bottom), (extra_left, extra_right), (0, 0)),
                    mode="constant",
                    constant_values=0,
                )
                image = np.pad(
                    image,
                    ((100, 100), (50, 50), (0, 0)),
                    mode="constant",
                    constant_values=0,
                )

            self.surface = pygame.surfarray.make_surface(image)

        t_end = self.timer.time()
        self.time_processing += t_end - t_start
        self.tics_processing += 1

        self.front_camera_bev = image

    def render(self):
        if self.surface is not None:
            offset = self.display_man.get_display_offset(self.display_pos)
            self.display_man.display.blit(self.surface, offset)

    @property
    def is_listening(self):
        try:
            return self.sensor.is_listening
        except Exception:
            return False

    def stop(self):
        if getattr(self, "_stopped", False):
            return
        self._stopped = True
        try:
            if hasattr(self.sensor, "is_listening") and self.sensor.is_listening:
                self.sensor.stop()
            elif hasattr(self.sensor, "stop"):
                self.sensor.stop()
        except Exception:
            pass

    def destroy(self):
        # print(f"in DisplayManeger.destroy - self.sensor = {self.sensor}")
        self.stop()
        try:
            if hasattr(self.sensor, "is_alive") and not self.sensor.is_alive:
                return
            self.sensor.destroy()
        except Exception:
            pass
