import threading
import numpy as np
import rospy

from cv_bridge import CvBridge
from sensor_msgs.msg import Image as ImageROS

MAXRANGE = 8  # max length received from imageD
MINRANGE = 0


def imageMsg2Image(img, bridge):

    image = Image()

    image.width = img.width
    image.height = img.height
    image.format = "RGB8"
    image.timeStamp = img.header.stamp.secs + (img.header.stamp.nsecs * 1e-9)
    image.header_seq = img.header.seq
    image.header_stamp = img.header.stamp
    cv_image = 0
    if (img.encoding[-2:] == "C1"):
        # gray_img_buff = bridge.imgmsg_to_cv2(img, img.encoding)
        # cv_image = depthToRGB8(gray_img_buff, img.encoding)
        pass
    elif img.encoding == "rgb8":
        cv_image = np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width, 3)
    elif img.encoding == "bgr8":
        cv_image = np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width, 3)[:, :, ::-1]
    elif img.encoding in ("rgba8", "bgra8"):
        arr = np.frombuffer(img.data, dtype=np.uint8).reshape(img.height, img.width, 4)
        cv_image = arr[:, :, :3] if img.encoding == "rgba8" else arr[:, :, 2::-1]
    else:
        cv_image = bridge.imgmsg_to_cv2(img, "rgb8")
    image.data = cv_image
    return image


class Image:

    def __init__(self):

        self.height = 3  # Image height [pixels]
        self.width = 3  # Image width [pixels]
        self.timeStamp = 0  # Time stamp [s] */
        self.format = ""  # Image format string (RGB8, BGR,...)
        self.data = np.zeros((self.height, self.width, 3), np.uint8)  # The image data itself
        self.data.shape = self.height, self.width, 3
        self.header_seq = 0
        self.header_stamp = None

    def __str__(self):
        s = "Image: {\n   height: " + str(self.height) + "\n   width: " + str(self.width)
        s = s + "\n   format: " + self.format + "\n   timeStamp: " + str(self.timeStamp)
        s = s + "\n   header_seq: " + str(self.header_seq) + "\n   header_stamp: " + str(self.header_stamp)
        s = s + "\n   data: " + str(self.data) + "\n}"
        return s


class ListenerCamera:

    def __init__(self, topic):
        self.topic = topic
        self.data = Image()
        self.sub = None
        self.lock = threading.Lock()
        self.total_frames = 0

        self.bridge = CvBridge()
        self.start()

    def __callback(self, img):
        self.total_frames += 1
        image = imageMsg2Image(img, self.bridge)

        self.lock.acquire()
        self.data = image
        self.lock.release()

    def stop(self):
        self.sub.unregister()

    def start(self):
        self.sub = rospy.Subscriber(self.topic, ImageROS, self.__callback, queue_size=1, buff_size=2**24, tcp_nodelay=True)

    def getImage(self):
        self.lock.acquire()
        image = self.data
        self.lock.release()

        return image

    def getTopic(self):
        return self.topic

    def hasproxy(self):
        return hasattr(self, "sub") and self.sub
