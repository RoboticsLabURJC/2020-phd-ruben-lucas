from rl_studio.agents.tasks_type import TasksType
from rl_studio.agents.frameworks_type import FrameworksType
from rl_studio.algorithms.algorithms_type import AlgorithmsType
from rl_studio.envs.gazebo.f1.exceptions import NoValidEnvironmentType
from rl_studio.agents.tasks_type import TasksType


class Carla:
    def __new__(cls, **environment):


        if environment.get("env") in ["followlane_carla_hierarchical_acc"]:
            from rl_studio.envs.carla.followlane.followlane_carla_hierarchical_acc import FollowLaneCarlaHierarchicalACC
            return FollowLaneCarlaHierarchicalACC(**environment)

        if environment.get("env") in ["followlane_carla_s2r_acc_shield", "follow_lane_carla_s2r_acc_shield"]:
            from rl_studio.envs.carla.followlane.followlane_carla_s2r_acc_shield import FollowLaneCarlaS2RACCShield
            return FollowLaneCarlaS2RACCShield(**environment)

        if environment.get("env") in ["followlane_carla_s2r_acc_jsrl"]:
            from rl_studio.envs.carla.followlane.followlane_carla_s2r_jsrl import FollowLaneCarlaS2RACCJSRL
            return FollowLaneCarlaS2RACCJSRL(**environment)

        if environment.get("env") in ["followlane_carla_s2r_acc_sota", "follow_lane_carla_s2r_acc_sota"]:
            from rl_studio.envs.carla.followlane.followlane_carla_s2r_acc_sota import FollowLaneCarlaS2RACCSota
            return FollowLaneCarlaS2RACCSota(**environment)

        if environment.get("env") in ["followlane_carla_s2r_acc", "follow_lane_carla_s2r_acc", "follo_lane_carla_s2r_acc"]:
            from rl_studio.envs.carla.followlane.followlane_carla_s2r_acc import FollowLaneCarlaS2RACC
            return FollowLaneCarlaS2RACC(**environment)

        if environment.get("env") in ["followlane_carla_s2r", "follolane_carla_s2r", "follow_lane_carla_s2r", "follo_lane_carla_s2r"]:
            from rl_studio.envs.carla.followlane.followlane_carla_s2r import FollowLaneCarlaS2R
            return FollowLaneCarlaS2R(**environment)

        if environment.get("env") == "follow_lane_raw_yolop_cnn":
            from rl_studio.envs.carla.followlane.followlane_carla_sb_3_raw_yolop_cnn import FollowLaneStaticWeatherNoTrafficRawYolopCNN
            return FollowLaneStaticWeatherNoTrafficRawYolopCNN(**environment)

        if environment.get("env") == "follow_lane_carla_geometric":
            from rl_studio.envs.carla.followlane.followlane_carla_sb_3_geometric import FollowLaneStaticWeatherNoTrafficGeometric
            return FollowLaneStaticWeatherNoTrafficGeometric(**environment)

        if environment.get("env") == "follow_lane_carla_bev_sac":
            from rl_studio.envs.carla.followlane.followlane_carla_bev_sac import FollowLaneCarlaBevSAC
            return FollowLaneCarlaBevSAC(**environment)

        if environment.get("env") == "follow_lane_segformer":
            from rl_studio.envs.carla.followlane.followlane_carla_sb_3_segformer import FollowLaneStaticWeatherNoTrafficSegformer
            return FollowLaneStaticWeatherNoTrafficSegformer(**environment)

        if environment.get("env") == "follow_lane_multi_line":
            from rl_studio.envs.carla.followlane.followlane_carla_sb_3_multi_line import FollowLaneStaticWeatherNoTrafficMultiLine
            return FollowLaneStaticWeatherNoTrafficMultiLine(**environment)

        algorithm = environment["algorithm"]
        task = environment["task"]
        app_states = environment.get("appended_states")
        framework = environment["framework"]
        weather = environment["weather"]
        traffic_pedestrians = environment["traffic_pedestrians"]

        if (framework == "baselines"
            and task == TasksType.ACC.value):
        # if framework == FrameworksType.BASELINES:
            from rl_studio.envs.carla.acc.acc_carla_sb_3 import (
                FollowLaneStaticWeatherNoTraffic,
            )

            return FollowLaneStaticWeatherNoTraffic(**environment)

        if (framework == "baselines"
            and app_states >= 3):
        # if framework == FrameworksType.BASELINES:
            from rl_studio.envs.carla.followlane.followlane_carla_sb_3 import (
                FollowLaneStaticWeatherNoTraffic,
            )

            return FollowLaneStaticWeatherNoTraffic(**environment)

        if (framework == "baselines_yolop"
            and app_states >= 3):
        # if framework == FrameworksType.BASELINES:
            from rl_studio.envs.carla.followlane.followlane_carla_yolop import (
                FollowLaneStaticWeatherNoTraffic,
            )

            return FollowLaneStaticWeatherNoTraffic(**environment)

        if (framework == "baselines_2_networks"):
        # if framework == FrameworksType.BASELINES:
            from rl_studio.envs.carla.followlane.followlane_carla_sb_3_states_2_networks import (
                FollowLaneStaticWeatherNoTraffic,
            )

            return FollowLaneStaticWeatherNoTraffic(**environment)


        if (framework == "baselines_2_simple_networks"):
        # if framework == FrameworksType.BASELINES:
            from rl_studio.envs.carla.followlane.followlane_carla_sb_3_states_2_simple_networks import (
                FollowLaneStaticWeatherNoTraffic,
            )

            return FollowLaneStaticWeatherNoTraffic(**environment)

        elif framework == "baselines":
            from rl_studio.envs.carla.followlane.followlane_carla import (
                FollowLaneStaticWeatherNoTraffic,
            )

            return FollowLaneStaticWeatherNoTraffic(**environment)

        elif (
            task == TasksType.FOLLOWLANECARLA.value
            and algorithm == AlgorithmsType.QLEARN.value
            and weather != "dynamic"
            and traffic_pedestrians is False
        ):
            from rl_studio.envs.carla.followlane.followlane_qlearn import (
                FollowLaneQlearnStaticWeatherNoTraffic,
            )

            return FollowLaneQlearnStaticWeatherNoTraffic(**environment)

        elif (
            task == TasksType.FOLLOWLANECARLA.value
            and algorithm == AlgorithmsType.PPO_CONTINIUOUS.value
            and weather != "dynamic"
            and traffic_pedestrians is False
        ):
            #TODO OJO! Modified for testing ppo auto carla follow lane
            # from rl_studio.envs.carla.followlane.followlane_carla import (
            from rl_studio.envs.carla.followlane.followlane_carla_sb import (
                FollowLaneStaticWeatherNoTraffic,
            )

            return FollowLaneStaticWeatherNoTraffic(**environment)

        elif (
            task == TasksType.FOLLOWLANECARLA.value
            and algorithm == AlgorithmsType.DDPG.value
            and weather != "dynamic"
            and traffic_pedestrians is False
        ):
            from rl_studio.envs.carla.followlane.followlane_carla import (
                FollowLaneStaticWeatherNoTraffic,
            )

            return FollowLaneStaticWeatherNoTraffic(**environment)

        elif (
            task == TasksType.FOLLOWLANECARLA.value
            and algorithm in [AlgorithmsType.MANUAL.value, AlgorithmsType.AUTO.value]
            and weather != "dynamic"
            and traffic_pedestrians is False
        ):
            from rl_studio.envs.carla.followlane.followlane_carla_sb_3 import (
                FollowLaneStaticWeatherNoTraffic,
            )

            return FollowLaneStaticWeatherNoTraffic(**environment)

        else:
            raise NoValidEnvironmentType(task)
