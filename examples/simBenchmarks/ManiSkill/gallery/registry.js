const registry = {
  "scenes": [
    "ArchitecTHOR",
    "ReplicaCAD",
    "ReplicaCADPrepareGroceriesTrain",
    "ReplicaCADPrepareGroceriesVal",
    "ReplicaCADSetTableTrain",
    "ReplicaCADSetTableVal",
    "ReplicaCADTidyHouseTrain",
    "ReplicaCADTidyHouseVal"
  ],
  "policies": [
    "hold",
    "pick",
    "push",
    "random",
    "table"
  ],
  "solvers": [
    "feedback",
    "motionplanning",
    "teleop"
  ],
  "tasks": {
    "AnymalC-Reach-v1": {
      "robots": [
        "anymal_c",
        "unitree_go2_simplified_locomotion"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.tasks.quadruped.quadruped_reach"
    },
    "AnymalC-Spin-v1": {
      "robots": [
        "anymal_c",
        "unitree_go2_simplified_locomotion"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.tasks.quadruped.quadruped_spin"
    },
    "ArchitecTHOR_SceneManipulation-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.scenes.base_env"
    },
    "AssemblingKits-v1": {
      "robots": [
        "panda_wristcam"
      ],
      "steps": 200,
      "assets": [
        "assembling_kits"
      ],
      "module": "mani_skill.envs.tasks.tabletop.assembling_kits"
    },
    "DrawSVG-v1": {
      "robots": null,
      "steps": 500,
      "assets": [],
      "module": "mani_skill.envs.tasks.drawing.draw_svg"
    },
    "DrawTriangle-v1": {
      "robots": null,
      "steps": 300,
      "assets": [],
      "module": "mani_skill.envs.tasks.drawing.draw_triangle"
    },
    "Empty-v1": {
      "robots": null,
      "steps": 200000,
      "assets": [],
      "module": "mani_skill.envs.tasks.empty_env"
    },
    "FMBAssembly1Easy-v1": {
      "robots": [
        "panda"
      ],
      "steps": 500,
      "assets": [],
      "module": "mani_skill.envs.tasks.fmb.fmb"
    },
    "InsertFlower-v1": {
      "robots": null,
      "steps": 300,
      "assets": [
        "oakink-v2"
      ],
      "module": "mani_skill.envs.tasks.dexterity.insert_flower"
    },
    "LiftPegUpright-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 50,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.lift_peg_upright"
    },
    "MS-AntRun-v1": {
      "robots": null,
      "steps": 1000,
      "assets": [],
      "module": "mani_skill.envs.tasks.control.ant"
    },
    "MS-AntWalk-v1": {
      "robots": null,
      "steps": 1000,
      "assets": [],
      "module": "mani_skill.envs.tasks.control.ant"
    },
    "MS-CartpoleBalance-v1": {
      "robots": null,
      "steps": 1000,
      "assets": [],
      "module": "mani_skill.envs.tasks.control.cartpole"
    },
    "MS-CartpoleSwingUp-v1": {
      "robots": null,
      "steps": 1000,
      "assets": [],
      "module": "mani_skill.envs.tasks.control.cartpole"
    },
    "MS-HopperHop-v1": {
      "robots": null,
      "steps": 600,
      "assets": [],
      "module": "mani_skill.envs.tasks.control.hopper"
    },
    "MS-HopperStand-v1": {
      "robots": null,
      "steps": 600,
      "assets": [],
      "module": "mani_skill.envs.tasks.control.hopper"
    },
    "MS-HumanoidRun-v1": {
      "robots": null,
      "steps": 1000,
      "assets": [],
      "module": "mani_skill.envs.tasks.control.humanoid"
    },
    "MS-HumanoidStand-v1": {
      "robots": null,
      "steps": 1000,
      "assets": [],
      "module": "mani_skill.envs.tasks.control.humanoid"
    },
    "MS-HumanoidWalk-v1": {
      "robots": null,
      "steps": 1000,
      "assets": [],
      "module": "mani_skill.envs.tasks.control.humanoid"
    },
    "OpenCabinetDoor-v1": {
      "robots": [
        "fetch"
      ],
      "steps": 100,
      "assets": [],
      "module": "mani_skill.envs.tasks.mobile_manipulation.open_cabinet_drawer"
    },
    "OpenCabinetDrawer-v1": {
      "robots": [
        "fetch"
      ],
      "steps": 100,
      "assets": [
        "partnet_mobility_cabinet"
      ],
      "module": "mani_skill.envs.tasks.mobile_manipulation.open_cabinet_drawer"
    },
    "PegInsertionSide-v1": {
      "robots": [
        "panda_wristcam"
      ],
      "steps": 100,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.peg_insertion_side"
    },
    "PickClutterYCB-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 100,
      "assets": [
        "ycb",
        "pick_clutter_ycb_configs"
      ],
      "module": "mani_skill.envs.tasks.tabletop.pick_clutter_ycb"
    },
    "PickCube-v1": {
      "robots": [
        "panda",
        "fetch",
        "xarm6_robotiq",
        "so100",
        "widowxai"
      ],
      "steps": 50,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.pick_cube"
    },
    "PickCubeSO100-v1": {
      "robots": [
        "so100"
      ],
      "steps": 50,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.pick_cube"
    },
    "PickCubeWidowXAI-v1": {
      "robots": [
        "widowxai"
      ],
      "steps": 50,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.pick_cube"
    },
    "PickSingleYCB-v1": {
      "robots": [
        "panda",
        "panda_wristcam",
        "fetch"
      ],
      "steps": 50,
      "assets": [
        "ycb"
      ],
      "module": "mani_skill.envs.tasks.tabletop.pick_single_ycb"
    },
    "PlaceSphere-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 50,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.place_sphere"
    },
    "PlugCharger-v1": {
      "robots": [
        "panda_wristcam"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.plug_charger"
    },
    "PokeCube-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 50,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.poke_cube"
    },
    "PullCube-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 50,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.pull_cube"
    },
    "PullCubeTool-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 100,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.pull_cube_tool"
    },
    "PushCube-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 50,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.push_cube"
    },
    "PushT-v1": {
      "robots": [
        "panda_stick"
      ],
      "steps": 100,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.push_t"
    },
    "PutCarrotOnPlateInScene-v1": {
      "robots": null,
      "steps": 60,
      "assets": [
        "bridge_v2_real2sim"
      ],
      "module": "mani_skill.envs.tasks.digital_twins.bridge_dataset_eval.put_on_in_scene"
    },
    "PutEggplantInBasketScene-v1": {
      "robots": null,
      "steps": 120,
      "assets": [
        "bridge_v2_real2sim"
      ],
      "module": "mani_skill.envs.tasks.digital_twins.bridge_dataset_eval.put_on_in_scene"
    },
    "PutSpoonOnTableClothInScene-v1": {
      "robots": null,
      "steps": 60,
      "assets": [
        "bridge_v2_real2sim"
      ],
      "module": "mani_skill.envs.tasks.digital_twins.bridge_dataset_eval.put_on_in_scene"
    },
    "ReplicaCADPrepareGroceriesTrain_SceneManipulation-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.scenes.base_env"
    },
    "ReplicaCADPrepareGroceriesVal_SceneManipulation-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.scenes.base_env"
    },
    "ReplicaCADSetTableTrain_SceneManipulation-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.scenes.base_env"
    },
    "ReplicaCADSetTableVal_SceneManipulation-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.scenes.base_env"
    },
    "ReplicaCADTidyHouseTrain_SceneManipulation-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.scenes.base_env"
    },
    "ReplicaCADTidyHouseVal_SceneManipulation-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.scenes.base_env"
    },
    "ReplicaCAD_SceneManipulation-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.scenes.base_env"
    },
    "RoboCasaKitchen-v1": {
      "robots": [
        "fetch",
        "none"
      ],
      "steps": 100,
      "assets": [
        "RoboCasa"
      ],
      "module": "mani_skill.envs.tasks.mobile_manipulation.robocasa.kitchen"
    },
    "RollBall-v1": {
      "robots": [
        "panda"
      ],
      "steps": 80,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.roll_ball"
    },
    "RotateSingleObjectInHandLevel0-v1": {
      "robots": null,
      "steps": 300,
      "assets": [],
      "module": "mani_skill.envs.tasks.dexterity.rotate_single_object_in_hand"
    },
    "RotateSingleObjectInHandLevel1-v1": {
      "robots": null,
      "steps": 300,
      "assets": [],
      "module": "mani_skill.envs.tasks.dexterity.rotate_single_object_in_hand"
    },
    "RotateSingleObjectInHandLevel2-v1": {
      "robots": null,
      "steps": 300,
      "assets": [
        "ycb"
      ],
      "module": "mani_skill.envs.tasks.dexterity.rotate_single_object_in_hand"
    },
    "RotateSingleObjectInHandLevel3-v1": {
      "robots": null,
      "steps": 300,
      "assets": [
        "ycb"
      ],
      "module": "mani_skill.envs.tasks.dexterity.rotate_single_object_in_hand"
    },
    "RotateValveLevel0-v1": {
      "robots": null,
      "steps": 80,
      "assets": [],
      "module": "mani_skill.envs.tasks.dexterity.rotate_valve"
    },
    "RotateValveLevel1-v1": {
      "robots": null,
      "steps": 150,
      "assets": [],
      "module": "mani_skill.envs.tasks.dexterity.rotate_valve"
    },
    "RotateValveLevel2-v1": {
      "robots": null,
      "steps": 150,
      "assets": [],
      "module": "mani_skill.envs.tasks.dexterity.rotate_valve"
    },
    "RotateValveLevel3-v1": {
      "robots": null,
      "steps": 150,
      "assets": [],
      "module": "mani_skill.envs.tasks.dexterity.rotate_valve"
    },
    "RotateValveLevel4-v1": {
      "robots": null,
      "steps": 300,
      "assets": [],
      "module": "mani_skill.envs.tasks.dexterity.rotate_valve"
    },
    "SO100GraspCube-v1": {
      "robots": [
        "so100"
      ],
      "steps": 64,
      "assets": [],
      "module": "mani_skill.envs.tasks.digital_twins.so100_arm.grasp_cube"
    },
    "SceneManipulation-v1": {
      "robots": [
        "panda",
        "fetch"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.scenes.base_env"
    },
    "StackCube-v1": {
      "robots": [
        "panda_wristcam",
        "panda",
        "fetch"
      ],
      "steps": 50,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.stack_cube"
    },
    "StackGreenCubeOnYellowCubeBakedTexInScene-v1": {
      "robots": null,
      "steps": 60,
      "assets": [
        "bridge_v2_real2sim"
      ],
      "module": "mani_skill.envs.tasks.digital_twins.bridge_dataset_eval.put_on_in_scene"
    },
    "StackPyramid-v1": {
      "robots": [
        "panda_wristcam",
        "panda",
        "fetch"
      ],
      "steps": 250,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.stack_pyramid"
    },
    "StarVLA-PickPlace-v1": {
      "robots": [
        "panda_wristcam"
      ],
      "steps": 300,
      "assets": [],
      "module": "examples.simBenchmarks.ManiSkill.tasks.pick_place"
    },
    "StarVLA-Tabletop-v1": {
      "robots": [
        "panda",
        "panda_wristcam",
        "so100",
        "fetch",
        "piper_x"
      ],
      "steps": 150,
      "assets": [],
      "module": "examples.simBenchmarks.ManiSkill.tasks.tabletop",
      "presets": {
        "so100": {
          "spawn": [
            -0.48,
            -0.05
          ],
          "goal": [
            -0.48,
            0.07
          ]
        },
        "piper_x": {
          "label": "PiPER X",
          "base": [
            -0.38,
            0
          ],
          "control": "pd_joint_pos",
          "jitter": 0.018,
          "tolerance": 0.04,
          "cube": {
            "edge": 0.04,
            "place": 361,
            "lift": 361,
            "max_lift": 0.112
          }
        },
        "panda": {
          "label": "Panda",
          "base": [
            -0.615,
            0
          ],
          "control": "pd_ee_delta_pose",
          "cube": {
            "edge": 0.04,
            "place": 300,
            "lift": 133,
            "max_lift": 0.16
          }
        },
        "panda_wristcam": {
          "label": "Panda",
          "base": [
            -0.615,
            0
          ],
          "control": "pd_ee_delta_pose",
          "cube": {
            "edge": 0.04,
            "place": 300,
            "lift": 133,
            "max_lift": 0.16
          }
        }
      }
    },
    "TableTopFreeDraw-v1": {
      "robots": null,
      "steps": 1000,
      "assets": [],
      "module": "mani_skill.envs.tasks.drawing.draw"
    },
    "TriFingerRotateCubeLevel0-v1": {
      "robots": [
        "trifingerpro"
      ],
      "steps": 250,
      "assets": [],
      "module": "mani_skill.envs.tasks.rotate_cube"
    },
    "TriFingerRotateCubeLevel1-v1": {
      "robots": [
        "trifingerpro"
      ],
      "steps": 250,
      "assets": [],
      "module": "mani_skill.envs.tasks.rotate_cube"
    },
    "TriFingerRotateCubeLevel2-v1": {
      "robots": [
        "trifingerpro"
      ],
      "steps": 250,
      "assets": [],
      "module": "mani_skill.envs.tasks.rotate_cube"
    },
    "TriFingerRotateCubeLevel3-v1": {
      "robots": [
        "trifingerpro"
      ],
      "steps": 250,
      "assets": [],
      "module": "mani_skill.envs.tasks.rotate_cube"
    },
    "TriFingerRotateCubeLevel4-v1": {
      "robots": [
        "trifingerpro"
      ],
      "steps": 250,
      "assets": [],
      "module": "mani_skill.envs.tasks.rotate_cube"
    },
    "TurnFaucet-v1": {
      "robots": [
        "panda",
        "panda_wristcam",
        "fetch"
      ],
      "steps": 200,
      "assets": [
        "partnet_mobility_faucet"
      ],
      "module": "mani_skill.envs.tasks.tabletop.turn_faucet"
    },
    "TwoRobotPickCube-v1": {
      "robots": [
        [
          "panda_wristcam",
          "panda_wristcam"
        ]
      ],
      "steps": 100,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.two_robot_pick_cube"
    },
    "TwoRobotStackCube-v1": {
      "robots": [
        [
          "panda_wristcam",
          "panda_wristcam"
        ]
      ],
      "steps": 100,
      "assets": [],
      "module": "mani_skill.envs.tasks.tabletop.two_robot_stack_cube"
    },
    "UnitreeG1PlaceAppleInBowl-v1": {
      "robots": [
        "unitree_g1_simplified_upper_body_with_head_camera"
      ],
      "steps": 100,
      "assets": [],
      "module": "mani_skill.envs.tasks.humanoid.humanoid_pick_place"
    },
    "UnitreeG1Stand-v1": {
      "robots": [
        "unitree_g1_simplified_legs"
      ],
      "steps": 1000,
      "assets": [],
      "module": "mani_skill.envs.tasks.humanoid.humanoid_stand"
    },
    "UnitreeG1TransportBox-v1": {
      "robots": [
        "unitree_g1_simplified_upper_body_with_head_camera"
      ],
      "steps": 100,
      "assets": [],
      "module": "mani_skill.envs.tasks.humanoid.transport_box"
    },
    "UnitreeGo2-Reach-v1": {
      "robots": [
        "anymal_c",
        "unitree_go2_simplified_locomotion"
      ],
      "steps": 200,
      "assets": [],
      "module": "mani_skill.envs.tasks.quadruped.quadruped_reach"
    },
    "UnitreeH1Stand-v1": {
      "robots": [
        "unitree_h1_simplified"
      ],
      "steps": 1000,
      "assets": [],
      "module": "mani_skill.envs.tasks.humanoid.humanoid_stand"
    }
  },
  "robots": {
    "allegro_hand_left": {
      "assets": [],
      "module": "mani_skill.agents.robots.allegro_hand.allegro"
    },
    "allegro_hand_right": {
      "assets": [],
      "module": "mani_skill.agents.robots.allegro_hand.allegro"
    },
    "allegro_hand_right_touch": {
      "assets": [],
      "module": "mani_skill.agents.robots.allegro_hand.allegro_touch"
    },
    "anymal_c": {
      "assets": [
        "anymal_c"
      ],
      "module": "mani_skill.agents.robots.anymal.anymal_c"
    },
    "dclaw": {
      "assets": [],
      "module": "mani_skill.agents.robots.dclaw.dclaw"
    },
    "fetch": {
      "assets": [],
      "module": "mani_skill.agents.robots.fetch.fetch"
    },
    "fixed_inspire_hand_left": {
      "assets": [],
      "module": "mani_skill.agents.robots.inspire_hand.fixed_inspire_hand"
    },
    "fixed_inspire_hand_right": {
      "assets": [],
      "module": "mani_skill.agents.robots.inspire_hand.fixed_inspire_hand"
    },
    "floating_ability_hand_right": {
      "assets": [],
      "module": "mani_skill.agents.robots.floating_ability_hand.floating_ability_hand"
    },
    "floating_inspire_hand_left": {
      "assets": [],
      "module": "mani_skill.agents.robots.inspire_hand.floating_inspire_hand"
    },
    "floating_inspire_hand_right": {
      "assets": [],
      "module": "mani_skill.agents.robots.inspire_hand.floating_inspire_hand"
    },
    "floating_panda_gripper": {
      "assets": [],
      "module": "mani_skill.agents.robots.floating_panda_gripper.floating_panda_gripper"
    },
    "floating_robotiq_2f_85_gripper": {
      "assets": [
        "robotiq_2f"
      ],
      "module": "mani_skill.agents.robots.floating_robotiq_2f_85_gripper.floating_robotiq_2f_85_gripper"
    },
    "googlerobot": {
      "assets": [
        "googlerobot"
      ],
      "module": "mani_skill.agents.robots.googlerobot.googlerobot"
    },
    "humanoid": {
      "assets": [],
      "module": "mani_skill.agents.robots.humanoid.humanoid"
    },
    "koch-v1.1": {
      "assets": [],
      "module": "mani_skill.agents.robots.koch.koch"
    },
    "panda": {
      "assets": [],
      "module": "mani_skill.agents.robots.panda.panda"
    },
    "panda_stick": {
      "assets": [],
      "module": "mani_skill.agents.robots.panda.panda_stick"
    },
    "panda_wristcam": {
      "assets": [],
      "module": "mani_skill.agents.robots.panda.panda_wristcam"
    },
    "piper_x": {
      "assets": [],
      "module": "examples.simBenchmarks.ManiSkill.robots.piper_x"
    },
    "so100": {
      "assets": [],
      "module": "mani_skill.agents.robots.so100.so_100"
    },
    "stompy": {
      "assets": [
        "stompy"
      ],
      "module": "mani_skill.agents.robots.stompy.stompy"
    },
    "trifingerpro": {
      "assets": [],
      "module": "mani_skill.agents.robots.trifingerpro.trifingerpro"
    },
    "unitree_g1": {
      "assets": [],
      "module": "mani_skill.agents.robots.unitree_g1.g1"
    },
    "unitree_g1_simplified_legs": {
      "assets": [],
      "module": "mani_skill.agents.robots.unitree_g1.g1"
    },
    "unitree_g1_simplified_upper_body": {
      "assets": [],
      "module": "mani_skill.agents.robots.unitree_g1.g1_upper_body"
    },
    "unitree_g1_simplified_upper_body_right_arm": {
      "assets": [],
      "module": "mani_skill.agents.robots.unitree_g1.g1_upper_body"
    },
    "unitree_g1_simplified_upper_body_with_head_camera": {
      "assets": [],
      "module": "mani_skill.agents.robots.unitree_g1.g1_upper_body"
    },
    "unitree_go2": {
      "assets": [
        "unitree_go2"
      ],
      "module": "mani_skill.agents.robots.unitree_go.unitree_go2"
    },
    "unitree_go2_simplified_locomotion": {
      "assets": [
        "unitree_go2"
      ],
      "module": "mani_skill.agents.robots.unitree_go.unitree_go2"
    },
    "unitree_h1": {
      "assets": [
        "unitree_h1"
      ],
      "module": "mani_skill.agents.robots.unitree_h1.h1"
    },
    "unitree_h1_simplified": {
      "assets": [
        "unitree_h1"
      ],
      "module": "mani_skill.agents.robots.unitree_h1.h1"
    },
    "ur_10e": {
      "assets": [
        "ur10e"
      ],
      "module": "mani_skill.agents.robots.ur_e.ur_10e"
    },
    "widowx250s": {
      "assets": [
        "widowx250s"
      ],
      "module": "mani_skill.agents.robots.widowx.widowx"
    },
    "widowx250s_bridgedataset_flat_table": {
      "assets": [
        "widowx250s"
      ],
      "module": "mani_skill.envs.tasks.digital_twins.bridge_dataset_eval.base_env"
    },
    "widowx250s_bridgedataset_sink": {
      "assets": [
        "widowx250s"
      ],
      "module": "mani_skill.envs.tasks.digital_twins.bridge_dataset_eval.base_env"
    },
    "widowxai": {
      "assets": [
        "widowxai"
      ],
      "module": "mani_skill.agents.robots.widowxai.widowxai"
    },
    "widowxai_wristcam": {
      "assets": [
        "widowxai"
      ],
      "module": "mani_skill.agents.robots.widowxai.widowxai_wristcam"
    },
    "xarm6_nogripper": {
      "assets": [
        "xarm6"
      ],
      "module": "mani_skill.agents.robots.xarm6.xarm6_nogripper"
    },
    "xarm6_nogripper_wristcam": {
      "assets": [],
      "module": "mani_skill.agents.robots.xarm6.xarm6_nogripper"
    },
    "xarm6_robotiq": {
      "assets": [
        "xarm6"
      ],
      "module": "mani_skill.agents.robots.xarm6.xarm6_robotiq"
    },
    "xarm6_robotiq_wristcam": {
      "assets": [
        "xarm6"
      ],
      "module": "mani_skill.agents.robots.xarm6.xarm6_robotiq"
    },
    "xarm7_ability": {
      "assets": [],
      "module": "mani_skill.agents.robots.xarm.xarm7_ability"
    },
    "xlerobot": {
      "assets": [
        "xlerobot"
      ],
      "module": "mani_skill.agents.robots.xlerobot.xlerobot"
    }
  },
  "modules": [],
  "meshes": [
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base10.glb",
      "collision": "collision/base10.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base11.glb",
      "collision": "collision/base11.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base12.glb",
      "collision": "collision/base12.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base13.glb",
      "collision": "collision/base13.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base14.glb",
      "collision": "collision/base14.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base15.glb",
      "collision": "collision/base15.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base16.glb",
      "collision": "collision/base16.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base17.glb",
      "collision": "collision/base17.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base18.glb",
      "collision": "collision/base18.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base19.glb",
      "collision": "collision/base19.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base20.glb",
      "collision": "collision/base20.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base21.glb",
      "collision": "collision/base21.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base22.glb",
      "collision": "collision/base22.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base7.glb",
      "collision": "collision/base7.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base8.glb",
      "collision": "collision/base8.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/001_bottle",
      "visual": "visual/base9.glb",
      "collision": "collision/base9.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/002_bowl",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/002_bowl",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/002_bowl",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/002_bowl",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/002_bowl",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/002_bowl",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/002_bowl",
      "visual": "visual/base7.glb",
      "collision": "collision/base7.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/003_plate",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/004_fluted-block",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/004_fluted-block",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/005_french-fries",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/005_french-fries",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/005_french-fries",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/005_french-fries",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/006_hamburg",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/006_hamburg",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/006_hamburg",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/006_hamburg",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/006_hamburg",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/006_hamburg",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/007_shoe-box",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/008_tray",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/008_tray",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/008_tray",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/008_tray",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/011_dustbin",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/012_plant-pot",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/012_plant-pot",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/012_plant-pot",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/012_plant-pot",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/012_plant-pot",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/013_dumbbell-rack",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/013_dumbbell-rack",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/013_dumbbell-rack",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/013_dumbbell-rack",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/014_bookcase",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/014_bookcase",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/014_bookcase",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/014_bookcase",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/017_calculator",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/017_calculator",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/017_calculator",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/017_calculator",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/017_calculator",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/017_calculator",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/018_microphone",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/018_microphone",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/018_microphone",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/018_microphone",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/019_coaster",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/020_hammer",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base10.glb",
      "collision": "collision/base10.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base11.glb",
      "collision": "collision/base11.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base12.glb",
      "collision": "collision/base12.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base7.glb",
      "collision": "collision/base7.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base8.glb",
      "collision": "collision/base8.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/021_cup",
      "visual": "visual/base9.glb",
      "collision": "collision/base9.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/022_cup-with-liquid",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/023_tissue-box",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/023_tissue-box",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/023_tissue-box",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/023_tissue-box",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/023_tissue-box",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/023_tissue-box",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/023_tissue-box",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/024_scanner",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/024_scanner",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/024_scanner",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/024_scanner",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/024_scanner",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/025_chips-tub",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/025_chips-tub",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/025_chips-tub",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/025_chips-tub",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/026_pet-collar",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/026_pet-collar",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/026_pet-collar",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/026_pet-collar",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/027_table-tennis",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/027_table-tennis",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/028_roll-paper",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/028_roll-paper",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/028_roll-paper",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/028_roll-paper",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/029_olive-oil",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/029_olive-oil",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/029_olive-oil",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/029_olive-oil",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/029_olive-oil",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/030_drill",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/030_drill",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/030_drill",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/030_drill",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/030_drill",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/030_drill",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/030_drill",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/031_jam-jar",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/031_jam-jar",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/031_jam-jar",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/031_jam-jar",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/031_jam-jar",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/032_screwdriver",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/033_fork",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/034_knife",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/035_apple",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/035_apple",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/038_milk-box",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/038_milk-box",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/038_milk-box",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/038_milk-box",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base10.glb",
      "collision": "collision/base10.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base11.glb",
      "collision": "collision/base11.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base12.glb",
      "collision": "collision/base12.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base7.glb",
      "collision": "collision/base7.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base8.glb",
      "collision": "collision/base8.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/039_mug",
      "visual": "visual/base9.glb",
      "collision": "collision/base9.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/040_rack",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/041_shoe",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/041_shoe",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/041_shoe",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/041_shoe",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/041_shoe",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/041_shoe",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/041_shoe",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/041_shoe",
      "visual": "visual/base7.glb",
      "collision": "collision/base7.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/041_shoe",
      "visual": "visual/base8.glb",
      "collision": "collision/base8.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/041_shoe",
      "visual": "visual/base9.glb",
      "collision": "collision/base9.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/042_wooden_box",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/043_book",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/043_book",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/045_sand-clock",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/045_sand-clock",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/045_sand-clock",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/046_alarm-clock",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/046_alarm-clock",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/046_alarm-clock",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/046_alarm-clock",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/046_alarm-clock",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/046_alarm-clock",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/047_mouse",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/047_mouse",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/047_mouse",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/048_stapler",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/048_stapler",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/048_stapler",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/048_stapler",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/048_stapler",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/048_stapler",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/048_stapler",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/049_shampoo",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/049_shampoo",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/049_shampoo",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/049_shampoo",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/049_shampoo",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/049_shampoo",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/049_shampoo",
      "visual": "visual/base7.glb",
      "collision": "collision/base7.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/050_bell",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/050_bell",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/051_candlestick",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/051_candlestick",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/051_candlestick",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/051_candlestick",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/051_candlestick",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/052_dumbbell",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/052_dumbbell",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/052_dumbbell",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/052_dumbbell",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/052_dumbbell",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/052_dumbbell",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/052_dumbbell",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/053_teanet",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/053_teanet",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/053_teanet",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/053_teanet",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/053_teanet",
      "visual": "visual/base7.glb",
      "collision": "collision/base7.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/054_baguette",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/054_baguette",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/055_small-speaker",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/055_small-speaker",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/055_small-speaker",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/057_toycar",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/057_toycar",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/057_toycar",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/057_toycar",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/057_toycar",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/057_toycar",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/058_markpen",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/058_markpen",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/058_markpen",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/058_markpen",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/058_markpen",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/058_markpen",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/059_pencup",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/059_pencup",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/059_pencup",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/059_pencup",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/059_pencup",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/059_pencup",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/059_pencup",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/061_battery",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/061_battery",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/061_battery",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/061_battery",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/061_battery",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/061_battery",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base10.glb",
      "collision": "collision/base10.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base7.glb",
      "collision": "collision/base7.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base8.glb",
      "collision": "collision/base8.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/062_plasticbox",
      "visual": "visual/base9.glb",
      "collision": "collision/base9.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base10.glb",
      "collision": "collision/base10.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base7.glb",
      "collision": "collision/base7.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base8.glb",
      "collision": "collision/base8.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/063_tabletrashbin",
      "visual": "visual/base9.glb",
      "collision": "collision/base9.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/064_msg",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/064_msg",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/064_msg",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/064_msg",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/064_msg",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/064_msg",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/065_soy-sauce",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/065_soy-sauce",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/065_soy-sauce",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/065_soy-sauce",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/065_soy-sauce",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/066_vinegar",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/066_vinegar",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/066_vinegar",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/067_steamer",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/067_steamer",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/067_steamer",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/068_boxdrink",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/068_boxdrink",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/068_boxdrink",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/068_boxdrink",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/069_vagetable",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/069_vagetable",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/069_vagetable",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/069_vagetable",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/069_vagetable",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/069_vagetable",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/069_vagetable",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/070_paymentsign",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/070_paymentsign",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/070_paymentsign",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/070_paymentsign",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/071_can",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/071_can",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/071_can",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/071_can",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/071_can",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/071_can",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/072_electronicscale",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/072_electronicscale",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/072_electronicscale",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/072_electronicscale",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/072_electronicscale",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/073_rubikscube",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/073_rubikscube",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/073_rubikscube",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/074_displaystand",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/074_displaystand",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/074_displaystand",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/074_displaystand",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/074_displaystand",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/075_bread",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/075_bread",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/075_bread",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/075_bread",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/075_bread",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/075_bread",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/075_bread",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/076_breadbasket",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/076_breadbasket",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/076_breadbasket",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/076_breadbasket",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/076_breadbasket",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/077_phone",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/077_phone",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/077_phone",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/077_phone",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/077_phone",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/078_phonestand",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/078_phonestand",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/078_phonestand",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/078_phonestand",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/078_phonestand",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/078_phonestand",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/078_phonestand",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/079_remotecontrol",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/079_remotecontrol",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/079_remotecontrol",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/079_remotecontrol",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/079_remotecontrol",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/079_remotecontrol",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/079_remotecontrol",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/080_pillbottle",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/080_pillbottle",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/080_pillbottle",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/080_pillbottle",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/080_pillbottle",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/081_playingcards",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/081_playingcards",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/081_playingcards",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/082_smallshovel",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/082_smallshovel",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/082_smallshovel",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/082_smallshovel",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/083_brush",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/083_brush",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/083_brush",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/083_brush",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/084_woodenmallet",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/084_woodenmallet",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/084_woodenmallet",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/084_woodenmallet",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/084_woodenmallet",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/085_gong",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/085_gong",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/085_gong",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/085_gong",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/085_gong",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/085_gong",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/086_woodenblock",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/086_woodenblock",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/086_woodenblock",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/086_woodenblock",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/086_woodenblock",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/087_waterer",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/087_waterer",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/087_waterer",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/087_waterer",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/087_waterer",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/087_waterer",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/087_waterer",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/087_waterer",
      "visual": "visual/base7.glb",
      "collision": "collision/base7.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/088_wineglass",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/088_wineglass",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/088_wineglass",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/088_wineglass",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/088_wineglass",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/089_globe",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/089_globe",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/090_trophy",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/090_trophy",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/090_trophy",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/090_trophy",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/090_trophy",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/091_kettle",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/091_kettle",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/091_kettle",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/091_kettle",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/091_kettle",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/091_kettle",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/092_notebook",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/092_notebook",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/092_notebook",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/093_brush-pen",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/093_brush-pen",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/093_brush-pen",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/093_brush-pen",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/093_brush-pen",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/093_brush-pen",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/094_rest",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/094_rest",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/094_rest",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/094_rest",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/095_glue",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/095_glue",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/095_glue",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/095_glue",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/095_glue",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/095_glue",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/096_cleaner",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/096_cleaner",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/096_cleaner",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/096_cleaner",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/097_screen",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/097_screen",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/097_screen",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/097_screen",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/098_speaker",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/098_speaker",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/098_speaker",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/098_speaker",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/098_speaker",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/098_speaker",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/099_fan",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/099_fan",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/099_fan",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/099_fan",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/099_fan",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/099_fan",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/099_fan",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/100_seal",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/100_seal",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/100_seal",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/100_seal",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/100_seal",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/100_seal",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/101_milk-tea",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/101_milk-tea",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/101_milk-tea",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/101_milk-tea",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/101_milk-tea",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/101_milk-tea",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/102_roller",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/102_roller",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/102_roller",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/103_fruit",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/103_fruit",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/103_fruit",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/103_fruit",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/103_fruit",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/103_fruit",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/103_fruit",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/104_board",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/104_board",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/104_board",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/104_board",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/104_board",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/105_sauce-can",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/105_sauce-can",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/105_sauce-can",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/105_sauce-can",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/105_sauce-can",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/106_skillet",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/106_skillet",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/106_skillet",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/106_skillet",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/107_soap",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/107_soap",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/107_soap",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/107_soap",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/108_block",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/108_block",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/108_block",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/108_block",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/108_block",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/108_block",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/108_block",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/109_hydrating-oil",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/109_hydrating-oil",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/109_hydrating-oil",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/109_hydrating-oil",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/110_basket",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/110_basket",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/110_basket",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/110_basket",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/111_callbell",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/111_callbell",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/111_callbell",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/111_callbell",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/111_callbell",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/111_callbell",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/112_tea-box",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/112_tea-box",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/112_tea-box",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/112_tea-box",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/112_tea-box",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/112_tea-box",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/113_coffee-box",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/113_coffee-box",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/113_coffee-box",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/113_coffee-box",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/113_coffee-box",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/113_coffee-box",
      "visual": "visual/base5.glb",
      "collision": "collision/base5.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/113_coffee-box",
      "visual": "visual/base6.glb",
      "collision": "collision/base6.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/114_bottle",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/114_bottle",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/114_bottle",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/114_bottle",
      "visual": "visual/base4.glb",
      "collision": "collision/base4.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/115_perfume",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/115_perfume",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/115_perfume",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/115_perfume",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/116_keyboard",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/116_keyboard",
      "visual": "visual/base1.glb",
      "collision": "collision/base1.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/116_keyboard",
      "visual": "visual/base2.glb",
      "collision": "collision/base2.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/116_keyboard",
      "visual": "visual/base3.glb",
      "collision": "collision/base3.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/117_whiteboard-eraser",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/118_tooth-paste",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/119_mini-chalkboard",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    },
    {
      "root": "../RoboTwin/assets/objects/120_plant",
      "visual": "visual/base0.glb",
      "collision": "collision/base0.glb"
    }
  ]
};
