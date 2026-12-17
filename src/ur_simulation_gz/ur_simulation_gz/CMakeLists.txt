cmake_minimum_required(VERSION 3.28)
project(ur_simulation_gz)

find_package(ament_cmake REQUIRED)

# Default to off as starting gzsim doesn't shut down correctly at the moment
option(
  UR_SIM_INTEGRATION_TESTS
  "Run ur_simulation_gz integration tests"
  OFF
)

install(DIRECTORY config launch models srdf urdf
  DESTINATION share/${PROJECT_NAME}
)

install(PROGRAMS scripts/chessboard_scene.py scripts/move_to_square.py scripts/chess_player.py
  scripts/chess_gui.py scripts/hande_urcap_bridge.py scripts/chess_voice.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(launch_testing_ament_cmake)
  find_package(ament_cmake_pytest REQUIRED)

  if(${UR_SIM_INTEGRATION_TESTS})
    add_launch_test(test/test_gz.py
      TIMEOUT
        180
    )
  endif()
  ament_add_pytest_test(description test/test_description.py)
endif()

ament_package()
