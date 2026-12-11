if(EXISTS "${MODELS_SRC}")
    file(GLOB ONNX_FILES "${MODELS_SRC}/*.onnx")
    foreach(model_file ${ONNX_FILES})
        get_filename_component(fname "${model_file}" NAME)
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${model_file}" "${MODELS_DST}/${fname}"
        )
    endforeach()
endif()
