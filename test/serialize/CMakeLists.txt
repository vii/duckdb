add_library_unity(test_serialization OBJECT serialization_test.cpp measure_definition_key_test.cpp)
set(UNITTEST_OBJECT_FILES
    ${UNITTEST_OBJECT_FILES} $<TARGET_OBJECTS:test_serialization>
    PARENT_SCOPE)
