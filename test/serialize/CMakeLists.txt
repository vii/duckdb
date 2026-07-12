add_library_unity(
  test_serialization
  OBJECT
  serialization_test.cpp
  measure_definition_key_test.cpp
  measure_definition_expression_test.cpp
  measure_type_serialization_test.cpp)
set(UNITTEST_OBJECT_FILES
    ${UNITTEST_OBJECT_FILES} $<TARGET_OBJECTS:test_serialization>
    PARENT_SCOPE)
