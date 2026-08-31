import ctypes as C


class MockedOkoTouchApi():
    _oko_modules_types = {0: 'TEMP',
                          1: 'CO2',
                          2: 'O2',
                          3: 'HMD'}
    _set_points = {
        'TEMP': 30.0,
        'CO2': 1.0,
        'O2': 1.0,
        'HMD': 1.0,
    }
    _states = {
        'TEMP': True,
        'CO2': False,
        'O2': False,
        'HMD': False,
    }
    _rev_oko_modules_types = {v:k for k, v in _oko_modules_types.items()}
    _oko_res_types = {
        0: ('OKO_OK', 'Operation completed successfully.'),
        -2: ('OKO_ERR_ARG ', 'Invalid arguments were passed to the function.'),
        -10: ('OKO_ERR_DB_OPEN', 'Database error on open.')
    }

    def oko_LibInit(self, path):
        return 0

    def oko_ModulesDetect(self, max_num, our_module_types_p, detected_num_p):
        _oko_module_type = C.c_int*max_num.value ## an array of C.c_int
        our_module_types = _oko_module_type.from_address(
            C.addressof(our_module_types_p.contents)
        )
        for i, m in enumerate(our_module_types):
            our_module_types[i] = i
        our_module_types[0] = 0
        our_module_types[1] = 1
        detected_num = C.c_uint32.from_address(
            C.addressof(detected_num_p.contents)
        )
        detected_num.value = len(our_module_types)
        return 0

    def oko_ModuleGetLimits(self, oko_module_type, min_value_p, max_value_p):
        min_value = C.c_double.from_address(C.addressof(min_value_p.contents))
        max_value = C.c_double.from_address(C.addressof(max_value_p.contents))
        min_value.value = 0.0
        max_value.value = 100.0
        return 0

    def oko_ModuleGetSetpointValue(self, oko_module_type, setpoint_value_p):
        module = self._oko_modules_types[oko_module_type.value]
        setpoint_value = C.c_double.from_address(
            C.addressof(setpoint_value_p.contents)
        )
        setpoint_value.value = self._set_points[module]
        return 0

    def oko_ModuleGetCurrentValue(self, oko_module_type, current_value_p):
        module = self._oko_modules_types[oko_module_type.value]
        current_value = C.c_double.from_address(
            C.addressof(current_value_p.contents)
        )
        current_value.value = self._set_points[module]
        return 0

    def oko_ModuleGetEnabled(self, oko_module_type, enabled_p):
        module = self._oko_modules_types[oko_module_type.value]
        enabled = C.c_bool.from_address(C.addressof(enabled_p.contents))
        enabled.value = self._states[module]
        return 0

    def oko_ModuleSetEnabled(self, oko_module_type, enabled):
        module = self._oko_modules_types[oko_module_type.value]
        self._states[module] = enabled.value
        return 0

    def oko_ModuleSetSetpointValue(self, oko_module_type, setpoint_value):
        module = self._oko_modules_types[oko_module_type.value]
        self._set_points[module] = setpoint_value.value
        return 0