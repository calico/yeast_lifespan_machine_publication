import ctypes as C
import os

from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()

try:
    folder = os.path.dirname(__file__)
    os.environ['PATH'] = folder + ';' + os.environ['PATH']
    dll = C.cdll.LoadLibrary(os.path.join(folder, 'okolib.dll'))
except:
    logger.info("Unable to find okolib.dll. Is this file in the Python path?")
    dll = None



class OkoTouch(object):
    _oko_modules_types = {0: 'TEMP',
                          1: 'CO2',
                          2: 'O2',
                          3: 'HMD'}
    _rev_oko_modules_types = {v:k for k, v in _oko_modules_types.items()}
    _oko_res_types = {0: ('OKO_OK', 'Operation completed successfully.'),
                      -2: ('OKO_ERR_ARG ', 'Invalid arguments were passed to the function.'),
                      -10: ('OKO_ERR_DB_OPEN', 'Database error on open.')}

    def __init__(self, db_path='', expected_number_of_modules=1, verbose=True,):
        self.verbose = verbose
        if self.verbose:
            logger.print("Will initialize OKO Touch unit")
        ## Initialize oko db file
        if db_path == '':
            db_path = os.path.dirname(__file__)
        db_path_var = C.c_char_p(db_path.encode("ascii"))
        self._check_dll_response(dll.oko_LibInit(db_path_var))
        ## Detect connected modules.
        self._detect_modules_connected(expected_number_of_modules)
        if self.verbose:
            logger.print("Initialization of OKO Touch complete")

    def _check_dll_response(self, dll_response):
        response_name, response_description = self._oko_res_types.get(dll_response, ['Unknown', 'Unknown'])
        assert dll_response==0, 'Unexpected Oko response: %i- %s - %s' % (
            dll_response, response_name, response_description)

        return None

    def _get_oko_module_type(self, module_type):
        '''
        module_type <int> <str>
        '''
        if isinstance(module_type, int):
            return module_type
        elif isinstance(module_type, str):
            if module_type in self._rev_oko_modules_types:
                return self._rev_oko_modules_types[module_type]
            else:
                raise ValueError('Unknown module type `%s`. %s are only known types.' % (
                    module_type, list(self._rev_oko_modules_types.keys())))

    def _get_module_name(self, module_type):
        return self._oko_modules_types.get(module_type, 'Unknown_Module')

    def _detect_modules_connected(self, expected_number_of_modules=1):
        if self.verbose:
            logger.debug('Will try to detect %i modules' % expected_number_of_modules)
        max_num = C.c_uint32(expected_number_of_modules)
        _oko_module_type = C.c_int*max_num.value ## an array of C.c_int
        our_module_types = _oko_module_type(*(255 for i in range(max_num.value)))
        detected_num = C.c_uint32()
        self._check_dll_response(
            dll.oko_ModulesDetect(max_num,
                                  C.pointer(our_module_types),
                                  C.pointer(detected_num)))
        self.connected_modules = list(our_module_types) ## List of available module types
        if self.verbose:
            logger.info(f'Detected number of modules: {detected_num.value}')
        self.limits = {} ## Dict of {oko_module_type : (min<float>, max<float>)
        self.setpoints = {}
        self.current_values = {}
        self.enabled_statuses = {}
        for module in self.connected_modules:
            if self.verbose:
                logger.debug('>%s ' % self._oko_modules_types.get(module, 'Unknown_Module'))
            self.get_limits(what_module=module)
            self.get_current_setpoint(what_module=module)
            self.get_current_value(what_module=module)
            self.get_enabled_status(what_module=module)

    def get_limits(self, what_module):
        what_module = self._get_oko_module_type(what_module)
        oko_module_type = C.c_int(what_module)
        min_value = C.c_double()
        max_value = C.c_double()
        self._check_dll_response(
            dll.oko_ModuleGetLimits(oko_module_type,
                                    C.pointer(min_value),
                                    C.pointer(max_value)))
        self.limits[what_module] = (min_value.value, max_value.value)
        if self.verbose:
            logger.debug('Limits of %s module:(%.2f, %.2f)'  % (
                self._get_module_name(what_module),
                min_value.value,
                max_value.value))
        return (min_value.value, max_value.value)

    def get_current_setpoint(self, what_module):
        what_module = self._get_oko_module_type(what_module)
        oko_module_type = C.c_int(what_module)
        setpoint_value = C.c_double()
        self._check_dll_response(
            dll.oko_ModuleGetSetpointValue(oko_module_type,
                                           C.pointer(setpoint_value)))
        if self.verbose:
            logger.debug('Current setpoint of %s module: %.2f' % (
                self._get_module_name(what_module), setpoint_value.value))
        self.setpoints[what_module] = setpoint_value.value
        return setpoint_value.value

    def get_current_value(self, what_module):
        what_module = self._get_oko_module_type(what_module)
        oko_module_type = C.c_int(what_module)
        current_value = C.c_double(999.99)
        self._check_dll_response(
            dll.oko_ModuleGetCurrentValue(oko_module_type,
                                          C.pointer(current_value)))
        if self.verbose:
            logger.debug('Current value of %s module: %.2f' % (
                self._get_module_name(what_module), current_value.value))
        self.current_values[what_module] = current_value.value
        return current_value.value

    def get_enabled_status(self, what_module):
        what_module = self._get_oko_module_type(what_module)
        oko_module_type = C.c_int(what_module)
        enabled = C.c_bool()
        self._check_dll_response(
            dll.oko_ModuleGetEnabled(oko_module_type,
                                     C.pointer(enabled)))
        if self.verbose:
            logger.debug('%s module is enabled: %s' % (self._get_module_name(what_module),
                                                enabled.value))
        self.enabled_statuses[what_module] = enabled.value
        return enabled.value


    def set_enabled_status(self, what_module, status=True, force=False):
        what_module = self._get_oko_module_type(what_module)
        if self.enabled_statuses[what_module] == status and not force:
            logger.info('%s module status already set to %s.' % (
                self._get_module_name(what_module), status))
            return
        oko_module_type = C.c_int(what_module)
        enabled = C.c_bool(status)
        logger.info(f'Will set enabled status: {enabled.value}')
        self._check_dll_response(
            dll.oko_ModuleSetEnabled(oko_module_type, enabled))
        assert self.get_enabled_status(what_module=what_module) == status, 'unable to set status'
        logger.info('Did set enabled status')

    def set_setpoint(self, what_module, desired_setpoint, force=False):
        what_module = self._get_oko_module_type(what_module)
        if (abs(self.setpoints[what_module] - desired_setpoint) < .01) and not force:
            logger.info('%s module setpoint already set to %s.' % (
                self._get_module_name(what_module), desired_setpoint))
            return
        oko_module_type = C.c_int(what_module)
        setpoint_value = C.c_double(desired_setpoint)
        logger.info('Will set setpoint: %.2f' % setpoint_value.value)
        self._check_dll_response(
            dll.oko_ModuleSetSetpointValue(oko_module_type, setpoint_value))
        assert self.get_current_setpoint(what_module=what_module) == desired_setpoint, 'unable to set setpoint'
        logger.info('Did set setpoint')

    def get_temperature(self):
        ''' Wrapper function to make getting temperature more intuitive'''
        return self.get_current_value('TEMP')

    def set_temperature(self, temperature):
        ''' Wrapper function to make setting temperature more intuitive'''
        self.set_setpoint('TEMP', temperature)
        return None

    def close(self):
        logger.print("closing temp unit")

if __name__ == "__main__":
    tunit = OkoTouch(expected_number_of_modules=2, db_path = r'D:\oko')
    tunit.set_enabled_status(what_module=1, status=True)
    tunit.set_enabled_status(what_module=1, status=True)
    tunit.get_current_value(what_module='TEMP')
    tunit.set_temperature(25)
    tunit.close()
