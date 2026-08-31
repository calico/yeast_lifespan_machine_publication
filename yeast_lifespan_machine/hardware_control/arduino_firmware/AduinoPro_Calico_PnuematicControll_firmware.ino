#include <Arduino_PortentaMachineControl.h>
#define PERIOD_MS 4 /* 4ms - 250Hz */

// Store current AO values
const int NUM_AO_PINS = 4;  // PMC has 4 analog outputs
float aoValues[NUM_AO_PINS] = {0.0, 0.0, 0.0, 0.0};

// Store current DO values
const int NUM_DO_PINS = 8;  // PMC has 8 digital outputs
int doValues[NUM_DO_PINS] = {0, 0, 0, 0, 0, 0, 0, 0};


// Buffer for incoming serial data
const int BUFFER_SIZE = 32;
char cmdBuffer[BUFFER_SIZE];
int bufferIndex = 0;


void setup() {
    //
    // DO setup
    //
    //Set over current behavior of all channels to latch mode (true)
    MachineControl_DigitalOutputs.begin(true);
    //At startup set all channels to OPEN
    MachineControl_DigitalOutputs.writeAll(0);
    
    // 
    // AO setup
    //
    MachineControl_AnalogOut.begin();
    //Loop over the 4 analog outputs and set the period
    for (int i = 0; i < NUM_AO_PINS; i++) {
        MachineControl_AnalogOut.setPeriod(i, PERIOD_MS);
    } 
    //Loop over the 4 analog outputs and set the value
    for (int i = 0; i < NUM_AO_PINS; i++) {
        MachineControl_AnalogOut.write(i, aoValues[i]);
    }

    Serial.begin(9600);
    while (!Serial) {
        ;
    }
    Serial.println("Calico AODO is ready");
}

void loop() {
  // Check if data is available to read
  while (Serial.available() > 0) {
    char inChar = Serial.read();
    
    // Add character to buffer if not end of command
    if (inChar != '\n' && inChar != '\r') {
      if (bufferIndex < BUFFER_SIZE - 1) {
        cmdBuffer[bufferIndex] = inChar;
        bufferIndex++;
      }
    } else if (bufferIndex > 0) { // Process command when we get newline
      cmdBuffer[bufferIndex] = '\0'; // Null terminate the string
      processCommand(cmdBuffer);
      bufferIndex = 0; // Reset buffer
    }
  }
}

void processCommand(char* cmd) {
  char type[3];
  int pin;
  float value;
  char query;
  // If command starts with "PING", resport with "OK"
  if (strcmp(cmd, "PING") == 0) {
    Serial.println("OK");
    return;
  }
  // Check for query command (format: "AO 1 ?")
  if (sscanf(cmd, "%2s %d %c", type, &pin, &query) == 3 && query == '?') {
    if (strcmp(type, "AO") == 0) {
      // Return analog output value
      if (pin >= 0 && pin < NUM_AO_PINS) {
        Serial.print("AO ");
        Serial.print(pin);
        Serial.print(" ");
        Serial.println(aoValues[pin]);
      } else {
        Serial.println("Invalid AO pin");
      }
      return;
    } else if (strcmp(type, "DO") == 0) {
      // Read digital pin state
      if (pin >= 0 && pin < 8) {  // PMC has 8 digital I/O pins
        Serial.print("DO ");
        Serial.print(pin);
        Serial.print(" ");
        Serial.print(doValues[pin]);
      } else {
        Serial.println("Invalid DO pin");
      }
      return;
    }
  }
  // Parse set value command
  if (sscanf(cmd, "%2s %d %f", type, &pin, &value) == 3) {
    if (strcmp(type, "AO") == 0) {
      // Handle analog output
      if (pin >= 0 && pin < NUM_AO_PINS) {
        // Set voltage (0-10V range for PMC)
        value = constrain(value, 0.0, 10.0);
        MachineControl_AnalogOut.write(pin, value);
        aoValues[pin] = value;  // Store the set voltage
        Serial.print("AO ");
        Serial.print(pin);
        Serial.print(" ");
        Serial.println(value);
      } else {
        Serial.println("Invalid AO pin");
      }
    } else if (strcmp(type, "DO") == 0) {
      // Set digital pin
      if (pin >= 0 && pin < 8) {  // PMC has 8 digital I/O pins
        int state = (int)value;
        // If state is 0, set pin LOW, otherwise set pin HIGH
        if (state == 0) {
          MachineControl_DigitalOutputs.write(pin, LOW);
        } else {
          MachineControl_DigitalOutputs.write(pin, HIGH);
        }
        doValues[pin] = state;  // Store the set state
        Serial.print("DO ");
        Serial.print(pin);
        Serial.print(" ");
        Serial.println(state);
      } else {
        Serial.println("Invalid DO pin");
      }
    }
  }
  else {
    Serial.println("Invalid command");
  }
  else {}
}